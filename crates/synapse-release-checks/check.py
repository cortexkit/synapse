"""No-build release gates, separate from the candidate's record validator."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import stat
import subprocess
import zipfile

ROW_BACKENDS = {'vulkan-windows-amd': 'vulkan', 'vulkan-linux-amd': 'vulkan',
                'vulkan-linux-nvidia': 'vulkan', 'vulkan-windows-nvidia': 'vulkan',
                'cuda-linux-nvidia': 'cuda', 'cuda-windows-nvidia': 'cuda',
                'metal-m5': 'metal', 'ane-m5': 'ane'}
QWEN_ASR = 'qwen3-asr-1.7b'
QWEN_ASR_PROFILE = 'bench/parity/reference/qwen3-asr-quant-profile.json'
CAUSES = 'causes-synapse.json'
NOTICES = 'THIRD-PARTY-NOTICES.md'
MACOS_ENGINE_APP = 'Local AI Engine.app'
MACOS_ENGINE_BINARY = f'{MACOS_ENGINE_APP}/Contents/MacOS/ck-synapse'
MACOS_ENGINE_NOTICES = f'{MACOS_ENGINE_APP}/Contents/Resources/{NOTICES}'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args]).decode().strip()


def catalog_lanes(root):
    models = load(root / 'crates/synapse-module/src/catalog/models.json')['models']
    # The page reader uses llama.cpp, so we measured its accuracy once on real
    # pages and each computer checks it with a test picture before first use.
    models = [model for model in models if model.get('task') != 'read_page']
    # The processor's lane needs no hardware row: the release build itself checks it.
    return {(row, f"{model['id']}-{backend}-{lane['variant']}" if 'variant' in lane else model['id']):
            (model, lane) for row, backend in ROW_BACKENDS.items() for model in models
            for lane in model['backends'] if lane['backend'] == backend}


def catalog_cells(root):
    return list(catalog_lanes(root))


def benchmark_cells(root):
    # The release benchmark races embedding and reranking against llama.cpp,
    # LM Studio, Ollama and TEI, none of which serves speech. Speech lanes are
    # still certified per row (catalog_cells) but are benchmarked separately.
    return list(dict.fromkeys((row, model['id']) for (row, _), (model, _) in catalog_lanes(root).items()
                              if model.get('task') != 'transcribe'))


def cuda_models(cells):
    return {model for row, model in cells if ROW_BACKENDS[row] == 'cuda'}


def release_version(root):
    text = (root / 'crates/synapse-module/Cargo.toml').read_text()
    match = re.search(r'^version = "([^"]+)"$', text, re.M)
    require(match, 'module crate version missing')
    return match.group(1)


def source(root):
    """The commit whose packages a tag publishes: the last one, seen from the tag,
    that changes anything but evidence. Hardware results are measured with those
    packages and committed on top of them, so what goes public is what was tested."""
    require(Path(git(root, 'rev-parse', '--show-toplevel')).resolve() == root.resolve(),
            'checkout must be the repository root')
    require(not git(root, 'status', '--porcelain'), 'dirty checkout')
    commit = git(root, 'rev-parse', 'HEAD')
    while True:
        commit, *parents = git(root, 'rev-list', '--parents', '-n', '1', commit).split()
        if len(parents) != 1:
            return commit
        changed = git(root, 'diff', '--name-only', '--no-renames', parents[0], commit).splitlines()
        if not changed or not all(path.startswith('docs/evidence/') for path in changed):
            return commit
        commit = parents[0]


def candidate_source(root, tag):
    require(tag == 'v' + release_version(root), f'tag {tag} does not name version {release_version(root)}')
    s = source(root)
    release = json.loads(subprocess.check_output(['gh', 'release', 'view', 'candidate-' + s, '--json', 'isDraft'], cwd=root))
    require(release['isDraft'] is True, 'candidate must be a draft release')
    return s


def is_macos_engine(os_arch, binary):
    return os_arch.startswith('darwin-') and binary == 'ck-synapse'


def require_notices(archive, name, member=NOTICES):
    entries = [item for item in archive.infolist() if item.filename == member]
    where = 'root ' if member == NOTICES else ''
    require(len(entries) == 1, f'{name}: expected one {where}{member}, found {len(entries)}')
    [entry] = entries
    # ZIP writers on Windows can leave the Unix file type unset.
    mode = stat.S_IFMT(entry.external_attr >> 16)
    require(mode in {0, stat.S_IFREG} and not entry.external_attr & 0x10 and entry.file_size > 0,
            f'{name}: {member} must be a nonempty regular file')


def require_macos_engine_app(archive, name):
    """The macOS engine ZIP holds the signed app alone, with its program and notices inside it."""
    names_in_zip = archive.namelist()
    require(len(names_in_zip) == len(set(names_in_zip)), 'duplicate zip member')
    tops = {member.split('/')[0] for member in names_in_zip}
    require(tops == {MACOS_ENGINE_APP},
            f'{name}: expected only {MACOS_ENGINE_APP} at the ZIP root, found {sorted(tops)}')
    for item in archive.infolist():
        mode = stat.S_IFMT(item.external_attr >> 16)
        require(mode in {0, stat.S_IFREG, stat.S_IFDIR},
                f'{name}: {item.filename} must be a plain file or directory')
    require(MACOS_ENGINE_BINARY in names_in_zip, 'missing extracted binary: ' + name)
    program = archive.getinfo(MACOS_ENGINE_BINARY)
    program_mode = stat.S_IFMT(program.external_attr >> 16)
    require(program_mode in {0, stat.S_IFREG} and not program.external_attr & 0x10
            and program.file_size > 0,
            f'{name}: {MACOS_ENGINE_BINARY} must be a nonempty regular file')
    require_notices(archive, name, MACOS_ENGINE_NOTICES)


def extract(download, target, entries):
    names = {p.name for p in download.iterdir() if p.is_file()}
    expected = {e['asset'] for e in entries}
    require(names == expected | {n + '.sha256' for n in expected}, 'candidate inventory differs from assets/sidecars')
    for entry in entries:
        name = entry['asset']
        data = (download / name).read_bytes()
        sidecar = (download / (name + '.sha256')).read_text().strip()
        require(re.fullmatch(r'[0-9a-fA-F]{64} [ *]' + re.escape(name), sidecar) is not None, 'invalid sidecar: ' + name)
        require(sidecar[:64].lower() == digest(data), 'sidecar mismatch: ' + name)
        out = target / entry['os_arch']
        out.mkdir(parents=True, exist_ok=True)
        if not name.endswith('.zip'):
            continue
        macos_engine = is_macos_engine(entry['os_arch'], entry['binary'])
        with zipfile.ZipFile(download / name) as archive:
            if macos_engine:
                require_macos_engine_app(archive, name)
            else:
                require_notices(archive, name)
            names_in_zip = archive.namelist()
            require(len(names_in_zip) == len(set(names_in_zip)), 'duplicate zip member')
            # The notices describe a ZIP, not the merged directory of executables.
            members = [member for member in names_in_zip if member != NOTICES]
            expected_binary = MACOS_ENGINE_BINARY if macos_engine else entry['binary']
            require(expected_binary in members, 'missing extracted binary: ' + name)
            for member in members:
                require(not Path(member).is_absolute() and '..' not in Path(member).parts and '\\' not in member, 'unsafe zip member')
                require(not (out / member).exists(), 'overlapping zip member: ' + member)
            archive.extractall(out, members)
            if macos_engine:
                program = out / MACOS_ENGINE_BINARY
                program.chmod(0o755)
                link = out / 'ck-synapse'
                require(not link.exists() and not link.is_symlink(), 'overlapping zip member: ck-synapse')
                # The installer links bin/ck-synapse into the app and keeps the helpers
                # beside the link; starting through it keeps the bundle's signature valid.
                link.symlink_to(f'{MACOS_ENGINE_APP}/Contents/MacOS/ck-synapse')
        for path in out.iterdir():
            if path.name.startswith('ck-') and not path.is_symlink():
                path.chmod(0o755)


def inventory(entries, assets):
    require(len(entries) == len({e['asset'] for e in entries}), 'duplicate inventory entry')
    for e in entries:
        binary = e.get('binary', '')
        os_arch = e['os_arch']
        if e['asset'].endswith('.zip'):
            require(e['asset'] == f"{binary.removesuffix('.exe')}-{os_arch}.zip" and
                    binary.endswith('.exe') == os_arch.startswith('windows-'),
                    'zip name or executable differs from platform: ' + e['asset'])
        if binary.removesuffix('.exe') == 'ck-synapse-worker-cuda':
            require(e.get('runtime_files_from') == 'manifest.json', 'missing runtime manifest')
        if e.get('runtime_files_from'):
            file = assets / os_arch / binary
            manifest = load(file.parent / e['runtime_files_from'])
            require(manifest['worker_sha256'] == digest(file.read_bytes()), 'worker manifest mismatch')
            libraries = {p.name.lower(): digest(p.read_bytes()) for p in file.parent.rglob('*')
                         if p.suffix.lower() == '.dll' or '.so.' in p.name}
            listed = {a['file'].lower(): a['sha256'] for a in manifest['runtime_files']}
            require(listed and len(listed) == len(manifest['runtime_files']) and libraries == listed and
                    not {'nvcuda.dll', 'libcuda.so.1'} & set(libraries), 'library manifest differs from zip')


def require_causes(root, downloads):
    source = (root / 'crates/synapse-module/causes.json').read_bytes()
    require((downloads / CAUSES).read_bytes() == source, 'candidate causes differ from the engine list')


def benchmark(report, expected_cells):
    cells = report['cells']
    require({(c['row_id'], c['model']) for c in cells} == set(expected_cells), 'benchmark differs from catalog cells')
    for c in cells:
        metrics = c['metrics']
        status = c['status']
        require(status in ('measured', 'model_unsupported', 'hardware_unavailable'), 'invalid benchmark status')
        probe = c['probe']
        require((probe['exit_code'] == 0) == (status == 'measured'), 'probe/status mismatch')
        require(isinstance(probe['stdout'], str) and isinstance(probe['stderr'], str), 'missing raw probe')
        if status != 'measured':
            require(all(v is None for v in metrics.values()), 'metric in non-measured cell')
            require(c.get('cause') and c['cause'] in probe['stdout'] + probe['stderr'], 'unsupported cause not quoted')
        for b in c.get('embedding', []):
            require(b['batch_size'] <= c['inline_max_items'] or b.get('request_path') == 'job', 'missing above-inline request path')


def cuda_driver_floor(root, cells):
    models = cuda_models(cells)
    if not models:
        return None
    # Qwen3-ASR has no converted-package profile. Its worker uses the floor that
    # all these profiles share.
    models.discard(QWEN_ASR)
    profiles = [p for p in load(root / 'bench/parity/models.json')['profiles'].values()
                if p.get('lane') == 'owned-cuda']
    require({p['model'] for p in profiles} >= models, 'missing CUDA profiles')
    floors = [p['cuda_min_driver_api'] for p in profiles]
    require(all(type(floor) is int and floor > 0 for floor in floors) and len(set(floors)) == 1,
            'CUDA profiles disagree on driver floor')
    return floors[0]


def stress_evidence(stress):
    require('platform_uuid' not in stress.get('machine', {}), 'raw hardware UUID in ANE stress evidence')
    require(stress['request_count'] > 0 and stress['completed_count'] == stress['request_count'],
            'incomplete ANE stress requests')
    require(stress['request_errors'] == [], 'ANE stress request errors')
    require(stress['no_ane_resources']['count'] == 0, 'ANE stress exhausted resources')
    require(stress['reranker_pool_check']['finite'] == 'passed' and
            stress['reranker_pool_check']['byte_identical_repeats'] == 'passed',
            'ANE stress reranker pool failed')
    require(stress['leased_evict_count'] == 0 and stress['shape_not_admitted_count'] == 0 and
            0 <= stress['max_resident_per_model'] <= 4 and 0 <= stress['max_resident_total'] <= 8 and
            stress['sample_count'] > 0, 'invalid ANE stress')


def cuda_driver_boundary(root, records):
    """Each CUDA model must have passed on exactly the oldest driver it declares.

    Qwen3-ASR has a single hardware result per backend. A driver either loads
    the worker's code or refuses it, and all models' code is built the same way.
    """
    lanes = catalog_lanes(root)
    floor = cuda_driver_floor(root, list(lanes))
    for model in cuda_models(lanes) - {QWEN_ASR}:
        # Only a result of today's engine code counts, as in `certify validate`.
        require(any(r['model'] == model and r['machine'].get('driver_api') == floor and
                    r['fingerprint'] == lanes[r['row_id'], model][1]['fingerprint']
                    for r in records if r['row_id'].startswith('cuda-')),
                f'missing CUDA {floor} boundary: ' + model)


def qwen_asr_boundaries(root, results):
    """List Qwen3-ASR backends needing a fresh result after a new engine revision
    or a new sealed profile (it holds the name limit that the test measures)."""
    lanes = {row: lane for (row, model), (_, lane) in catalog_lanes(root).items()
             if model == QWEN_ASR}
    if not lanes:
        return
    pending = {lane['backend']: lane['asr']['revision'] for lane in lanes.values()}
    profile = digest((root / QWEN_ASR_PROFILE).read_bytes())
    for path in sorted(results.glob(f'*/*/{QWEN_ASR}.json')):
        record = load(path)
        lane = lanes.get(path.parent.name)
        if (lane and record.get('model') == QWEN_ASR and record.get('row_id') == path.parent.name
                and record.get('fingerprint') == lane['fingerprint']
                and record.get('engine_revision') == lane['asr']['revision']
                and record.get('quant_profile_sha256') == profile):
            pending.pop(lane['backend'], None)
    require(not pending, 'missing current Qwen3-ASR certification: ' + ', '.join(
        f'{backend} ({revision})' for backend, revision in sorted(pending.items())))


def evidence(root, s):
    """Check release-only evidence and name stale Qwen3-ASR lanes early.

    The candidate's validator checks each hardware claim and the full catalog.
    """
    results = root / 'docs/evidence/certification'
    cuda_driver_boundary(root, [load(path) for path in sorted(results.glob('*/cuda-*/*.json'))])
    qwen_asr_boundaries(root, results)
    if any(row == 'ane-m5' for row, _ in catalog_cells(root)):
        stress = sorted(results.glob('*/ane-direct-stress.json'))
        require(stress, 'missing ANE stress evidence')
        for path in stress:
            stress_evidence(load(path))
    report = root / 'docs/evidence/benchmark' / s / 'report.json'
    # No version needs a speed comparison with other programs. One that is
    # published with a version must be complete and honest.
    if report.exists():
        benchmark(load(report), benchmark_cells(root))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['source', 'validate', 'extract'])
    parser.add_argument('--tag')
    parser.add_argument('--downloads', type=Path)
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--os-arch')
    args = parser.parse_args()
    root = Path.cwd()
    if args.mode == 'source':
        print(candidate_source(root, args.tag))
        return
    s = source(root) if args.mode == 'validate' else None
    entries = load(root / 'bench/parity/release-assets.json')['assets']
    if args.os_arch:
        entries = [e for e in entries if e['os_arch'] == args.os_arch]
    extract(args.downloads, args.assets, entries)
    if args.os_arch in (None, 'linux-x64'):
        require_causes(root, args.downloads)
    if args.mode == 'validate':
        inventory(entries, args.assets)
        evidence(root, s)
        subprocess.run([str((args.assets / 'linux-x64/ck-synapse').resolve()), 'certify', 'validate', '.'], check=True)


if __name__ == '__main__':
    main()
