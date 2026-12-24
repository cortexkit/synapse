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
NOTICES = 'THIRD-PARTY-NOTICES.md'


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


# Versions approved to publish without the competitor benchmark, each with who
# approved it and why. The key is the release version, so a waiver ends at the
# next version bump and the benchmark is required again.
BENCHMARK_WAIVERS = {
    '0.1.0-alpha.3': 'Ufuk, 2026-11-19: publish without the first competitor '
                     'benchmark; run it before the next release.',
}


def release_version(root):
    text = (root / 'crates/synapse-module/Cargo.toml').read_text()
    match = re.search(r'^version = "([^"]+)"$', text, re.M)
    require(match, 'module crate version missing')
    return match.group(1)


def source(root):
    """The commit whose packages a tag publishes: the tagged one, or its parent
    if the tagged commit adds only the benchmark report of that parent."""
    require(Path(git(root, 'rev-parse', '--show-toplevel')).resolve() == root.resolve(),
            'checkout must be the repository root')
    require(not git(root, 'status', '--porcelain'), 'dirty checkout')
    head, *parents = git(root, 'rev-list', '--parents', '-n', '1', 'HEAD').split()
    if len(parents) == 1:
        [parent] = parents
        changed = git(root, 'diff', '--name-only', '--no-renames', parent, head).splitlines()
        if changed and all(path.startswith(f'docs/evidence/benchmark/{parent}/') for path in changed):
            return parent
    return head


def candidate_source(root, tag):
    require(tag == 'v' + release_version(root), f'tag {tag} does not name version {release_version(root)}')
    s = source(root)
    release = json.loads(subprocess.check_output(['gh', 'release', 'view', 'candidate-' + s, '--json', 'isDraft'], cwd=root))
    require(release['isDraft'] is True, 'candidate must be a draft release')
    return s


def require_notices(archive, name):
    entries = [item for item in archive.infolist() if item.filename == NOTICES]
    require(len(entries) == 1, f'{name}: expected one root {NOTICES}, found {len(entries)}')
    [entry] = entries
    # ZIP writers on Windows can leave the Unix file type unset.
    mode = stat.S_IFMT(entry.external_attr >> 16)
    require(mode in {0, stat.S_IFREG} and not entry.external_attr & 0x10 and entry.file_size > 0,
            f'{name}: {NOTICES} must be a nonempty regular file')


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
        with zipfile.ZipFile(download / name) as archive:
            require_notices(archive, name)
            names_in_zip = archive.namelist()
            require(len(names_in_zip) == len(set(names_in_zip)), 'duplicate zip member')
            # The notices describe a ZIP, not the merged directory of executables.
            members = [member for member in names_in_zip if member != NOTICES]
            require(entry['binary'] in members, 'missing extracted binary: ' + name)
            for member in members:
                require(not Path(member).is_absolute() and '..' not in Path(member).parts and '\\' not in member, 'unsafe zip member')
                require(not (out / member).exists(), 'overlapping zip member: ' + member)
            archive.extractall(out, members)
        for path in out.iterdir():
            if path.name.startswith('ck-'):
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
        if binary == 'ck-synapse-worker-cuda.exe':
            require(e.get('runtime_files_from') == 'manifest.json', 'missing runtime manifest')
        if e.get('runtime_files_from'):
            file = assets / os_arch / binary
            manifest = load(file.parent / e['runtime_files_from'])
            require(manifest['worker_sha256'] == digest(file.read_bytes()), 'worker manifest mismatch')
            dlls = {p.name.lower(): digest(p.read_bytes()) for p in file.parent.rglob('*') if p.suffix.lower() == '.dll'}
            listed = {a['file'].lower(): a['sha256'] for a in manifest['runtime_files']}
            require(len(listed) == len(manifest['runtime_files']) and dlls == listed and 'nvcuda.dll' not in dlls, 'DLL manifest differs from zip')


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
    asr = QWEN_ASR in models
    models.discard(QWEN_ASR)
    profiles = [p for p in load(root / 'bench/parity/models.json')['profiles'].values()
                 if p.get('lane') == 'owned-cuda' and p['model'] in models]
    require({p['model'] for p in profiles} == models, 'missing CUDA profiles')
    if not models and not asr:
        return None
    floors = [p['cuda_min_driver_api'] for p in profiles]
    if asr:
        # Qwen3-ASR's worker LOAD validates this floor independently of the
        # converted-package profiles used by the other CUDA lanes.
        floors.append(13020)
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
    """Each CUDA model must have passed on exactly the oldest driver it declares."""
    lanes = catalog_lanes(root)
    floor = cuda_driver_floor(root, list(lanes))
    for model in cuda_models(lanes):
        # Only a result of today's engine code counts, as in `certify validate`.
        require(any(r['model'] == model and r['machine'].get('driver_api') == floor and
                    r['fingerprint'] == lanes[r['row_id'], model][1]['fingerprint']
                    for r in records if r['row_id'].startswith('cuda-')),
                f'missing CUDA {floor} boundary: ' + model)


def evidence(root, s):
    """Check what `ck-synapse certify validate` doesn't: that one checks every
    hardware result and that no catalog cell lacks one."""
    results = root / 'docs/evidence/certification'
    cuda_driver_boundary(root, [load(path) for path in sorted(results.glob('*/cuda-*/*.json'))])
    if any(row == 'ane-m5' for row, _ in catalog_cells(root)):
        stress = sorted(results.glob('*/ane-direct-stress.json'))
        require(stress, 'missing ANE stress evidence')
        for path in stress:
            stress_evidence(load(path))
    report = root / 'docs/evidence/benchmark' / s / 'report.json'
    # A report that exists is always checked, even for a waived version.
    if report.exists() or release_version(root) not in BENCHMARK_WAIVERS:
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
    if args.mode == 'validate':
        inventory(entries, args.assets)
        evidence(root, s)
        subprocess.run([str((args.assets / 'linux-x64/ck-synapse').resolve()), 'certify', 'validate', '.'], check=True)


if __name__ == '__main__':
    main()
