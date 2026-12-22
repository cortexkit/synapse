"""No-build release gates, separate from the candidate's record validator."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import stat
import subprocess
import zipfile

ROW_BACKENDS = {'vulkan-windows-amd': 'vulkan', 'vulkan-linux-amd': 'vulkan',
                'vulkan-linux-nvidia': 'vulkan', 'vulkan-windows-nvidia': 'vulkan',
                'cuda-linux-nvidia': 'cuda', 'cuda-windows-nvidia': 'cuda',
                'metal-m5': 'metal', 'ane-m5': 'ane'}
BOUND_ROWS = {
    'darwin-arm64': {'ck-synapse': {'metal-m5', 'ane-m5'}, 'ck-synapse-worker-ane-direct': {'ane-m5'}},
    'linux-x64': {'ck-synapse': {'cuda-linux-nvidia', 'vulkan-linux-amd', 'vulkan-linux-nvidia'},
                  'ck-synapse-worker-cuda': {'cuda-linux-nvidia'},
                  'ck-synapse-worker-vulkan': {'vulkan-linux-amd', 'vulkan-linux-nvidia'}},
    'windows-x64': {'ck-synapse': {'cuda-windows-nvidia', 'vulkan-windows-amd', 'vulkan-windows-nvidia'},
                    'ck-synapse-worker-cuda': {'cuda-windows-nvidia'},
                    'ck-synapse-worker-vulkan': {'vulkan-windows-amd', 'vulkan-windows-nvidia'}},
}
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


def transcribe_record(root, record):
    """Reject incomplete speech evidence before the candidate's full offline check."""
    r = record
    models = load(root / 'crates/synapse-module/src/catalog/models.json')['models']
    model = next((m for m in models if m['id'] == r['model']), None)
    if model is None or model.get('task') != 'transcribe':
        raise ValueError('speech catalog task mismatch')
    backend = ROW_BACKENDS[r['row_id']]
    lane = next((b for b in model['backends'] if b['backend'] == backend), None)
    if lane is None:
        raise ValueError('speech catalog lane missing')
    if r['model'] == QWEN_ASR:
        quantized_transcribe_record(root, r, lane)
        return
    require(r['fingerprint'] == lane['fingerprint'] and
            r['profile_id'] == r['model'] + '.' + lane['engine'], 'speech catalog pin mismatch')
    profile = load(root / 'bench/parity/models.json')['profiles'][r['profile_id']]
    speech = profile['transcribe']
    require(r['schema'] == 3 and r['operation'] == 'transcribe' and r['status'] == 'passed', 'speech schema or status mismatch')
    require(r['precision_class'] == speech.get('precision_class', 'fp32'), 'speech precision mismatch')
    maximum = r['max_duration_ms']
    require(type(maximum) is int and 0 < maximum <= speech['max_duration_ms'] and
            r['max_encoder_frames'] == (maximum * 16 // 160 + 7) // 8, 'speech maximum mismatch')
    measures = r['measurements']
    for field, ceiling in [('self_check_wall_ms', 2000), ('longest_progress_interval_ms', 120000)]:
        require(type(measures[field]) is int and 0 <= measures[field] < ceiling, 'speech timing gate: ' + field)
    require(r['self_check']['state'] == 'passed' and r['self_check']['fingerprints'] == [r['fingerprint']], 'speech self-check failed')
    require(isinstance(measures['ane_shapes'], list), 'speech shape inventory missing')
    if backend == 'ane':
        require(measures['ane_shapes'], 'ANE speech shape inventory empty')
        for shape in measures['ane_shapes']:
            executables = shape['executables']
            require(len(executables) == 24 and len({e['id'] for e in executables}) == 24 and
                    sorted(layer for e in executables for layer in e['layers']) == list(range(24)), 'ANE speech executable inventory failed')
    if backend in ('cuda', 'vulkan'):
        require(type(measures['peak_device_memory_bytes']) is int and measures['peak_device_memory_bytes'] > 0, 'speech peak memory missing')
    if backend == 'vulkan':
        require(measures['peak_device_memory_bytes'] <= profile['vulkan_min_device_local_bytes'] and
                type(measures['peak_storage_buffer_bytes']) is int and
                0 < measures['peak_storage_buffer_bytes'] <= profile['vulkan_min_storage_buffer_range'], 'Vulkan speech memory floor exceeded')
    graded = r['graded_fixtures']
    require(graded and r['executed_ladder'] and r['split_wer'], 'speech graded coverage missing')
    for rates in r['split_wer'].values():
        require(len(rates) == 2 and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in rates) and
                rates[1] - rates[0] <= 0.005, 'speech WER gate failed')
    for fixture in graded:
        require(fixture['lane_id'] == r['model'] + '-' + backend and fixture['fingerprint'] == r['fingerprint'] and
                fixture['integrity_passed'] is True, 'speech observation integrity failed')
        for part in ('encoder_output', 'decode_trace'):
            seal = fixture[part]
            require(seal['bytes'] == seal['reassembled_bytes'] and seal['sha256'] == seal['reassembled_sha256'] and
                    re.fullmatch('[a-f0-9]{64}', seal['sha256']) and seal['pages'] == (seal['bytes'] + 524287) // 524288,
                    'speech observation seal mismatch')
        require(fixture['trace_passed'] is True or (r['precision_class'] == 'fp16' and fixture['trace_error']), 'speech trace gate failed')
        if fixture['encoder_min_cosine'] is not None:
            minimum = fixture['encoder_min_cosine']
            require(math.isfinite(minimum) and -1 <= minimum <= 1 and
                    (r['precision_class'] == 'fp16' or minimum >= 0.999), 'speech encoder gate failed')
    for refusal in r['expected_refusals']:
        require(refusal['code'] == 'input_too_large' and refusal['field'] == 'input.audio' and
                refusal['limit'] == 'max_duration_ms' and refusal['max_duration_ms'] == maximum and
                refusal['max_encoder_frames'] == r['max_encoder_frames'] and refusal['duration_ms'] > maximum and
                refusal['worker_requests'] == refusal['shape_admissions'] == 0, 'speech expected refusal failed')
    rerun = r['observe_rerun']
    require(rerun['bit_identical'] is True and rerun['fixture_ids'], 'speech observe rerun missing')


def quantized_transcribe_record(root, record, lane):
    """Check identity before the extracted release binary regrades the measurements."""
    r = record
    require(r['schema'] == 4 and r['operation'] == 'transcribe' and
            r['family'] == 'qwen3-asr' and r['precision_class'] == 'quantized' and
            'status' not in r, 'Qwen3-ASR record class mismatch')
    require(r['lane_id'] == QWEN_ASR + '-' + lane['backend'] and
            r['fingerprint'] == lane['fingerprint'] and
            r['engine_revision'] == lane['asr']['revision'], 'Qwen3-ASR catalog pin mismatch')
    reference = root / 'bench/parity/reference'
    profile = (reference / 'qwen3-asr-quant-profile.json').read_bytes()
    require(r['quant_profile_sha256'] == digest(profile) and
            r['teacher_sha256'] == json.loads(profile)['teacher_sha256'] and
            r['corpus_sha256'] == digest((reference / 'qwen3-asr-corpus.json').read_bytes()),
            'Qwen3-ASR reference pin mismatch')
    require(all(isinstance(r.get(k), dict) for k in ('served', 'direct', 'memory')),
            'Qwen3-ASR measurement missing')
    require(r.get('owner_voice') is None or r['row_id'] in
            ('metal-m5', 'cuda-windows-nvidia', 'vulkan-windows-nvidia'), 'private aggregate on a non-owner row')


def record_key(record):
    return record['model'] if record['model'] == QWEN_ASR else record.get('lane_id', record['model'])


def record_has_evidence(record):
    # Quantized evidence has no pass flag. The release binary must still run
    # `certify validate` after this binding preflight.
    return record.get('schema') == 4 if record['model'] == QWEN_ASR else record.get('status') == 'passed'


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
    require(Path(git(root, 'rev-parse', '--show-toplevel')).resolve() == root.resolve(),
            'checkout must be the repository root')
    require(not git(root, 'status', '--porcelain'), 'dirty checkout')
    parents = git(root, 'rev-list', '--parents', '-n', '1', 'HEAD').split()
    require(len(parents) == 2, 'evidence commit must have exactly one parent')
    s = parents[1]
    for path in git(root, 'diff', '--name-only', '--no-renames', s, 'HEAD').splitlines():
        require(path.startswith('docs/evidence/'), 'non-evidence change: ' + path)
        if path.startswith('docs/evidence/certification/'):
            require(path.startswith('docs/evidence/certification/' + s + '/'), 'foreign certification change: ' + path)
    return s


def candidate_source(root):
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


def inventory(entries, assets, records, cells):
    require(len(entries) == len({e['asset'] for e in entries}), 'duplicate inventory entry')
    for e in entries:
        binary = e.get('binary', '')
        os_arch = e['os_arch']
        stem = binary.removesuffix('.exe')
        if e['asset'].endswith('.zip'):
            require(e['asset'] == f'{stem}-{os_arch}.zip' and binary.endswith('.exe') == os_arch.startswith('windows-'),
                    'zip name or executable differs from platform: ' + e['asset'])
        rows = e.get('rows', [])
        expected = BOUND_ROWS.get(os_arch, {}).get(stem, set())
        if not expected:
            require(e['binding'] == 'exempt' and e.get('reason') and not rows and 'runtime_files_from' not in e,
                    'asset with no certification rows must be exempt: ' + e['asset'])
            continue
        require(e['binding'] == 'certification' and set(rows) == expected and len(rows) == len(expected), 'lane binding rows differ')
        if stem == 'ck-synapse-worker-cuda' and os_arch == 'windows-x64':
            require(e.get('runtime_files_from') == 'manifest.json', 'missing runtime manifest binding')
    for e in entries:
        if e['binding'] == 'exempt':
            continue
        binary = e['binary']
        file = assets / e['os_arch'] / binary
        sha = digest(file.read_bytes())
        for row in e['rows']:
            require(row in ROW_BACKENDS, 'unknown binding row')
            for expected_row, model in cells:
                if expected_row == row:
                    passed = [r for r in records if r['row_id'] == row and record_key(r) == model and record_has_evidence(r)]
                    require(passed and all(any(a['sha256'] == sha and Path(a['file']).name == binary for a in r['executed_artifacts']) for r in passed), 'missing extracted binary binding: ' + binary)
        if e.get('runtime_files_from'):
            manifest = load(file.parent / e['runtime_files_from'])
            require(manifest['worker_sha256'] == sha, 'worker manifest mismatch')
            dlls = {p.name.lower(): digest(p.read_bytes()) for p in file.parent.rglob('*') if p.suffix.lower() == '.dll'}
            listed = {a['file'].lower(): a['sha256'] for a in manifest['runtime_files']}
            require(len(listed) == len(manifest['runtime_files']) and dlls == listed and 'nvcuda.dll' not in dlls, 'DLL manifest differs from zip')
            for r in records:
                if r['row_id'] == 'cuda-windows-nvidia' and record_has_evidence(r):
                    recorded = {Path(a['file']).name.lower(): a['sha256'] for a in r['executed_artifacts'] if a['file'].lower().endswith('.dll')}
                    require(recorded == dlls, 'record DLL set differs from manifest')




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


def evidence(root, s, assets, entries):
    cert = root / 'docs/evidence/certification' / s
    lanes = catalog_lanes(root)
    cells = list(lanes)
    paths = [cert / row / (key + '.json') for row, key in cells]
    records = [load(path) for path in paths]
    for path in cert.rglob('*.json'):
        obj = load(path)
        if 'source_commit' in obj:
            require(obj['source_commit'] == s, 'foreign record source')
        if path != cert / 'ane-direct-stress.json':
            require(path in paths, 'unexpected certification record: ' + str(path.relative_to(cert)))
    for r, (row, key) in zip(records, cells):
        model, lane = lanes[row, key]
        require(r['source_commit'] == s and r['row_id'] == row and r['model'] == model['id']
                and (r['model'] == QWEN_ASR or r.get('lane_id') == (key if 'variant' in lane else None)), 'record path mismatch')
        require(record_has_evidence(r), 'record must carry passing evidence')
        if model.get('task') == 'transcribe' or r.get('operation') == 'transcribe':
            transcribe_record(root, r)
        # Records store hardware UUIDs only as salted digests;
        # a raw value means the record came from an older or altered producer.
        machine = r.get('machine') or {}
        require('platform_uuid' not in machine and 'uuid' not in (machine.get('gpu') or {}),
                'raw hardware UUID in certification record')
    inventory(entries, assets, records, cells)
    driver_floor = cuda_driver_floor(root, cells)
    for model in cuda_models(cells):
        require(any(r['model'] == model and r['row_id'].startswith('cuda-') and record_has_evidence(r) and r['machine'].get('driver_api') == driver_floor for r in records), f'missing CUDA {driver_floor} boundary: ' + model)
    if any(r['row_id'] == 'ane-m5' and record_has_evidence(r) for r in records):
        stress = load(cert / 'ane-direct-stress.json')
        stress_evidence(stress)
    require((cert / 'RELEASE-NOTES.md').is_file(), 'missing release notes')
    report = root / 'docs/evidence/benchmark' / s / 'report.json'
    # A report that exists is always checked, even for a waived version.
    if report.exists() or release_version(root) not in BENCHMARK_WAIVERS:
        benchmark(load(report), benchmark_cells(root))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['source', 'validate', 'extract'])
    parser.add_argument('--downloads', type=Path)
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--os-arch')
    args = parser.parse_args()
    root = Path.cwd()
    if args.mode == 'source':
        print(candidate_source(root))
        return
    s = source(root) if args.mode == 'validate' else None
    entries = load(root / 'bench/parity/release-assets.json')['assets']
    if args.os_arch:
        entries = [e for e in entries if e['os_arch'] == args.os_arch]
    extract(args.downloads, args.assets, entries)
    if args.mode == 'validate':
        evidence(root, s, args.assets, entries)
        subprocess.run([str((args.assets / 'linux-x64/ck-synapse').resolve()), 'certify', 'validate', '--assets', str(args.assets.resolve()), '.'], check=True)


if __name__ == '__main__':
    main()
