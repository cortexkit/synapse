import copy
import json
import re
from pathlib import Path
from typing import Any
import subprocess
import tempfile
import unittest
import zipfile
from unittest.mock import patch
import check
import smoke
import promote


MODELS = ('gte-modernbert-base', 'gte-reranker-modernbert-base',
          'qwen3-embedding-0.6b', 'qwen3-reranker-0.6b')
ROWS = tuple(check.ROW_BACKENDS)
REPO = Path(__file__).resolve().parents[2]


class ReleaseChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.catalog = {'models': [
            {'id': model, 'backends': [{'backend': backend} for backend in backends]}
            for model, backends in zip(MODELS, (
                ('metal', 'ane', 'cuda', 'vulkan'), ('metal', 'cuda', 'vulkan'),
                ('metal', 'ane', 'cuda', 'vulkan'), ('ane', 'cuda', 'vulkan')))]}
        self.catalog_path = self.root / 'crates/synapse-module/src/catalog/models.json'
        self.catalog_path.parent.mkdir(parents=True)
        self.write_catalog()

    def write_catalog(self):
        self.catalog_path.write_text(json.dumps(self.catalog))

    def cells(self):
        return check.catalog_cells(self.root)

    def rejects(self, function, *args):
        with self.assertRaises((ValueError, FileNotFoundError)):
            function(*args)

    def records(self) -> list[dict[str, Any]]:
        return [dict(row_id=row, model=model, status='passed', source_commit='a' * 40,
                     machine={'driver_api': 13020}, executed_artifacts=[], fingerprint='catalog')
                for row, model in self.cells()]

    def report(self) -> dict[str, Any]:
        return {'cells': [dict(row_id=row, model=model, status='measured',
                               metrics={'p50': 100}, probe={'exit_code': 0, 'stdout': '', 'stderr': ''},
                               inline_max_items=8, embedding=[{'batch_size': 128, 'request_path': 'job'}])
                          for row, model in self.cells()]}

    def test_rust_and_python_row_tables_agree(self):
        rust = (REPO / 'crates/synapse-certify/src/catalog.rs').read_text()
        table = re.search(r'pub const ROW_BACKENDS:.*?=\s*\[(.*?)\];', rust, re.S)
        assert table is not None, 'Rust ROW_BACKENDS table not found'
        pairs = re.findall(r'\("([^"]+)",\s*"([^"]+)"\)', table.group(1))
        self.assertEqual(pairs, list(check.ROW_BACKENDS.items()))

    def test_catalog_cells_follow_declared_backends(self):
        expected = {(row, model) for row in ROWS for model in MODELS}
        expected -= {('metal-m5', 'qwen3-reranker-0.6b'),
                     ('ane-m5', 'gte-reranker-modernbert-base')}
        self.assertEqual(set(self.cells()), expected)
        self.catalog['models'] = [{'id': 'single', 'backends': [{'backend': 'metal'}]}]
        self.write_catalog()
        self.assertEqual(self.cells(), [('metal-m5', 'single')])

    def test_transcribe_cells_are_certified_but_not_competitor_benchmarked(self):
        self.catalog['models'].append({'id': 'speech', 'task': 'transcribe',
                                       'backends': [{'backend': backend} for backend in ('metal', 'ane', 'cuda', 'vulkan')]})
        self.write_catalog()
        speech = {(row, 'speech') for row in ROWS}
        self.assertEqual(set(self.cells()) - set(check.benchmark_cells(self.root)), speech)
        self.assertTrue(speech <= set(self.cells()))

    def test_variant_adds_a_certification_key_without_a_second_benchmark_model(self):
        legacy = self.cells()
        benchmark = check.benchmark_cells(self.root)
        model = self.catalog['models'][1]
        model['backends'].append({'backend': 'metal', 'variant': 'f16'})
        self.write_catalog()
        key = ('metal-m5', model['id'] + '-metal-f16')
        self.assertEqual(set(self.cells()) - set(legacy), {key})
        self.assertEqual(check.catalog_lanes(self.root)[key][0], model)
        self.assertEqual(check.benchmark_cells(self.root), benchmark)

    def test_transcribe_release_gate_refuses_missing_measurements_and_false_gates(self):
        model = 'parakeet-tdt-0.6b-v3'
        profile = model + '.owned-cuda'
        self.catalog['models'].append({'id': model, 'task': 'transcribe', 'backends': [
            {'backend': 'cuda', 'engine': 'owned-cuda', 'fingerprint': 'pin'}]})
        self.write_catalog()
        manifest = self.root / 'bench/parity/models.json'
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({'profiles': {profile: {'transcribe': {'max_duration_ms': 600000}}}}))
        seal = {'bytes': 40, 'reassembled_bytes': 40, 'sha256': 'a' * 64, 'reassembled_sha256': 'a' * 64, 'pages': 1}
        record: dict[str, Any] = dict(schema=3, row_id='cuda-linux-nvidia', model=model, operation='transcribe', profile_id=profile,
                      fingerprint='pin', status='passed', precision_class='fp32', max_duration_ms=600000, max_encoder_frames=7500,
                      measurements=dict(self_check_wall_ms=1999, longest_progress_interval_ms=119999, ane_shapes=[], peak_device_memory_bytes=1),
                      self_check={'state': 'passed', 'fingerprints': ['pin']}, executed_ladder=['ladder-600000ms'],
                      split_wer={'test-clean': [0.1, 0.1]}, expected_refusals=[], observe_rerun={'bit_identical': True, 'fixture_ids': ['fixture']},
                      graded_fixtures=[dict(id='fixture', lane_id=model + '-cuda', fingerprint='pin', integrity_passed=True,
                                            encoder_output=seal, decode_trace=seal, trace_passed=True, trace_error=None, encoder_min_cosine=1.0)])
        check.transcribe_record(self.root, record)
        for field in ['self_check_wall_ms', 'longest_progress_interval_ms', 'ane_shapes', 'peak_device_memory_bytes']:
            bad = copy.deepcopy(record)
            del bad['measurements'][field]
            with self.assertRaises((ValueError, KeyError)):
                check.transcribe_record(self.root, bad)
        for field, value in [('trace_passed', False), ('integrity_passed', False), ('encoder_min_cosine', 0.998), ('fingerprint', 'wrong')]:
            bad = copy.deepcopy(record)
            bad['graded_fixtures'][0][field] = value
            self.rejects(check.transcribe_record, self.root, bad)
        for field, value in [('self_check_wall_ms', 2000), ('longest_progress_interval_ms', 120000), ('peak_device_memory_bytes', 0)]:
            bad = copy.deepcopy(record)
            bad['measurements'][field] = value
            self.rejects(check.transcribe_record, self.root, bad)

    def test_qwen_asr_release_requires_all_seven_catalog_cells(self):
        entries, _, assets, _, _ = self.evidence_fixture()
        self.catalog['models'].append({'id': check.QWEN_ASR, 'task': 'transcribe',
                                      'backends': [{'backend': b} for b in ('metal', 'cuda', 'vulkan')]})
        self.write_catalog()
        expected = {(row, check.QWEN_ASR) for row in ROWS if row != 'ane-m5'}
        self.assertEqual({cell for cell in self.cells() if cell[1] == check.QWEN_ASR}, expected)
        self.assertTrue(expected.isdisjoint(check.benchmark_cells(self.root)))
        with self.assertRaisesRegex(FileNotFoundError, r'qwen3-asr-1\.7b\.json'):
            check.evidence(self.root, 'a' * 40, assets, entries)

    def test_qwen_asr_quantized_envelope_uses_the_pinned_profile_not_a_pass_flag(self):
        self.catalog['models'].append({'id': check.QWEN_ASR, 'task': 'transcribe', 'backends': [
            {'backend': 'metal', 'fingerprint': 'pin', 'asr': {'revision': 'metal-asr'}}]})
        self.write_catalog()
        reference = self.root / 'bench/parity/reference'
        reference.mkdir(parents=True)
        profile = b'{"teacher_sha256":"teacher"}'
        corpus = b'{"cases":[]}'
        (reference / 'qwen3-asr-quant-profile.json').write_bytes(profile)
        (reference / 'qwen3-asr-corpus.json').write_bytes(corpus)
        record = dict(schema=4, model=check.QWEN_ASR, operation='transcribe', row_id='metal-m5',
                      lane_id=check.QWEN_ASR + '-metal', fingerprint='pin', family='qwen3-asr',
                      precision_class='quantized', engine_revision='metal-asr', teacher_sha256='teacher',
                      quant_profile_sha256=check.digest(profile), corpus_sha256=check.digest(corpus),
                      served={}, direct={}, memory={})
        check.transcribe_record(self.root, record)
        self.rejects(check.transcribe_record, self.root, dict(record, status='passed'))
        self.rejects(check.transcribe_record, self.root, dict(record, teacher_sha256='another teacher'))

    def test_removing_cuda_removes_cells_profiles_and_refuses_leftover(self):
        entries, records, assets, cert, report_dir = self.evidence_fixture()
        before = set(self.cells())
        model = MODELS[0]
        dropped = {('cuda-linux-nvidia', model), ('cuda-windows-nvidia', model)}
        self.catalog['models'][0]['backends'] = [lane for lane in self.catalog['models'][0]['backends']
                                               if lane['backend'] != 'cuda']
        self.write_catalog()
        self.assertEqual(set(self.cells()), before - dropped)
        manifest_path = self.root / 'bench/parity/models.json'
        manifest = check.load(manifest_path)
        del manifest['profiles'][model + '.owned-cuda']
        manifest_path.write_text(json.dumps(manifest))
        self.assertEqual(check.cuda_driver_floor(self.root, self.cells()), 13020)
        other_profile = manifest['profiles'].pop(MODELS[1] + '.owned-cuda')
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'missing CUDA profiles'):
            check.cuda_driver_floor(self.root, self.cells())
        manifest['profiles'][MODELS[1] + '.owned-cuda'] = other_profile
        manifest_path.write_text(json.dumps(manifest))
        report = self.report()
        (report_dir / 'report.json').write_text(json.dumps(report))
        for row, removed_model in dropped:
            (cert / row / (removed_model + '.json')).unlink()
        check.evidence(self.root, 'a' * 40, assets, entries)
        other = cert / 'metal-m5' / (model + '.json')
        original = other.read_text()
        other.unlink()
        self.rejects(check.evidence, self.root, 'a' * 40, assets, entries)
        other.write_text(original)
        leftover = next(r for r in records if (r['row_id'], r['model']) in dropped)
        (cert / leftover['row_id'] / (model + '.json')).write_text(json.dumps(leftover))
        with self.assertRaisesRegex(ValueError, 'unexpected certification record'):
            check.evidence(self.root, 'a' * 40, assets, entries)

    def test_no_cuda_lanes_need_no_cuda_profiles_or_bindings(self):
        entries, records, assets, cert, report_dir = self.evidence_fixture()
        for model in self.catalog['models']:
            model['backends'] = [lane for lane in model['backends'] if lane['backend'] != 'cuda']
        self.write_catalog()
        (self.root / 'bench/parity/models.json').write_text('{"profiles": {}}')
        self.assertIsNone(check.cuda_driver_floor(self.root, self.cells()))
        for record in records:
            if record['row_id'].startswith('cuda-'):
                (cert / record['row_id'] / (record['model'] + '.json')).unlink()
        (report_dir / 'report.json').write_text(json.dumps(self.report()))
        check.evidence(self.root, 'a' * 40, assets, entries)

    def test_benchmark_support_and_completeness(self):
        report = self.report()
        amd = report['cells'][0]
        amd.update(status='hardware_unavailable', metrics={'p50': None}, cause='TEI requires CUDA',
                   probe={'exit_code': 2, 'stdout': '', 'stderr': 'TEI requires CUDA'})
        check.benchmark(report, self.cells())
        for edit in ('missing_row', 'missing_model', 'extra_cell', 'metric', 'probe', 'unsupported_success', 'inline'):
            bad = copy.deepcopy(report)
            if edit == 'missing_row':
                bad['cells'] = [c for c in bad['cells'] if c['row_id'] != ROWS[-1]]
            elif edit == 'missing_model':
                bad['cells'] = [c for c in bad['cells'] if c['model'] != MODELS[-1]]
            elif edit == 'extra_cell':
                extra = copy.deepcopy(bad['cells'][0])
                extra.update(row_id='metal-m5', model='qwen3-reranker-0.6b')
                bad['cells'].append(extra)
            elif edit == 'metric':
                bad['cells'][0]['metrics']['p50'] = 1
            elif edit == 'probe':
                bad['cells'][1]['probe']['exit_code'] = 2
            elif edit == 'unsupported_success':
                bad['cells'][0].update(status='model_unsupported')
                bad['cells'][0]['probe']['exit_code'] = 0
            else:
                bad['cells'][1]['embedding'][0].pop('request_path')
            with self.subTest(edit=edit):
                self.rejects(check.benchmark, bad, self.cells())

    def test_benchmark_waiver_applies_only_to_its_version(self):
        entries, _, assets, _, report_dir = self.evidence_fixture()
        (report_dir / 'report.json').unlink()
        module = self.root / 'crates/synapse-module/Cargo.toml'
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text('[package]\nname = "synapse-module"\nversion = "0.1.0-alpha.3"\n')
        check.evidence(self.root, 'a' * 40, assets, entries)
        module.write_text('[package]\nname = "synapse-module"\nversion = "0.1.0-alpha.4"\n')
        self.rejects(check.evidence, self.root, 'a' * 40, assets, entries)

    def test_benchmark_refuses_dropped_status(self):
        report = self.report()
        report['cells'][-1].update(status='dropped', metrics={'p50': None})
        with self.assertRaisesRegex(ValueError, 'invalid benchmark status'):
            check.benchmark(report, self.cells())

    def git(self, *args):
        return check.git(self.root, *args)

    def commit(self, message):
        self.git('add', '.')
        self.git('commit', '-qm', message)
        return self.git('rev-parse', 'HEAD')

    def source_fixture(self):
        self.git('init', '-q')
        self.git('config', 'user.email', 'test@example.com')
        self.git('config', 'user.name', 'test')
        self.git('config', 'maintenance.auto', 'false')
        self.git('config', 'gc.auto', '0')
        (self.root / '.gitignore').write_text('ignored-checkout/\n')
        s = self.commit('source')
        note = self.root / 'docs/evidence/note.md'
        note.parent.mkdir(parents=True)
        note.write_text('Evidence')
        self.commit('evidence')
        self.assertEqual(check.source(self.root), s)
        return s

    def test_source_refuses_dirty_checkout(self):
        self.source_fixture()
        for state in ('untracked', 'unstaged', 'staged'):
            path = self.root / ('new.txt' if state == 'untracked' else '.gitignore')
            original = path.read_text() if path.exists() else None
            path.write_text('dirty')
            if state == 'staged':
                self.git('add', '.gitignore')
            with self.subTest(state=state), self.assertRaisesRegex(ValueError, 'dirty checkout'):
                check.source(self.root)
            if original is None:
                path.unlink()
            else:
                path.write_text(original)
                self.git('add', '.gitignore')
        check.source(self.root)

    def test_source_refuses_ignored_checkout_with_altered_fixture_index(self):
        s = self.source_fixture()
        checkout = self.root / 'ignored-checkout'
        index = check.load(REPO / 'bench/parity/fixtures/index.json')
        for entry in index.values():
            path = checkout / 'bench/parity' / entry['path']
            path.parent.mkdir(parents=True, exist_ok=True)
            data = (REPO / 'bench/parity' / entry['path']).read_bytes() + b'\n'
            path.write_bytes(data)
            entry['sha256'] = check.digest(data)
        (checkout / 'bench/parity/fixtures/index.json').write_text(json.dumps(index))
        catalog = checkout / 'crates/synapse-module/src/catalog/models.json'
        catalog.parent.mkdir(parents=True)
        catalog.write_text(self.catalog_path.read_text())
        self.assertEqual(check.git(checkout, 'rev-parse', 'HEAD'), self.git('rev-parse', 'HEAD'))
        self.assertEqual(check.git(checkout, 'rev-parse', 'HEAD^'), s)
        self.assertEqual(self.git('status', '--porcelain'), '')
        for entry in index.values():
            self.assertEqual(check.digest((checkout / 'bench/parity' / entry['path']).read_bytes()), entry['sha256'])
        with self.assertRaisesRegex(ValueError, 'checkout must be the repository root'):
            check.source(checkout)

    def test_source_parent_and_prior_evidence(self):
        self.git('init', '-q')
        self.git('config', 'user.email', 'test@example.com')
        self.git('config', 'user.name', 'test')
        # The amends and the reset below can trigger git's automatic maintenance,
        # which newer git runs detached in the background. A background writer can
        # still be filling .git/objects/pack when the temporary directory is
        # removed, failing cleanup with "Directory not empty". Keep the test repo
        # free of background writers.
        self.git('config', 'maintenance.auto', 'false')
        self.git('config', 'gc.auto', '0')
        prior = self.root / 'docs/evidence/certification' / ('1' * 40)
        prior.mkdir(parents=True)
        (prior / 'old.json').write_text('{}')
        s = self.commit('source')
        cert = self.root / 'docs/evidence/certification' / s
        cert.mkdir()
        (cert / 'new.json').write_text('{}')
        self.commit('evidence')
        self.assertEqual(check.source(self.root), s)
        (prior / 'old.json').write_text('{"changed":true}')
        self.git('add', '.')
        self.git('commit', '--amend', '--no-edit', '-q')
        self.rejects(check.source, self.root)
        (self.root / 'code.rs').write_text('bad')
        self.git('add', '.')
        self.git('commit', '--amend', '--no-edit', '-q')
        self.rejects(check.source, self.root)
        tree = self.git('rev-parse', 'HEAD^{tree}')
        merged = self.git('commit-tree', tree, '-p', self.git('rev-parse', 'HEAD'), '-p', s, '-m', 'merge')
        self.git('reset', '--hard', merged)
        self.rejects(check.source, self.root)

    def fixture_inventory(self):
        entries = check.load(Path(__file__).resolve().parents[2] / 'bench/parity/release-assets.json')['assets']
        records = self.records()
        download = self.root / 'download'
        assets = self.root / 'assets'
        download.mkdir()
        for e in entries:
            p = download / e['asset']
            if p.suffix == '.zip':
                with zipfile.ZipFile(p, 'w') as z:
                    data = e['binary'].encode()
                    z.writestr(e['binary'], data)
                    z.writestr(check.NOTICES, f'Notices for {e["binary"]}')
                    if e.get('runtime_files_from'):
                        z.writestr('runtime.dll', b'runtime')
                        z.writestr('manifest.json', json.dumps({'worker_sha256': check.digest(data), 'runtime_files': [{'file': 'runtime.dll', 'sha256': check.digest(b'runtime')}]}))
                        z.writestr('licenses/x-cuda_cudart/LICENSE', b'runtime terms')
                for r in records:
                    if r['row_id'] in e.get('rows', []):
                        r['executed_artifacts'].append({'file': e['os_arch'] + '/' + e['binary'], 'sha256': check.digest(data)})
                        if e.get('runtime_files_from'):
                            r['executed_artifacts'].append({'file': 'windows-x64/runtime.dll', 'sha256': check.digest(b'runtime')})
            else:
                p.write_text('{}')
            (download / (p.name + '.sha256')).write_text(check.digest(p.read_bytes()) + '  ' + p.name + '\n')
        check.extract(download, assets, entries)
        return entries, records, assets, download

    def test_legacy_and_new_inventory_pass(self):
        entries, records, assets, _ = self.fixture_inventory()
        check.inventory(entries, assets, records, self.cells())
        cuda = assets / 'windows-x64'
        self.assertEqual((cuda / 'licenses/x-cuda_cudart/LICENSE').read_bytes(), b'runtime terms')
        self.assertTrue((cuda / 'manifest.json').is_file())
        self.assertFalse((cuda / check.NOTICES).exists())

    def test_extract_refuses_zip_without_regular_root_notices(self):
        name = 'ck-synapse-linux-x64.zip'
        entries = [{'asset': name, 'binary': 'ck-synapse', 'os_arch': 'linux-x64'}]
        downloads = self.root / 'downloads'
        downloads.mkdir()
        zip_path = downloads / name
        symbolic = zipfile.ZipInfo('THIRD-PARTY-NOTICES.md')
        symbolic.external_attr = 0o120777 << 16
        for notice, data in ((None, b''), ('licenses/THIRD-PARTY-NOTICES.md', b'nested'),
                             ('THIRD-PARTY-NOTICES.md', b''), (symbolic, b'elsewhere')):
            with self.subTest(notice=notice), zipfile.ZipFile(zip_path, 'w') as archive:
                archive.writestr('ck-synapse', b'module')
                if notice is not None:
                    archive.writestr(notice, data)
            (downloads / (name + '.sha256')).write_text(check.digest(zip_path.read_bytes()) + '  ' + name)
            with self.assertRaisesRegex(ValueError, 'THIRD-PARTY-NOTICES.md'):
                check.extract(downloads, self.root / 'out', entries)

    def test_inventory_requires_each_declared_cell_binding(self):
        entries, records, assets, _ = self.fixture_inventory()
        records.pop()
        with self.assertRaisesRegex(ValueError, 'missing extracted binary binding'):
            check.inventory(entries, assets, records, self.cells())

    def test_arm_assets_require_bytes_and_sidecars_but_not_records(self):
        entries, _, assets, download = self.fixture_inventory()
        arm_entries = [e for e in entries if e['os_arch'] in ('linux-arm64', 'windows-arm64')]
        check.inventory(arm_entries, assets, [], [])
        name = 'ck-synapse-worker-vulkan-windows-arm64.zip'
        arm_worker = next(e for e in arm_entries if e['asset'] == name)
        arm_worker['rows'] = ['vulkan-windows-amd']
        with self.assertRaisesRegex(ValueError, 'no certification rows'):
            check.inventory(arm_entries, assets, [], [])
        arm_worker.pop('rows')
        (download / (name + '.sha256')).unlink()
        with self.assertRaisesRegex(ValueError, 'candidate inventory differs'):
            check.extract(download, self.root / 'out', entries)
        with zipfile.ZipFile(download / name, 'w') as archive:
            archive.writestr('not-the-worker.exe', b'other binary')
            archive.writestr(check.NOTICES, b'notices')
        p = download / (name + '.sha256')
        p.write_text(check.digest((download / name).read_bytes()) + '  ' + name + '\n')
        with self.assertRaisesRegex(ValueError, 'missing extracted binary: ' + re.escape(name)):
            check.extract(download, self.root / 'out', entries)

    def test_certification_requires_passed_status(self):
        entries, records, assets, cert, _ = self.evidence_fixture()
        record = records[-1]
        record['status'] = 'dropped'
        (cert / record['row_id'] / (record['model'] + '.json')).write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'record must carry passing evidence'):
            check.evidence(self.root, 'a' * 40, assets, entries)

    def test_undeclared_or_absent_asset_and_sidecar(self):
        entries, records, assets, download = self.fixture_inventory()
        retired = download / 'ck-synapse-worker-decode-darwin-arm64.zip'
        retired.write_bytes(b'undeclared worker')
        self.rejects(check.extract, download, self.root / 'out', entries)
        retired.unlink()
        first = download / entries[0]['asset']
        first.unlink()
        self.rejects(check.extract, download, self.root / 'out', entries)

    def test_inventory_has_no_separate_cli_asset(self):
        entries, _records, _assets, _download = self.fixture_inventory()
        for entry in entries:
            self.assertNotEqual(entry.get('binary', '').removesuffix('.exe'), 'ck-synapse-opctl')

    def test_exempt_lane_binary_and_zip_digest_fail(self):
        entries, records, assets, download = self.fixture_inventory()
        bad = copy.deepcopy(entries)
        for e in bad:
            if e.get('binary') == 'ck-synapse-worker-vulkan':
                e.update(binding='exempt', reason='not certified')
        self.rejects(check.inventory, bad, assets, records, self.cells())
        records[4]['executed_artifacts'][0]['sha256'] = check.digest((download / 'ck-synapse-linux-x64.zip').read_bytes())
        self.rejects(check.inventory, entries, assets, records, self.cells())

    def test_missing_manifest_dll_or_record_dll_and_extra_dll_fail(self):
        entries, records, assets, _ = self.fixture_inventory()
        manifest_path = assets / 'windows-x64/manifest.json'
        original = manifest_path.read_text()
        m = json.loads(original)
        m['runtime_files'] = []
        manifest_path.write_text(json.dumps(m))
        self.rejects(check.inventory, entries, assets, records, self.cells())
        manifest_path.write_text(original)
        r = next(r for r in records if r['row_id'] == 'cuda-windows-nvidia')
        r['executed_artifacts'] = [a for a in r['executed_artifacts'] if not a['file'].endswith('.dll')]
        self.rejects(check.inventory, entries, assets, records, self.cells())
        r['executed_artifacts'].append({'file': 'runtime.dll', 'sha256': check.digest(b'runtime')})
        r['executed_artifacts'].append({'file': 'extra.dll', 'sha256': '0' * 64})
        self.rejects(check.inventory, entries, assets, records, self.cells())

    def stress_fixture(self) -> dict[str, Any]:
        return dict(schema=1, kind='development', harness_profile='release', source_commit='a' * 40,
                    machine={'model_identifier': 'Mac17,2'},
                    os={'version': '26.0', 'build': 'fixture'}, load_1_5_15_start=[0, 0, 0],
                    load_1_5_15_end=[0, 0, 0], request_count=37, completed_count=37,
                    request_errors=[], sample_count=2, samples=[{'model': [128]}, {}],
                    max_resident_per_model=1, max_resident_total=1, admitted_count=1, evicted_count=1,
                    shape_not_admitted_count=0, leased_evict_count=0, no_ane_resources={'count': 0},
                    ane_lane_busy={'status': 'passed'}, metal_ranking_check={'status': 'skipped', 'reason': 'no Metal comparison in fixture'},
                    reranker_pool_check={'finite': 'passed', 'byte_identical_repeats': 'passed'})

    def test_stress_real_resource_failure_refused(self):
        entries, _, assets, cert, _ = self.evidence_fixture()
        stress = self.stress_fixture()
        stress.update(completed_count=4, request_errors=['no ANE resources'] * 33,
                      no_ane_resources={'count': 33})
        (cert / 'ane-direct-stress.json').write_text(json.dumps(stress))
        self.rejects(check.evidence, self.root, 'a' * 40, assets, entries)

    def test_stress_completion_required(self):
        stress = self.stress_fixture()
        check.stress_evidence(stress)
        stress['completed_count'] = 4
        self.rejects(check.stress_evidence, stress)

    def test_stress_request_errors_forbidden(self):
        stress = self.stress_fixture()
        stress['request_errors'] = ['no ANE resources']
        self.rejects(check.stress_evidence, stress)

    def test_stress_resource_exhaustion_forbidden(self):
        stress = self.stress_fixture()
        stress['no_ane_resources']['count'] = 33
        self.rejects(check.stress_evidence, stress)

    def test_stress_reranker_pool_must_pass(self):
        for field in ('finite', 'byte_identical_repeats'):
            stress = self.stress_fixture()
            stress['reranker_pool_check'][field] = 'failed'
            with self.subTest(field=field):
                self.rejects(check.stress_evidence, stress)

    def test_driver_floor_from_agreeing_profiles(self):
        profiles = {m + '.owned-cuda': {'lane': 'owned-cuda', 'model': m, 'cuda_min_driver_api': 13020} for m in MODELS}
        (self.root / 'bench/parity').mkdir(parents=True)
        manifest = self.root / 'bench/parity/models.json'
        manifest.write_text(json.dumps({'profiles': profiles}))
        self.assertEqual(check.cuda_driver_floor(self.root, self.cells()), 13020)
        for p in profiles.values():
            p['cuda_min_driver_api'] = 13040
        manifest.write_text(json.dumps({'profiles': profiles}))
        self.assertEqual(check.cuda_driver_floor(self.root, self.cells()), 13040)
        profiles[MODELS[-1] + '.owned-cuda']['cuda_min_driver_api'] = 13080
        manifest.write_text(json.dumps({'profiles': profiles}))
        self.rejects(check.cuda_driver_floor, self.root, self.cells())

    def evidence_fixture(self):
        entries, records, assets, _ = self.fixture_inventory()
        cert = self.root / 'docs/evidence/certification' / ('a' * 40)
        cert.mkdir(parents=True)
        for r in records:
            path = cert / r['row_id'] / (r['model'] + '.json')
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(r))
        (cert / 'ane-direct-stress.json').write_text(json.dumps(self.stress_fixture()))
        manifest = self.root / 'bench/parity/models.json'
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({'profiles': {m + '.owned-cuda': {'lane': 'owned-cuda', 'model': m, 'cuda_min_driver_api': 13020} for m in MODELS}}))
        (cert / 'RELEASE-NOTES.md').write_text('Catalog lane certification')
        report_dir = self.root / 'docs/evidence/benchmark' / ('a' * 40)
        report_dir.mkdir(parents=True)
        (report_dir / 'report.json').write_text(json.dumps(self.report()))
        return entries, records, assets, cert, report_dir

    def test_raw_hardware_uuid_refused(self):
        stress = self.stress_fixture()
        check.stress_evidence(stress)
        stress['machine']['platform_uuid'] = '4F3A2B1C-0D9E-4A7B-8C6D-5E4F3A2B1C0D'
        self.rejects(check.stress_evidence, stress)
        entries, records, assets, cert, _ = self.evidence_fixture()
        check.evidence(self.root, 'a' * 40, assets, entries)
        for row, edit in (('metal-m5', {'platform_uuid': '4F3A2B1C-0D9E-4A7B-8C6D-5E4F3A2B1C0D'}),
                          ('cuda-linux-nvidia', {'gpu': {'uuid': 'GPU-7D1C9E2A-3B4F-4C5D-8E6F-0A1B2C3D4E5F'}})):
            r = next(r for r in records if r['row_id'] == row and r['model'] == MODELS[0])
            path = cert / row / (r['model'] + '.json')
            original = path.read_text()
            changed = copy.deepcopy(r)
            changed['machine'].update(edit)
            path.write_text(json.dumps(changed))
            with self.subTest(row=row):
                self.rejects(check.evidence, self.root, 'a' * 40, assets, entries)
            path.write_text(original)
        check.evidence(self.root, 'a' * 40, assets, entries)

    def test_driver_boundary_and_foreign_source_fail(self):
        entries, records, assets, cert, _ = self.evidence_fixture()
        check.evidence(self.root, 'a' * 40, assets, entries)
        for row, api in [('cuda-linux-nvidia', 13040), ('cuda-windows-nvidia', 13080)]:
            r = next(r for r in records if r['row_id'] == row and r['model'] == MODELS[0])
            path = cert / row / (r['model'] + '.json')
            r['machine']['driver_api'] = api
            path.write_text(json.dumps(r))
        self.rejects(check.evidence, self.root, 'a' * 40, assets, entries)
        for r in records:
            r['machine']['driver_api'] = 13020
            (cert / r['row_id'] / (r['model'] + '.json')).write_text(json.dumps(r))
        (cert / 'foreign.json').write_text(json.dumps({'source_commit': 'b' * 40}))
        self.rejects(check.evidence, self.root, 'a' * 40, assets, entries)
        (cert / 'foreign.json').unlink()
        (cert / ROWS[0] / (MODELS[0] + '.json')).unlink()
        self.rejects(check.evidence, self.root, 'a' * 40, assets, entries)

    def test_stress_required_without_retired_transition(self):
        entries, _, assets, cert, report_dir = self.evidence_fixture()
        stress_path = cert / 'ane-direct-stress.json'
        stress = check.load(stress_path)
        stress['leased_evict_count'] = 1
        stress_path.write_text(json.dumps(stress))
        self.rejects(check.evidence, self.root, 'a' * 40, assets, entries)
        stress_path.unlink()
        self.rejects(check.evidence, self.root, 'a' * 40, assets, entries)
        stress['leased_evict_count'] = 0
        stress_path.write_text(json.dumps(stress))
        check.evidence(self.root, 'a' * 40, assets, entries)

    def test_feature_disabled_and_loader_abort_smokes_fail(self):
        binary = self.root / 'ck-synapse-worker-cuda'
        with patch.object(smoke.subprocess, 'run') as run:
            run.return_value.returncode = 127
            run.return_value.stdout = ''
            run.return_value.stderr = 'cuda_no_driver'
            self.rejects(smoke.run, binary, '--probe-floor', 2, 'cuda_no_driver')
        with patch.object(smoke, 'check_domain'), patch.object(smoke, 'run', return_value='ck-synapse-worker-cuda features=none manifest_digest=' + 'a' * 64):
            with self.assertRaisesRegex(ValueError, 'worker feature disabled'):
                smoke.main(self.root / 'linux-arm64')

    def test_windows_arm_smoke_requires_definite_refusal_without_cuda(self):
        root = self.root / 'windows-arm64'
        module = 'ck-synapse.exe'
        vulkan = 'ck-synapse-worker-vulkan.exe'
        headline = 'Local AI Engine: models, Neural Engine pause and status\n'
        calls = []
        backend_code = 2
        backend_reason = 'driver_missing'

        def fake_process(argv, **kwargs):
            binary, flag = argv
            self.assertEqual(Path(binary).parent, root)
            command = (Path(binary).name, flag)
            calls.append(command)
            if flag in ('--probe-floor', '--check-backend'):
                self.assertIn('VK_DRIVER_FILES', kwargs['env'])
            code, output = {
                (module, '--ck-domain'): (0, headline),
                (module, '--version'): (0, 'ck-synapse 0.1.0'),
                ('ck-synapse-worker-llama.exe', '--version'): (0, 'ck-synapse-worker-llama 0.1.0'),
                (vulkan, '--version'): (0, 'features=vulkan manifest_digest=' + 'a' * 64),
                (vulkan, '--probe-floor'): (2, 'vulkan_no_device'),
                (module, '--check-backend'): (backend_code, f'backend_unavailable: vulkan: {backend_reason}\n'
                                             'backend_unavailable: cuda: worker_missing\n'),
            }[command]
            return subprocess.CompletedProcess(argv, code, output, '')

        with patch.object(smoke.subprocess, 'run', side_effect=fake_process):
            smoke.main(root)
            self.assertIn((module, '--check-backend'), calls)
            backend_code = 0
            with self.assertRaisesRegex(ValueError, 'expected 2/'):
                smoke.main(root)
            backend_code, backend_reason = 2, 'probe_failed'
            with self.assertRaisesRegex(ValueError, 'expected 2/backend_unavailable: vulkan: driver_missing'):
                smoke.main(root)

    def test_domain_smoke_requires_only_the_headline_on_stdout(self):
        binary = self.root / 'ck-synapse'
        headline = 'Local AI Engine: models, Neural Engine pause and status\n'
        with patch.object(smoke.subprocess, 'run') as run:
            run.return_value = subprocess.CompletedProcess([], 0, headline, '')
            smoke.check_domain(binary)
            run.assert_called_once_with([str(binary), '--ck-domain'], capture_output=True, text=True, timeout=2)
            for code, stdout, stderr in [(2, headline, ''), (0, '', headline),
                                         (0, headline + '\n', ''), (0, headline, 'warning')]:
                with self.subTest(code=code, stdout=stdout, stderr=stderr):
                    run.return_value = subprocess.CompletedProcess([], code, stdout, stderr)
                    self.rejects(smoke.check_domain, binary)

    def test_promote_verifies_bytes_and_prunes_stale_assets(self):
        entries, _, _, download = self.fixture_inventory()
        calls = []
        def gh(*args):
            calls.append(args)
            if args[:3] == ('view', 'v1', '--json'):
                return json.dumps({'assets': [{'name': 'stale.zip'}, {'name': entries[0]['asset']}]})
            return ''
        with patch.object(promote, 'load', return_value={'assets': entries}), patch.object(promote, 'gh', side_effect=gh), patch.object(promote.subprocess, 'run') as run:
            run.return_value.returncode = 1
            promote.main('v1', 'a' * 40, download)
        self.assertIn(('delete-asset', 'v1', 'stale.zip', '--yes'), calls)
        self.assertEqual(calls[-1][:4], ('edit', 'v1', '--draft=false', '--prerelease'))
        upload = next(c for c in calls if c[0] == 'upload')
        self.assertIn(str(download / entries[0]['asset']), upload)
        for name in ('ck-synapse-worker-cuda-linux-arm64.zip', 'ck-synapse-worker-vulkan-windows-arm64.zip'):
            self.assertIn(str(download / name), upload)
            self.assertIn(str(download / (name + '.sha256')), upload)
        (download / entries[0]['asset']).write_bytes(b'corrupt')
        with patch.object(promote, 'load', return_value={'assets': entries}), patch.object(promote, 'gh') as gh_mock:
            self.rejects(promote.main, 'v1', 'a' * 40, download)
            gh_mock.assert_not_called()

    def test_tag_workflow_has_no_build_or_bypass(self):
        workflow = (Path(__file__).resolve().parents[2] / '.github/workflows/release.yml').read_text()
        self.assertNotIn('cargo', workflow)
        self.assertNotIn('install-release-windows-vulkan-sdk.ps1', workflow)
        self.assertIn('fetch-depth: 0', workflow)
        self.assertIn('needs: [validate, smoke]', workflow)
        self.assertIn('candidate-$S', workflow)
        self.assertIn('check.py source', workflow)
        for runner, arch in (('ubuntu-24.04', 'linux-x64'), ('macos-15', 'darwin-arm64'),
                             ('windows-2025', 'windows-x64'), ('ubuntu-24.04-arm', 'linux-arm64'),
                             ('windows-11-arm', 'windows-arm64')):
            self.assertIn(f'- os: {runner}\n            arch: {arch}', workflow)

    def test_linux_ci_runs_release_gate_fixtures(self):
        workflow = (Path(__file__).resolve().parents[2] / '.github/workflows/tests.yml').read_text()
        self.assertIn('unittest discover -s crates/synapse-release-checks', workflow)

    def test_parent_without_candidate_release_fails(self):
        with patch.object(check, 'source', return_value='a' * 40), patch.object(check.subprocess, 'check_output', side_effect=subprocess.CalledProcessError(1, ['gh'])):
            with self.assertRaises(subprocess.CalledProcessError):
                check.candidate_source(self.root)
        with patch.object(check, 'source', return_value='a' * 40), patch.object(check.subprocess, 'check_output', return_value=b'{"isDraft":true}') as gh:
            self.assertEqual(check.candidate_source(self.root), 'a' * 40)
            self.assertIn('candidate-' + 'a' * 40, gh.call_args.args[0])

    def test_release_notes_required(self):
        entries, _, assets, cert, _ = self.evidence_fixture()
        notes = cert / 'RELEASE-NOTES.md'
        notes.write_text('')
        check.evidence(self.root, 'a' * 40, assets, entries)
        notes.unlink()
        with self.assertRaisesRegex(ValueError, 'missing release notes'):
            check.evidence(self.root, 'a' * 40, assets, entries)



if __name__ == '__main__':
    unittest.main()
