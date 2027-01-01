import copy
import json
import os
import re
from pathlib import Path
from typing import Any
import subprocess
import tempfile
import unittest
import warnings
import zipfile
from unittest.mock import patch
import check
import smoke
import promote


MODELS = ('gte-modernbert-base', 'gte-reranker-modernbert-base',
          'qwen3-embedding-0.6b', 'qwen3-reranker-0.6b')
ROWS = tuple(check.ROW_BACKENDS)
REPO = Path(__file__).resolve().parents[2]
RELEASE = 'c' * 40


class ReleaseChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.catalog = {'models': [
            {'id': model, 'backends': [{'backend': backend, 'fingerprint': 'pin'} for backend in backends]}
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

    def cuda_records(self) -> list[dict[str, Any]]:
        return [dict(row_id=row, model=model, machine={'driver_api': 13000}, fingerprint='pin')
                for row, model in self.cells() if row.startswith('cuda-')]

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

    def test_a_processor_lane_requires_no_hardware_record(self):
        self.catalog['models'].append({'id': 'search', 'task': 'embed', 'backends': [
            {'backend': 'cpu'},
        ]})
        self.write_catalog()
        self.assertNotIn('search', {model for _, model in self.cells()})
        self.assertNotIn('search', {model for _, model in check.benchmark_cells(self.root)})

    def test_transcribe_cells_are_certified_but_not_competitor_benchmarked(self):
        self.catalog['models'].append({'id': 'speech', 'task': 'transcribe',
                                       'backends': [{'backend': backend} for backend in ('metal', 'ane', 'cuda', 'vulkan')]})
        self.write_catalog()
        speech = {(row, 'speech') for row in ROWS}
        self.assertEqual(set(self.cells()) - set(check.benchmark_cells(self.root)), speech)
        self.assertTrue(speech <= set(self.cells()))

    def test_page_reader_needs_neither_hardware_records_nor_speed_comparisons(self):
        hardware_cells = self.cells()
        benchmark_cells = check.benchmark_cells(self.root)
        self.catalog['models'].append({'id': 'page-reader', 'task': 'read_page', 'backends': [
            {'backend': 'metal'}, {'backend': 'vulkan'},
        ]})
        self.write_catalog()
        self.assertEqual(self.cells(), hardware_cells)
        self.assertEqual(check.benchmark_cells(self.root), benchmark_cells)

    def test_only_qwen_asr_backends_with_outdated_pins_or_profile_need_fresh_results(self):
        rows = {'metal': 'metal-m5', 'cuda': 'cuda-linux-nvidia', 'vulkan': 'vulkan-linux-amd'}
        self.catalog['models'].append({'id': check.QWEN_ASR, 'task': 'transcribe', 'backends': [
            {'backend': backend, 'fingerprint': f'{backend}-current', 'asr': {'revision': f'{backend}-v2'}}
            for backend in rows]})
        self.write_catalog()
        evidence = self.root / 'docs/evidence/certification'
        profile = self.root / check.QWEN_ASR_PROFILE
        profile.parent.mkdir(parents=True, exist_ok=True)
        profile.write_bytes(b'{}')
        for backend, row in rows.items():
            path = evidence / RELEASE / row / f'{check.QWEN_ASR}.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({'model': check.QWEN_ASR, 'row_id': row,
                                        'fingerprint': f'{backend}-current',
                                        'quant_profile_sha256': check.digest(b'{}'),
                                        'engine_revision': f'{backend}-v2' if backend == 'metal' else 'old'}))
        with self.assertRaisesRegex(ValueError, r'current Qwen3-ASR certification: cuda \(cuda-v2\), vulkan \(vulkan-v2\)$'):
            check.qwen_asr_boundaries(self.root, evidence)
        for backend in ('cuda', 'vulkan'):
            path = evidence / RELEASE / rows[backend] / f'{check.QWEN_ASR}.json'
            record = check.load(path)
            record['engine_revision'] = f'{backend}-v2'
            path.write_text(json.dumps(record))
        check.qwen_asr_boundaries(self.root, evidence)
        profile.write_bytes(b'{"bias_limit": 100}')
        with self.assertRaisesRegex(ValueError, r'cuda \(cuda-v2\), metal \(metal-v2\), vulkan \(vulkan-v2\)$'):
            check.qwen_asr_boundaries(self.root, evidence)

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

    def test_removing_cuda_removes_its_profiles_and_boundary(self):
        self.evidence_fixture()
        manifest_path = self.root / 'bench/parity/models.json'
        manifest = check.load(manifest_path)
        del manifest['profiles'][MODELS[0] + '.owned-cuda']
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'missing CUDA profiles'):
            check.evidence(self.root, RELEASE)
        self.catalog['models'][0]['backends'] = [lane for lane in self.catalog['models'][0]['backends']
                                                 if lane['backend'] != 'cuda']
        self.write_catalog()
        check.cuda_driver_boundary(self.root, self.cuda_records())
        for model in self.catalog['models']:
            model['backends'] = [lane for lane in model['backends'] if lane['backend'] != 'cuda']
        self.write_catalog()
        manifest_path.write_text('{"profiles": {}}')
        self.assertIsNone(check.cuda_driver_floor(self.root, self.cells()))
        check.cuda_driver_boundary(self.root, [])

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

    def test_a_version_needs_no_benchmark_report_but_a_bad_one_is_refused(self):
        _, report_dir = self.evidence_fixture()
        report = report_dir / 'report.json'
        report.write_text(json.dumps({'cells': []}))
        self.rejects(check.evidence, self.root, RELEASE)
        report.unlink()
        check.evidence(self.root, RELEASE)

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
        self.assertEqual(self.git('rev-parse', 'HEAD'), s)
        self.assertEqual(self.git('status', '--porcelain'), '')
        for entry in index.values():
            self.assertEqual(check.digest((checkout / 'bench/parity' / entry['path']).read_bytes()), entry['sha256'])
        with self.assertRaisesRegex(ValueError, 'checkout must be the repository root'):
            check.source(checkout)

    def test_source_is_the_last_commit_that_changes_more_than_evidence(self):
        s = self.source_fixture()
        self.assertEqual(check.source(self.root), s)
        for name in ('docs/evidence/certification/record.json', f'docs/evidence/benchmark/{s}/report.json'):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text('{}')
            self.commit(name)
            self.assertEqual(check.source(self.root), s)
        # With any other change, the tagged commit needs packages of its own.
        for name in ('docs/evidence.md', 'code.rs'):
            (self.root / name).write_text('{}')
            (self.root / 'docs/evidence/more.json').write_text(name)
            self.commit(name)
            with self.subTest(name=name):
                self.assertEqual(check.source(self.root), self.git('rev-parse', 'HEAD'))

    def fixture_inventory(self):
        entries = check.load(REPO / 'bench/parity/release-assets.json')['assets']
        download = self.root / 'download'
        assets = self.root / 'assets'
        download.mkdir()
        for e in entries:
            p = download / e['asset']
            if p.suffix == '.zip':
                with zipfile.ZipFile(p, 'w') as z:
                    data = e['binary'].encode()
                    if check.is_macos_engine(e['os_arch'], e['binary']):
                        program = zipfile.ZipInfo(check.MACOS_ENGINE_BINARY)
                        program.external_attr = 0o100755 << 16
                        z.writestr(program, data)
                        z.writestr(f'{check.MACOS_ENGINE_APP}/Contents/Info.plist', b'<plist/>')
                        z.writestr(check.MACOS_ENGINE_NOTICES, f'Notices for {e["binary"]}')
                    else:
                        z.writestr(e['binary'], data)
                        z.writestr(check.NOTICES, f'Notices for {e["binary"]}')
                    if e.get('runtime_files_from'):
                        runtime = 'runtime.dll' if e['os_arch'].startswith('windows-') else 'libruntime.so.13'
                        z.writestr(runtime, b'runtime')
                        z.writestr('manifest.json', json.dumps({'worker_sha256': check.digest(data), 'runtime_files': [{'file': runtime, 'sha256': check.digest(b'runtime')}]}))
                        z.writestr('licenses/x-cuda_cudart/LICENSE', b'runtime terms')
            elif p.name == check.CAUSES:
                p.write_bytes((REPO / 'crates/synapse-module/causes.json').read_bytes())
            else:
                p.write_text('{}')
            (download / (p.name + '.sha256')).write_text(check.digest(p.read_bytes()) + '  ' + p.name + '\n')
        check.extract(download, assets, entries)
        return entries, assets, download

    def test_inventory_passes(self):
        entries, assets, _ = self.fixture_inventory()
        check.inventory(entries, assets)
        cuda = assets / 'windows-x64'
        self.assertEqual((cuda / 'licenses/x-cuda_cudart/LICENSE').read_bytes(), b'runtime terms')
        self.assertTrue((cuda / 'manifest.json').is_file())
        self.assertFalse((cuda / check.NOTICES).exists())

    def test_candidate_causes_require_the_engine_list_bytes(self):
        entries, _, download = self.fixture_inventory()
        check.require_causes(REPO, download)
        asset = download / check.CAUSES
        asset.unlink()
        with self.assertRaisesRegex(ValueError, 'candidate inventory differs'):
            check.extract(download, self.root / 'missing', entries)
        asset.write_bytes(b'{}\n')
        (download / (check.CAUSES + '.sha256')).write_text(
            check.digest(asset.read_bytes()) + '  ' + check.CAUSES + '\n')
        with self.assertRaisesRegex(ValueError, 'candidate causes differ'):
            check.require_causes(REPO, download)

    def test_macos_engine_app_extracts_with_executable_program_and_relative_link(self):
        _, assets, _ = self.fixture_inventory()
        platform_dir = assets / 'darwin-arm64'
        program = platform_dir / check.MACOS_ENGINE_BINARY
        self.assertTrue(program.is_file())
        self.assertFalse(program.is_symlink())
        self.assertEqual(os.stat(program).st_mode & 0o111, 0o111, 'app program must be executable')

        link = platform_dir / 'ck-synapse'
        self.assertTrue(link.is_symlink(), 'ck-synapse beside the helpers must be a symlink')
        target = os.readlink(link)
        self.assertFalse(Path(target).is_absolute(), 'link must be relative')
        self.assertEqual(target, f'{check.MACOS_ENGINE_APP}/Contents/MacOS/ck-synapse')
        self.assertEqual(link.read_bytes(), b'ck-synapse')
        self.assertEqual((platform_dir / target).resolve(), program.resolve())
        self.assertEqual((platform_dir / 'ck-synapse-worker-ane-direct').read_bytes(),
                         b'ck-synapse-worker-ane-direct')
        self.assertEqual((platform_dir / 'ck-synapse-worker-llama').read_bytes(),
                         b'ck-synapse-worker-llama')
        self.assertFalse((platform_dir / check.NOTICES).exists())
        self.assertTrue(program.resolve().is_relative_to(platform_dir.resolve()))

        # smoke.py starts the link and the workers beside it without darwin-specific paths.
        calls = []
        headline = 'Local AI Engine: models, Neural Engine pause and status\n'

        def fake_process(argv, **kwargs):
            self.assertEqual(Path(argv[0]).parent, platform_dir)
            name = Path(argv[0]).name
            calls.append((name, tuple(argv[1:])))
            key = (name, tuple(argv[1:]))
            answers = {
                ('ck-synapse', ('--ck-domain',)): (0, headline),
                ('ck-synapse', ('certify', 'source')): (0, RELEASE + '\n'),
                ('ck-synapse', ('--version',)): (0, 'ck-synapse 0.1.0-alpha.12\n'),
                ('ck-synapse-worker-llama', ('--version',)): (0, 'ck-synapse-worker-llama 0.1.0-alpha.12\n'),
                ('ck-synapse-worker-ane-direct', ('--version',)): (0, 'ck-synapse-worker-ane-direct 0.1.0-alpha.12\n'),
            }
            self.assertIn(key, answers)
            code, output = answers[key]
            return subprocess.CompletedProcess(argv, code, output, '')

        with patch.object(smoke.subprocess, 'run', side_effect=fake_process):
            smoke.main(platform_dir, RELEASE)
        self.assertIn(('ck-synapse', ('certify', 'source')), calls)

    def test_macos_engine_extract_refuses_a_bare_program_and_unsafe_app_zips(self):
        name = 'ck-synapse-darwin-arm64.zip'
        entries = [{'asset': name, 'binary': 'ck-synapse', 'os_arch': 'darwin-arm64'}]
        downloads = self.root / 'mac-downloads'
        downloads.mkdir()
        zip_path = downloads / name

        def write_zip(members, extra_attrs=None):
            with warnings.catch_warnings(), zipfile.ZipFile(zip_path, 'w') as archive:
                warnings.simplefilter('ignore', UserWarning)
                for member, data in members:
                    if extra_attrs and member in extra_attrs:
                        info = zipfile.ZipInfo(member)
                        info.external_attr = extra_attrs[member]
                        archive.writestr(info, data)
                    else:
                        archive.writestr(member, data)
            (downloads / (name + '.sha256')).write_text(
                check.digest(zip_path.read_bytes()) + '  ' + name + '\n')

        app_program = (check.MACOS_ENGINE_BINARY, b'macos engine')
        app_notices = (check.MACOS_ENGINE_NOTICES, b'App notices')
        cases = {
            # The pre-app Mac package: bare program and notices at the root.
            'bare_program': [('ck-synapse', b'macos engine'), (check.NOTICES, b'Notices')],
            'bare_program_beside_app': [app_program, app_notices, ('ck-synapse', b'bare')],
            'root_notices_beside_app': [app_program, app_notices, (check.NOTICES, b'Notices')],
            'missing_app_program': [app_notices],
            'missing_app_notices': [app_program],
            'empty_app_notices': [app_program, (check.MACOS_ENGINE_NOTICES, b'')],
            'parent_escape': [app_program, app_notices,
                              (f'{check.MACOS_ENGINE_APP}/Contents/../../escape', b'bad')],
            'absolute_member': [app_program, app_notices, ('/tmp/evil', b'bad')],
            'duplicate_program': [app_program, app_notices, app_program],
        }
        for label, members in cases.items():
            with self.subTest(case=label):
                write_zip(members)
                out = self.root / f'out-{label}'
                with self.assertRaises(ValueError):
                    check.extract(downloads, out, entries)
                platform_out = out / 'darwin-arm64'
                self.assertFalse((platform_out / 'ck-synapse').is_symlink())

        link_info = {check.MACOS_ENGINE_BINARY: 0o120777 << 16}
        write_zip([app_program, app_notices], extra_attrs=link_info)
        with self.assertRaises(ValueError):
            check.extract(downloads, self.root / 'out-symlink-program', entries)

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

    def test_arm_assets_require_bytes_and_sidecars(self):
        entries, _, download = self.fixture_inventory()
        name = 'ck-synapse-worker-vulkan-windows-arm64.zip'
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

    def test_undeclared_or_absent_asset_and_sidecar(self):
        entries, _, download = self.fixture_inventory()
        retired = download / 'ck-synapse-worker-decode-darwin-arm64.zip'
        retired.write_bytes(b'undeclared worker')
        self.rejects(check.extract, download, self.root / 'out', entries)
        retired.unlink()
        first = download / entries[0]['asset']
        first.unlink()
        self.rejects(check.extract, download, self.root / 'out', entries)

    def test_inventory_has_no_separate_cli_asset(self):
        entries, _, _ = self.fixture_inventory()
        for entry in entries:
            self.assertNotEqual(entry.get('binary', '').removesuffix('.exe'), 'ck-synapse-opctl')

    def test_worker_manifest_must_match_the_worker_and_every_library(self):
        entries, assets, _ = self.fixture_inventory()
        for system, extra in (('windows-x64', 'extra.dll'), ('linux-x64', 'libextra.so.13')):
            with self.subTest(system=system):
                path = assets / system / 'manifest.json'
                original = check.load(path)
                for change in ({'runtime_files': []}, {'worker_sha256': '0' * 64}):
                    path.write_text(json.dumps(original | change))
                    self.rejects(check.inventory, entries, assets)
                path.write_text(json.dumps(original))
                check.inventory(entries, assets)
                (assets / system / extra).write_bytes(b'not listed')
                self.rejects(check.inventory, entries, assets)
                (assets / system / extra).unlink()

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
        cert, _ = self.evidence_fixture()
        stress = self.stress_fixture()
        stress.update(completed_count=4, request_errors=['no ANE resources'] * 33,
                      no_ane_resources={'count': 33})
        (cert / 'ane-direct-stress.json').write_text(json.dumps(stress))
        self.rejects(check.evidence, self.root, RELEASE)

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
        profiles = {m + '.owned-cuda': {'lane': 'owned-cuda', 'model': m, 'cuda_min_driver_api': 13000} for m in MODELS}
        (self.root / 'bench/parity').mkdir(parents=True)
        manifest = self.root / 'bench/parity/models.json'
        manifest.write_text(json.dumps({'profiles': profiles}))
        self.assertEqual(check.cuda_driver_floor(self.root, self.cells()), 13000)
        for p in profiles.values():
            p['cuda_min_driver_api'] = 13040
        manifest.write_text(json.dumps({'profiles': profiles}))
        self.assertEqual(check.cuda_driver_floor(self.root, self.cells()), 13040)
        profiles[MODELS[-1] + '.owned-cuda']['cuda_min_driver_api'] = 13080
        manifest.write_text(json.dumps({'profiles': profiles}))
        self.rejects(check.cuda_driver_floor, self.root, self.cells())

    def evidence_fixture(self):
        # Results from an earlier commit than the one being released.
        cert = self.root / 'docs/evidence/certification' / ('a' * 40)
        for r in self.cuda_records():
            path = cert / r['row_id'] / (r['model'] + '.json')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(r))
        (cert / 'ane-direct-stress.json').write_text(json.dumps(self.stress_fixture()))
        manifest = self.root / 'bench/parity/models.json'
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({'profiles': {m + '.owned-cuda': {'lane': 'owned-cuda', 'model': m, 'cuda_min_driver_api': 13000} for m in MODELS}}))
        report_dir = self.root / 'docs/evidence/benchmark' / RELEASE
        report_dir.mkdir(parents=True)
        (report_dir / 'report.json').write_text(json.dumps(self.report()))
        return cert, report_dir

    def test_raw_hardware_uuid_refused(self):
        stress = self.stress_fixture()
        check.stress_evidence(stress)
        stress['machine']['platform_uuid'] = '4F3A2B1C-0D9E-4A7B-8C6D-5E4F3A2B1C0D'
        self.rejects(check.stress_evidence, stress)

    def test_driver_boundary_needs_a_result_of_todays_engine_on_the_oldest_driver(self):
        self.evidence_fixture()
        check.evidence(self.root, RELEASE)
        records = self.cuda_records()
        for r in records:
            if r['model'] == MODELS[0] and r['row_id'] == 'cuda-linux-nvidia':
                r['machine']['driver_api'] = 13040
        check.cuda_driver_boundary(self.root, records)
        for r in records:
            if r['model'] == MODELS[0] and r['row_id'] == 'cuda-windows-nvidia':
                r['fingerprint'] = 'earlier engine'
        with self.assertRaisesRegex(ValueError, 'missing CUDA 13000 boundary: ' + MODELS[0]):
            check.cuda_driver_boundary(self.root, records)

    def test_every_stress_report_must_pass_and_one_is_required(self):
        cert, _ = self.evidence_fixture()
        path = cert / 'ane-direct-stress.json'
        stress = check.load(path)
        path.write_text(json.dumps(stress | {'leased_evict_count': 1}))
        self.rejects(check.evidence, self.root, RELEASE)
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'missing ANE stress evidence'):
            check.evidence(self.root, RELEASE)

    def test_feature_disabled_and_loader_abort_smokes_fail(self):
        binary = self.root / 'ck-synapse-worker-cuda'
        with patch.object(smoke.subprocess, 'run') as run:
            run.return_value.returncode = 127
            run.return_value.stdout = ''
            run.return_value.stderr = 'cuda_no_driver'
            self.rejects(smoke.run, binary, '--probe-floor', 2, 'cuda_no_driver')
        with patch.object(smoke, 'check_domain'), patch.object(smoke, 'check_source'), patch.object(smoke, 'run', return_value='ck-synapse-worker-cuda features=none manifest_digest=' + 'a' * 64):
            with self.assertRaisesRegex(ValueError, 'worker feature disabled'):
                smoke.main(self.root / 'linux-arm64', RELEASE)

    def test_windows_arm_smoke_requires_processor_support_and_definite_card_refusals(self):
        root = self.root / 'windows-arm64'
        module = 'ck-synapse.exe'
        vulkan = 'ck-synapse-worker-vulkan.exe'
        headline = 'Local AI Engine: models, Neural Engine pause and status\n'
        calls = []
        backend_code = 0
        backend_reason = 'driver_missing'
        cpu_runnable = True

        def fake_process(argv, **kwargs):
            binary, flag, *options = argv
            self.assertEqual(Path(binary).parent, root)
            command = (Path(binary).name, flag)
            calls.append(command)
            if flag in ('--probe-floor', '--check-backend'):
                self.assertIn('VK_DRIVER_FILES', kwargs['env'])
            if flag == '--check-backend':
                self.assertEqual(options, ['--json'])
            report = json.dumps({'usable': cpu_runnable, 'backends': [
                {'backend': 'vulkan', 'runnable': False, 'reason': backend_reason},
                {'backend': 'cuda', 'runnable': False, 'reason': 'driver_missing'},
                {'backend': 'cpu', 'runnable': cpu_runnable, 'reason': None},
            ]})
            code, output = {
                (module, '--ck-domain'): (0, headline),
                (module, '--version'): (0, 'ck-synapse 0.1.0'),
                ('ck-synapse-worker-llama.exe', '--version'): (0, 'ck-synapse-worker-llama 0.1.0'),
                (vulkan, '--version'): (0, 'features=vulkan manifest_digest=' + 'a' * 64),
                (vulkan, '--probe-floor'): (2, 'vulkan_no_device'),
                (module, '--check-backend'): (backend_code, report),
            }[command]
            return subprocess.CompletedProcess(argv, code, output, '')

        with patch.object(smoke, 'check_source'), patch.object(smoke.subprocess, 'run', side_effect=fake_process):
            smoke.main(root, RELEASE)
            self.assertIn((module, '--check-backend'), calls)
            backend_code = 2
            with self.assertRaisesRegex(ValueError, 'expected 0/'):
                smoke.main(root, RELEASE)
            backend_code, cpu_runnable = 0, False
            with self.assertRaisesRegex(ValueError, 'only the processor'):
                smoke.main(root, RELEASE)
            cpu_runnable, backend_reason = True, 'probe_failed'
            with self.assertRaisesRegex(ValueError, 'expected vulkan refusal: driver_missing'):
                smoke.main(root, RELEASE)

    def test_smoke_refuses_a_program_from_another_commit(self):
        binary = self.root / 'ck-synapse'
        with patch.object(smoke.subprocess, 'run') as run:
            run.return_value = subprocess.CompletedProcess([], 0, RELEASE + '\n', '')
            smoke.check_source(binary, RELEASE)
            for code, stdout in [(0, 'd' * 40 + '\n'), (1, RELEASE), (1, '')]:
                with self.subTest(code=code, stdout=stdout):
                    run.return_value = subprocess.CompletedProcess([], code, stdout, 'refused')
                    self.rejects(smoke.check_source, binary, RELEASE)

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
        entries, _, download = self.fixture_inventory()
        text = self.root / 'release-text'
        text.mkdir()
        (text / 'title.txt').write_text('Local AI Engine (Synapse) 1\n')
        (text / 'text.md').write_text('Text')
        calls = []
        def gh(*args):
            calls.append(args)
            if args[:3] == ('view', 'v1', '--json'):
                return json.dumps({'assets': [{'name': 'stale.zip'}, {'name': entries[0]['asset']}]})
            return ''
        with patch.object(promote, 'load', return_value={'assets': entries}), patch.object(promote, 'gh', side_effect=gh), patch.object(promote.subprocess, 'run') as run:
            run.return_value.returncode = 1
            promote.main('v1', download, text)
        self.assertIn(('delete-asset', 'v1', 'stale.zip', '--yes'), calls)
        self.assertEqual(calls[-1], ('edit', 'v1', '--draft=false', '--prerelease', '--title',
                                     'Local AI Engine (Synapse) 1', '--notes-file', str(text / 'text.md')))
        upload = next(c for c in calls if c[0] == 'upload')
        self.assertIn(str(download / entries[0]['asset']), upload)
        for name in ('ck-synapse-worker-cuda-linux-arm64.zip', 'ck-synapse-worker-vulkan-windows-arm64.zip'):
            self.assertIn(str(download / name), upload)
            self.assertIn(str(download / (name + '.sha256')), upload)
        (download / entries[0]['asset']).write_bytes(b'corrupt')
        with patch.object(promote, 'load', return_value={'assets': entries}), patch.object(promote, 'gh') as gh_mock:
            self.rejects(promote.main, 'v1', download, text)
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

    def test_a_tag_needs_its_version_and_a_draft_candidate(self):
        source = patch.object(check, 'source', return_value='a' * 40)
        version = patch.object(check, 'release_version', return_value='1')
        with source, version, patch.object(check.subprocess, 'check_output') as gh:
            gh.return_value = b'{"isDraft":true}'
            self.assertEqual(check.candidate_source(self.root, 'v1'), 'a' * 40)
            self.assertIn('candidate-' + 'a' * 40, gh.call_args.args[0])
            self.rejects(check.candidate_source, self.root, 'v2')
            gh.return_value = b'{"isDraft":false}'
            self.rejects(check.candidate_source, self.root, 'v1')
            gh.side_effect = subprocess.CalledProcessError(1, ['gh'])
            with self.assertRaises(subprocess.CalledProcessError):
                check.candidate_source(self.root, 'v1')


if __name__ == '__main__':
    unittest.main()
