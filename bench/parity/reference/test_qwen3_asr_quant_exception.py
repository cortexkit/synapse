"""One focused seal regression, using synthetic public reports and no inference."""

import copy
import contextlib
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import qwen3_asr_quant_exception as tool
import qwen3_asr_quant_gate as gate


class AcceptedException(unittest.TestCase):
    def test_exact_exception_seals_but_extra_unused_or_private_failure_refuses(self):
        greek = {"gate": "wer-delta", "split": "fleurs-el-test", "arm": "none", "tier": None,
                 "words": 2386, "fp32_edits": 637, "q8_edits": 651}
        exception = {key: greek[key] for key in tool.SELECTOR}
        exception["ruling"] = "ask_dc0306d6cbb889b7"
        case = {"id": "case", "split": "fleurs-el-test"}
        calibration = {"accepted": True, "failures": [], "tau": .1, "fixtures": {"case": {"graded": 9, "exempt": 1}}}
        provenance = {"source_commit": "a" * 40, "file_sha256": "b" * 64}
        scenarios = (
            ("accepted", [greek], [exception], {"correct": 9, "total": 10}, True),
            ("extra-failure", [greek, {**greek, "split": "another-split"}], [exception], {"correct": 9, "total": 10}, False),
            ("unused-exception", [], [exception], {"correct": 9, "total": 10}, False),
            ("private-below-threshold", [greek], [exception], {"correct": 8, "total": 10}, False),
        )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            here = root / "reference"
            here.mkdir()
            baseline_path = root / "fixtures/qwen3-asr-1.7b/traces"
            baseline_path.mkdir(parents=True)
            baseline = {"prompt_ids": [1], "span": {"start": 0, "len": 1}, "model_input_audio_sha256": "audio"}
            (baseline_path / "case.json").write_text(json.dumps(baseline))
            (here / "qwen3-asr-corpus.json").write_text("{}")
            (here / "qwen3-asr-quant-profile.json").write_text('{"status":"uncalibrated"}')
            generated = root / "generated"
            (generated / "teacher").mkdir(parents=True)
            (generated / "forced-profile").mkdir()
            (generated / "teacher/case.json").write_text(json.dumps({**baseline, "audio_sha256": "audio"}))
            (generated / "forced-profile/case.json").write_text("{}")
            def publish(path, value, **_kw):
                Path(path).write_text(json.dumps(value))
                return True
            runner = types.SimpleNamespace(corpus_cases=lambda: [case], expand=lambda _v: {"cases": [case]},
                CORPUS=here / "qwen3-asr-corpus.json", FP32=baseline_path,
                atomic_json=publish)
            for name, failures, named, private, passes in scenarios:
                with self.subTest(name=name):
                    quality = {"accepted": not failures, "failures": copy.deepcopy(failures),
                               "provisional_bias_limit": 512, "measurements": {"words": 2386}}
                    original_quality = copy.deepcopy(quality)
                    exception_path, private_path, output = root / "exception.json", root / "private.json", root / (name + ".json")
                    exception_path.write_text(json.dumps(named[0]))
                    private_path.write_text(json.dumps(private))
                    with patch.object(tool, "load_frozen", return_value=(runner, gate)), \
                            patch.object(tool, "tool_provenance", return_value=provenance), \
                            patch.object(tool, "verify_bundle", return_value={}), \
                            patch.object(gate, "HERE", here), \
                            patch("qwen3_asr_corpus.expand", return_value={"cases": [case]}), \
                            patch.object(gate, "wer_counts", return_value={}), \
                            patch.object(gate, "calibration", side_effect=lambda *_a: copy.deepcopy(calibration)) as cal, \
                            patch.object(gate, "quality", side_effect=lambda *_a: copy.deepcopy(quality)) as qual:
                        argv = ["--frozen-kit", str(root), "--accept-exception", str(exception_path), "seal",
                                "--generated", str(generated), "--private-aggregate", str(private_path),
                                "--wer-binary", "unused", "--output", str(output)]
                        with contextlib.redirect_stdout(io.StringIO()):
                            if passes:
                                self.assertEqual(tool.main(argv), 0)
                            else:
                                with self.assertRaises(ValueError):
                                    tool.main(argv)
                        self.assertIs(gate.calibration, cal)
                        self.assertIs(gate.quality, qual)
                    self.assertEqual(quality, original_quality)
                    self.assertEqual(output.exists(), passes)
                    if passes:
                        result = json.loads(output.read_text())
                        self.assertEqual(result["status"], "sealed")
                        self.assertTrue(result["engine_slices_allowed"])
                        self.assertEqual(result["quality"], original_quality)
                        self.assertEqual(result["calibration"], calibration)
                        self.assertEqual(result["accepted_exceptions"], [{**greek, "ruling": exception["ruling"]}])
                        self.assertEqual(result["frozen_kit_identity"], tool.FROZEN_IDENTITY)
                        self.assertEqual(result["exception_tool"], provenance)


if __name__ == "__main__":
    unittest.main()
