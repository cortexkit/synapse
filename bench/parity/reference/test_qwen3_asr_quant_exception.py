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
    def test_exact_private_acceptance_requires_sole_refusal_and_rejects_changed_counts_or_false_names(self):
        aggregate = {"correct": 30, "total": 34, "clips": 20, "false_occurrences": 0,
                     "names_right_percent": 100 * 30 / 34, "passed": False}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / "private_fp32_control.py"
            script.write_text("# synthetic operator FP32 control\n")
            exception = {"gate": tool.PRIVATE_GATE, "split": "private", "arm": None, "tier": None,
                         "classification": "known_model_limit", "ruling": "ask_177a9793c64b88f9",
                         "expected_counts": {key: aggregate[key] for key in tool.PRIVATE_COUNTS},
                         "fp32_control": {"script_sha256": tool.sha256(script), "aggregate": aggregate}}
            path = root / "exception.json"
            path.write_text(json.dumps(exception))
            named = tool.load_exceptions([path])
            accepted = tool.private_acceptance_record(named, aggregate, script)
            self.assertIsNotNone(accepted)
            for change in ({"correct": 29, "names_right_percent": 100 * 29 / 34},
                           {"false_occurrences": 1}, {"clips": 21}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    tool.private_acceptance_record(named, {**aggregate, **change}, script)
            self.assertIsNone(tool.private_acceptance_record([], aggregate, None))

            here = root / "reference"
            here.mkdir()
            baseline_path = root / "fixtures/qwen3-asr-1.7b/traces"
            baseline_path.mkdir(parents=True)
            baseline = {"prompt_ids": [1], "span": {"start": 0, "len": 1}, "model_input_audio_sha256": "audio"}
            (baseline_path / "case.json").write_text(json.dumps(baseline))
            (here / "qwen3-asr-corpus.json").write_text("{}")
            (here / "qwen3-asr-quant-profile.json").write_text("{}")
            case = {"id": "case", "split": "speech"}
            calibration = {"accepted": True, "failures": [], "tau": .1, "fixtures": {}}
            for budget, seals in ((64, True), (None, False)):
                with self.subTest(budget=budget), patch.object(gate, "HERE", here), \
                        patch("qwen3_asr_corpus.expand", return_value={"cases": [case]}), \
                        patch.object(gate, "wer_counts", return_value={}), \
                        patch.object(gate, "calibration", side_effect=lambda *_: copy.deepcopy(calibration)) as cal, \
                        patch.object(gate, "quality", side_effect=lambda *_: {"accepted": True, "failures": [],
                                                                           "provisional_bias_limit": budget}) as qual:
                    calls = []
                    def invoke(private):
                        calls.append(copy.deepcopy(private))
                        return gate.seal_profile([case], {"case": {**baseline, "audio_sha256": "audio"}},
                            {"case": {}}, {"case": baseline}, Path("unused"), private)
                    actual = lambda: invoke(aggregate)
                    proof = lambda: invoke({**aggregate, "correct": 34, "names_right_percent": 100., "passed": True})
                    if seals:
                        result = tool.adapted_seal(gate, actual, [], {}, private_acceptance=accepted,
                                                   prove_private_only=proof)
                        self.assertTrue(result["engine_slices_allowed"])
                        self.assertEqual(result["private_aggregate"], aggregate)
                        self.assertFalse(result["private_aggregate"]["passed"])
                        self.assertFalse(result["private_check"]["passed"])
                        self.assertEqual(result["accepted_exceptions"], [accepted])
                        self.assertEqual(result["known_model_limits"], [accepted])
                        self.assertEqual(result["private_check"]["frozen_status"], "gate-failed")
                        json.dumps(result, allow_nan=False)
                    else:
                        with self.assertRaisesRegex(ValueError, "other than the private predicate"):
                            tool.adapted_seal(gate, actual, [], {}, private_acceptance=accepted,
                                              prove_private_only=proof)
                    self.assertEqual(len(calls), 2)
                    self.assertEqual(calls[0], aggregate)
                    self.assertEqual(calls[1]["correct"], 34)
                    self.assertIs(gate.calibration, cal)
                    self.assertIs(gate.quality, qual)

    def test_known_model_limits_preserve_failures_and_names_units_without_waiving_private(self):
        policy = json.loads((tool.HERE / "qwen3-asr-accepted-name-policy.json").read_text())
        name_q8 = {"gate": "tier-vs-global", "tier": 30, "global_false": 48, "tier_false": 74,
                   "global": {"hits": 260, "occurrences": 316}, "tier_names": {"hits": 256, "occurrences": 316}}
        name_fp32 = {**name_q8, "global_false": 49, "tier_false": 76,
                     "global": {"hits": 261, "occurrences": 316}, "tier_names": {"hits": 254, "occurrences": 316}}
        unrelated = {"gate": "unrelated-list-wer", "tier": 30, "list": "control-30-2",
                     "split": "librispeech-test-other", "words": 3002, "listed": 161, "unlisted": 145}
        greek = {"gate": "wer-delta", "split": "fleurs-el-test", "arm": "none", "tier": None,
                 "words": 2386, "fp32_edits": 637, "q8_edits": 651}
        q8_failures, fp32_failures = [greek, name_q8, unrelated], [name_fp32, {**unrelated, "listed": 162}]
        exceptions = [{**{key: greek[key] for key in tool.SELECTOR}, "ruling": "ask_dc0306d6cbb889b7"}]
        exceptions += [{**limit, "ruling": policy["ruling"]} for limit in policy["known_model_limits"]]
        fp32_report = {"accepted": False, "failures": fp32_failures, "provisional_bias_limit": None}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            policy_path = root / "policy.json"
            policy_path.write_text(json.dumps(policy))
            self.assertEqual(tool.load_model_policy(policy_path), policy)
            for change in ({"bias_limit_unit": "tokens"}, {"report_dropped_terms": False}):
                policy_path.write_text(json.dumps({**policy, **change}))
                with self.assertRaisesRegex(ValueError, "bound names"):
                    tool.load_model_policy(policy_path)
            policy_path.write_text(json.dumps(policy))
            evidence_path = root / "fp32-vs-q8-tier.json"
            evidence_path.write_text(json.dumps({"q8": {"failures": q8_failures}, "fp32": {"failures": fp32_failures}}))
            (root / "fp32_tier_check.py").write_text("# synthetic evidence producer\n")
            with patch.object(gate, "wer_counts", return_value={}) as wer, \
                    patch.object(gate, "quality", return_value=fp32_report):
                limits = tool.model_limit_record(policy, evidence_path, gate, [], {}, Path("unused"), q8_failures, exceptions)
                self.assertEqual(wer.call_count, 1)
                self.assertIsNotNone(limits)
                assert limits is not None
                self.assertEqual(limits["known_model_limits"][0]["q8"]["tier_false"], 74)
                self.assertEqual(limits["known_model_limits"][0]["fp32"]["tier_false"], 76)
                self.assertEqual(limits["known_model_limits"][1]["fp32"]["listed"], 162)
                self.assertEqual(limits["known_model_limits"][0]["status"], "accepted")
                changed = json.loads(evidence_path.read_text())
                changed["fp32"]["failures"][0]["tier_false"] = 75
                evidence_path.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, "differ from recomputed"):
                    tool.model_limit_record(policy, evidence_path, gate, [], {}, Path("unused"), q8_failures, exceptions)

            case = {"id": "case", "split": "speech"}
            here = root / "reference"
            here.mkdir()
            baseline_path = root / "fixtures/qwen3-asr-1.7b/traces"
            baseline_path.mkdir(parents=True)
            baseline = {"prompt_ids": [1], "span": {"start": 0, "len": 1}, "model_input_audio_sha256": "audio"}
            (baseline_path / "case.json").write_text(json.dumps(baseline))
            (here / "qwen3-asr-corpus.json").write_text("{}")
            (here / "qwen3-asr-quant-profile.json").write_text("{}")
            calibration = {"accepted": True, "failures": [], "tau": .1, "fixtures": {}}
            quality = {"accepted": False, "failures": q8_failures, "provisional_bias_limit": None,
                       "tiers": {"30": {"passed": False}}}
            for correct, passes in ((9, True), (8, False)):
                with self.subTest(correct=correct), patch.object(gate, "HERE", here), \
                        patch("qwen3_asr_corpus.expand", return_value={"cases": [case]}), \
                        patch.object(gate, "wer_counts", return_value={}), \
                        patch.object(gate, "calibration", side_effect=lambda *_: copy.deepcopy(calibration)) as cal, \
                        patch.object(gate, "quality", side_effect=lambda *_: copy.deepcopy(quality)) as qual:
                    invoke = lambda: gate.seal_profile([case], {"case": {**baseline, "audio_sha256": "audio"}},
                        {"case": {}}, {"case": baseline}, Path("unused"), {"correct": correct, "total": 10})
                    if passes:
                        result = tool.adapted_seal(gate, invoke, exceptions, {}, limits)
                        self.assertEqual(result["bias_limit"], 30)
                        self.assertEqual(result["bias_limit_unit"], "names")
                        self.assertEqual(result["quality"], quality)
                        self.assertIsNone(result["quality"]["provisional_bias_limit"])
                        self.assertFalse(result["quality"]["tiers"]["30"]["passed"])
                        self.assertEqual(result["known_model_limits"][0]["classification"], "known_model_limit")
                        self.assertEqual(result["bias_limit_policy"]["origin"], "operator-ruling-not-a-passing-tier")
                        json.dumps(result, allow_nan=False)
                    else:
                        with self.assertRaisesRegex(ValueError, "private aggregate"):
                            tool.adapted_seal(gate, invoke, exceptions, {}, limits)
                    self.assertIs(gate.calibration, cal)
                    self.assertIs(gate.quality, qual)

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
