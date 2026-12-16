from concurrent.futures import ThreadPoolExecutor
import socket
import struct
import time
import unittest

import qwen3_asr_gate as gate


class AsrGateTests(unittest.TestCase):
    def test_named_smoke_subset_exists_in_public_corpus(self):
        cases = gate.expand(gate.read_json(gate.REFERENCE / "qwen3-asr-corpus.json"))["cases"]
        self.assertEqual(len(cases), 6560)
        self.assertEqual(len(set(gate.SMOKE)), 10)
        self.assertTrue(set(gate.SMOKE) <= {c["id"] for c in cases})
        self.assertTrue(all((gate.TRACES / (id + ".json")).is_file() for id in gate.SMOKE))

    def test_progress_count_includes_partial_prefill_and_every_sixteen_predictions(self):
        req = {"valid_mel_frames": 810, "span": {"start": 35, "len": 106},
               "prompt_ids": [0] * 142, "forced_ids": [0] * 31}
        self.assertEqual(gate.progress_count(req), (27, 36))

    def test_observed_frames_require_progress_before_encoder_output(self):
        for late in (False, True):
            with self.subTest(late=late):
                client, fake_worker = socket.socketpair()
                with client, fake_worker, ThreadPoolExecutor(max_workers=1) as threads:
                    worker = gate.Worker(client, None, "diagnostic", False)
                    request = {"req_id": "fixture", "observe": True, "span": {"len": 1}, "forced_ids": []}
                    progress = {"type": "PROGRESS", "req_id": "fixture", "completed": 1, "phase": "inference"}
                    def respond():
                        for _ in range(2):
                            gate.receive(fake_worker, time.monotonic() + 2)
                        gate.send(fake_worker, progress)
                        gate.send(fake_worker, {"type": "ASR_ENCODER_OUTPUT", "req_id": "fixture", "audio_tokens": 1})
                        gate.send(fake_worker, bytes(2048 * 4))
                        if late:
                            gate.send(fake_worker, {**progress, "completed": 2})
                        else:
                            gate.send(fake_worker, {"type": "ASR_TOKENS", "req_id": "fixture", "count": 1, "observe": True})
                            gate.send(fake_worker, struct.pack("<IIf", 11, 11, 0.125))

                    reply = threads.submit(respond)
                    if late:
                        with self.assertRaisesRegex(ValueError, "invalid progress order"):
                            worker.run(request, b"", expected_progress=1)
                    else:
                        self.assertEqual(worker.run(request, b"", expected_progress=1)["ids"], [11])
                    reply.result(timeout=2)


if __name__ == "__main__":
    unittest.main()
