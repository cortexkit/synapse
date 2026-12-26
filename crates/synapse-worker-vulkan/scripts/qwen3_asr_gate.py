#!/usr/bin/env python3
"""Exercise the Vulkan worker directly against sealed public Qwen3-ASR fixtures."""

import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
REFERENCE = ROOT / "bench/parity/reference"
TRACES = ROOT / "bench/parity/fixtures/qwen3-asr-1.7b/traces"
sys.path.insert(0, str(REFERENCE))
sys.path.insert(0, str(ROOT))
from bench.parity.reference.qwen3_asr_corpus import expand  # noqa: E402
from bench.parity.reference.qwen3_asr_reference import canonical, sha256  # noqa: E402

MAX_FRAME = 64 * 1024 * 1024
IDLE = 120  # worker_host/liveness.rs INFERENCE_IDLE
PREFILL_CHUNK = 256  # src/asr/request.rs PREFILL_CHUNK
DECODE_PROGRESS = 16  # src/asr/request.rs DECODE_PROGRESS_INTERVAL
SMOKE = (
    "frontend-short", "frontend-sub-100-remainder", "frontend-over-30s",
    "librispeech-test-clean-1089-134686-0001", "single-name-1188-133604-0038",
    "near-silence-00", "noise-00", "long-form-120-list", "long-form-570-list", "over-limit",
)
STOP = {151643, 151645}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def sealed_teacher(teacher, cases, profile):
    expected = {id for id, case in cases.items() if not case.get("refusal")}
    paths = {p.stem: p for p in teacher.glob("*.json")}
    require(set(paths) == expected, "teacher directory does not cover the sealed public corpus")
    teachers = {id: read_json(path) for id, path in paths.items()}
    require(hashlib.sha256(canonical(teachers)).hexdigest() == profile["teacher_sha256"],
            "teacher archive digest differs from the sealed profile")
    return teachers


def tensor(root, item):
    path = (root / item["cache_path"]).resolve()
    require(path.is_relative_to(root), "tensor path escapes the mirror")
    raw = path.read_bytes()
    require(len(raw) == item["bytes"] and hashlib.sha256(raw).hexdigest() == item["sha256"],
            f"FP32 oracle tensor differs: {path.name}")
    return raw


def send(sock, frame):
    if isinstance(frame, dict):
        frame = canonical(frame)
    require(len(frame) <= MAX_FRAME, "outgoing frame exceeds negotiated limit")
    sock.sendall(struct.pack("<I", len(frame)) + frame)


def receive(sock, deadline):
    def exact(n):
        data = bytearray(n)
        view = memoryview(data)
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("worker stopped making progress")
            sock.settimeout(remaining)
            received = sock.recv_into(view)
            if not received:
                raise EOFError("worker closed connection before its terminal response")
            view = view[received:]
        return data

    size = struct.unpack("<I", exact(4))[0]
    require(size <= MAX_FRAME, "incoming frame exceeds negotiated limit")
    return exact(size)


class NamedPipe:
    """The subset of a listening and connected socket that the gate uses, on a
    Windows named pipe. Reads poll, because a blocking pipe has no timeout."""

    def __init__(self, name):
        import _winapi
        self.api, self.wait = _winapi, None
        self.handle = _winapi.CreateNamedPipe(
            name, _winapi.PIPE_ACCESS_DUPLEX, 0, 1, 1 << 20, 1 << 20, 0, _winapi.NULL)  # 0: bytes, blocking

    def accept(self):
        try:
            self.api.ConnectNamedPipe(self.handle, False)
        except OSError as error:
            if error.winerror != 535:  # ERROR_PIPE_CONNECTED: the worker was faster
                raise
        return self, None

    def settimeout(self, seconds):
        self.wait = seconds

    def recv_into(self, view):
        deadline = time.monotonic() + self.wait
        try:
            while not (available := self.api.PeekNamedPipe(self.handle, 0)[0]):
                if time.monotonic() > deadline:
                    raise TimeoutError("worker stopped making progress")
                time.sleep(0.001)
            data = self.api.ReadFile(self.handle, min(available, len(view)))[0]
        except BrokenPipeError:
            return 0
        view[:len(data)] = data
        return len(data)

    def sendall(self, data):
        while data:
            data = data[self.api.WriteFile(self.handle, data)[0]:]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None


@contextlib.contextmanager
def listen():
    if sys.platform == "win32":
        name = rf"\\.\pipe\synapse-asr-gate-{os.getpid()}"
        with NamedPipe(name) as listener:
            yield listener, ["--pipe", name]
        return
    # AF_UNIX paths are short on both Linux and macOS.
    with tempfile.TemporaryDirectory(prefix="syn-asr-") as sockdir, socket.socket(socket.AF_UNIX) as listener:
        address = str(Path(sockdir) / "worker.sock")
        listener.bind(address)
        listener.listen(1)
        listener.settimeout(30)
        yield listener, ["--socket", address]


def rss_bytes(pid):
    if sys.platform == "win32":
        row = subprocess.check_output(["tasklist", "/fo", "csv", "/nh", "/fi", f"PID eq {pid}"], text=True)
        return int("".join(filter(str.isdigit, row.strip().split('","')[-1]))) * 1024
    text = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True)
    return int(text.strip()) * 1024


def device_bytes(pid):
    if sys.platform != "linux":
        return None
    # Include graphics contexts as well as compute contexts: NVIDIA can
    # classify a Vulkan compute process as graphics.
    raw = subprocess.check_output(["nvidia-smi", "-q", "-x"])
    rows = [row for row in ET.fromstring(raw).findall("./gpu/processes/process_info")
            if row.findtext("pid") == str(pid)]
    require(bool(rows), "NVIDIA did not report device memory for the worker")
    return sum(int(row.findtext("used_memory", "N/A").split()[0]) for row in rows) * 1024 * 1024


class Worker:
    def __init__(self, sock, process, revision, nvml):
        self.sock, self.process, self.revision, self.nvml = sock, process, revision, nvml

    def load(self, path, digest):
        self.sock.settimeout(600)
        send(self.sock, {"type": "LOAD", "req_id": "load", "format": "qwen3-asr",
                         "artifact_path": str(path), "artifact_digest": digest,
                         "runtime_config": {"asr_revision": self.revision, "max_duration_ms": "600000"}})
        return json.loads(receive(self.sock, time.monotonic() + 600))

    def measure(self):
        return rss_bytes(self.process.pid), device_bytes(self.process.pid) if self.nvml else None

    def run(self, request, mel, expected_progress, stall_at=None, measure=False):
        self.sock.settimeout(IDLE)
        send(self.sock, request)
        send(self.sock, mel)
        encoder, progress = None, 0
        marks = []
        peak_rss = peak_device = 0
        started = time.monotonic()
        deadline = started + IDLE
        longest_gap = 0.0
        previous = started
        while True:
            try:
                reply = json.loads(receive(self.sock, deadline))
            except TimeoutError:
                if stall_at is not None and progress >= stall_at:
                    return {"stall_classification": "no_progress_hang", "completed": progress}
                raise
            finished = time.monotonic()
            longest_gap = max(longest_gap, finished - previous)
            previous = finished
            require(reply["req_id"] == request["req_id"], "response req_id differs")
            variant = reply["type"]
            if variant == "PROGRESS":
                progress += 1
                marks.append(finished - started)
                require(encoder is None and reply["phase"] == "inference" and reply["completed"] == progress,
                        "invalid progress order, phase or counter")
                if measure and (progress == 1 or progress % 16 == 0):
                    rss, device = self.measure()
                    peak_rss, peak_device = max(peak_rss, rss), max(peak_device, device or 0)
                if progress == stall_at:
                    os.kill(self.process.pid, signal.SIGSTOP)
                deadline = finished + IDLE
            elif variant == "ASR_ENCODER_OUTPUT":
                require(progress == expected_progress and encoder is None,
                        f"expected {expected_progress} progress frames before observation, saw {progress}")
                count = request["span"]["len"]
                encoder = receive(self.sock, finished + IDLE)
                require(reply["audio_tokens"] == count and len(encoder) == count * 2048 * 4,
                        "invalid ASR_ENCODER_OUTPUT shape")
                decoded = finished - started
                deadline = time.monotonic() + IDLE
            elif variant == "ASR_TOKENS":
                require(request["observe"] and reply["observe"] and encoder is not None,
                        "missing ASR observations")
                require(reply["count"] == len(request["forced_ids"]) + 1, "forced position count differs")
                raw = receive(self.sock, finished + IDLE)
                require(len(raw) == reply["count"] * 12, "invalid ASR_TOKENS length")
                ids = []
                for id, top1, margin in struct.iter_unpack("<IIf", raw):
                    require(id == top1 and 0 <= id < 151936 and math.isfinite(margin) and margin >= 0,
                            "invalid ASR_TOKENS observation")
                    ids.append(id)
                return {"encoder": encoder, "ids": ids, "progress": progress,
                        "marks": marks, "decoded_s": decoded,
                        "max_idle_s": longest_gap, "request_s": time.monotonic() - started,
                        "sampled_peak_rss_bytes": peak_rss, "sampled_peak_device_bytes": peak_device or None}
            elif variant == "ERR":
                return {"error": reply["code"], "progress": progress}
            else:
                raise ValueError(f"unexpected response {variant}")


def progress_count(request, prefill_chunk=PREFILL_CHUNK):
    span = request["span"]
    chunks = math.ceil(request["valid_mel_frames"] / 100)
    encoder = math.ceil(chunks / 8) + 24 + 1
    prefill = sum(math.ceil(n / prefill_chunk) for n in (span["start"], span["len"],
                   len(request["prompt_ids"]) - span["start"] - span["len"]))
    return encoder, encoder + prefill + (len(request.get("forced_ids", [])) + 1) // 16


def phases(request, marks, decoded_s, prefill_chunk=PREFILL_CHUNK):
    """Split a request's time by phase, from when its progress frames arrived.

    The rate for one word piece comes from the frames during decoding, in up to
    three equal windows, so that its growth with the number of keys is visible.
    """
    encoder, prefilled = progress_count({**request, "forced_ids": []}, prefill_chunk)
    prompt = len(request["prompt_ids"])
    timing = {"encoder_s": marks[encoder - 1], "prefill_s": marks[prefilled - 1] - marks[encoder - 1],
              "prompt_positions": prompt, "decode_s": decoded_s - marks[prefilled - 1],
              "word_pieces": len(request["forced_ids"]) + 1}
    decode = marks[prefilled:]
    steps = len(decode) - 1
    count = min(steps, 3)
    timing["decode_windows"] = []
    for i in range(count):
        first, last = i * steps // count, (i + 1) * steps // count
        timing["decode_windows"].append({
            "keys": prompt + DECODE_PROGRESS * (first + last + 2) // 2,
            "ms_per_word_piece": (decode[last] - decode[first]) * 1000 / ((last - first) * DECODE_PROGRESS)})
    return timing


def request_for(id, model_ref, teacher, trace):
    return {"type": "ASR_TRANSCRIBE", "req_id": id, "model_ref": model_ref,
            "observe": True, "forced_ids": teacher["generated_ids"][:-1],
            "max_new_tokens": teacher["cap"], "span": teacher["span"],
            "prompt_ids": teacher["prompt_ids"], "mel_frames": trace["mel_frames"],
            "valid_mel_frames": trace["valid_mel_frames"]}


def min_cosine(expected, actual):
    import numpy as np
    a = np.frombuffer(expected, dtype="<f4").reshape(-1, 2048)
    b = np.frombuffer(actual, dtype="<f4").reshape(-1, 2048)
    require(a.shape == b.shape, "ASR encoder row count differs")
    cosine = []
    for start in range(0, len(a), 128):
        x, y = a[start:start + 128].astype("float64"), b[start:start + 128].astype("float64")
        lengths = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        require(bool(np.all(lengths > 0) and np.all(np.isfinite(lengths))), "invalid ASR encoder vector")
        cosine.extend(np.sum(x * y, axis=1) / lengths)
    return float(min(cosine))


def grade(worker, id, teacher, tensors, model_ref, tau, prefill_chunk):
    trace_path = TRACES / f"{id}.json"
    trace = read_json(trace_path)
    require(teacher["id"] == id and sha256(trace_path) == teacher["fp32_trace_sha256"],
            f"FP32 oracle trace differs: {id}")
    require(teacher["prompt_ids"] == trace["prompt_ids"] and teacher["span"] == trace["span"],
            f"teacher and FP32 prompt differ: {id}")
    request = request_for(id, model_ref, teacher, trace)
    measured = worker.run(request, tensor(tensors, trace["mel"]), progress_count(request, prefill_chunk)[1])
    require("error" not in measured, f"in-limit fixture refused: {id}: {measured}")
    timing = phases(request, measured.pop("marks"), measured.pop("decoded_s"), prefill_chunk)
    minimum = min_cosine(tensor(tensors, trace["encoder"]), measured.pop("encoder"))
    actual = measured.pop("ids")
    expected, margins = teacher["generated_ids"], teacher["top_two_margins"]
    require(len(actual) == len(expected) == len(margins), f"teacher trace shape differs: {id}")
    disagreed = [i for i, (a, e, m) in enumerate(zip(actual, expected, margins)) if m > tau and a != e]
    return {"id": id, "encoder_min_cosine": minimum, "graded": sum(m > tau for m in margins),
            "exempt": sum(m <= tau for m in margins), "top1_disagreements": len(disagreed),
            "first_disagreement": disagreed[0] if disagreed else None,
            "passed": minimum >= 0.999 and not disagreed, **measured, "timing": timing}


def controls(worker, model_ref, teachers, tensors, stall_check, peak_check, prefill_chunk):
    trace = read_json(TRACES / "frontend-short.json")
    teacher = teachers["frontend-short"]
    require(teacher["generated_ids"][0] not in STOP, "budget control unexpectedly has a stop prediction")
    req = request_for("empty-forced", model_ref, teacher, trace)
    req.update(forced_ids=[], max_new_tokens=1)
    mel = tensor(tensors, trace["mel"])
    result = worker.run(req, mel, progress_count(req, prefill_chunk)[1])
    require(len(result.get("ids", [])) == 1, "empty forced trace did not return one prediction")
    req.pop("forced_ids")
    req.update(req_id="no-stop-limit", observe=False)
    result = worker.run(req, mel, progress_count(req, prefill_chunk)[1])
    require(result.get("error") == "decode_limit_reached", f"expected decode budget refusal: {result}")
    yield {"id": "no-stop-limit", "passed": True, **result}

    if peak_check:
        trace = read_json(TRACES / "long-form-570-list.json")
        req = request_for("peak-600s-full-list", model_ref, teachers["long-form-570-list"], trace)
        # Preserve the full teacher prompt outside the audio span. Extend the
        # mel input with its last frame; this is a memory test, not a parity row.
        span = req["span"]
        ids = req["prompt_ids"]
        req.update(prompt_ids=ids[:span["start"]] + [151676] * 7800 + ids[span["start"] + span["len"]:],
                   span={"start": span["start"], "len": 7800}, mel_frames=60000, valid_mel_frames=60000,
                   max_new_tokens=15064, forced_ids=[])
        mel = tensor(tensors, trace["mel"])
        mel += mel[-512:] * (60000 - trace["mel_frames"])
        result = worker.run(req, mel, progress_count(req, prefill_chunk)[1], measure=True)
        require(len(result.pop("ids", [])) == 1, f"max-duration allocation request failed: {result}")
        for key in ("encoder", "marks", "decoded_s"):
            result.pop(key)
        yield {"id": req["req_id"], "passed": True, **result}

    if stall_check:
        id = "long-form-120-list"
        trace = read_json(TRACES / f"{id}.json")
        req = request_for("prefill-stall", model_ref, teachers[id], trace)
        encoder, expected = progress_count(req, prefill_chunk)
        result = worker.run(req, tensor(tensors, trace["mel"]), expected, stall_at=encoder + 1)
        require(result.get("stall_classification") == "no_progress_hang", "prefill stall escaped idle deadline")
        yield {"id": req["req_id"], "passed": True, **result}


def gate(args, case_ids, cases, teachers, profile, manifest, revision):
    # Keep the canonical manifest beside the files. A temporary subdirectory
    # uses symlinks so the immutable multi-gigabyte artifacts are not copied.
    args.output.mkdir(parents=True, exist_ok=False)
    receipts = args.output / "cases.jsonl"
    with tempfile.TemporaryDirectory(prefix="synapse-asr-", dir=args.output) as temp:
        temp = Path(temp)
        manifest_path = temp / "load.json"
        manifest_path.write_bytes(manifest)
        for item in json.loads(manifest).values():
            # Windows allows symlinks only to administrators.
            link = os.link if sys.platform == "win32" else os.symlink
            link(args.weights / item["path"], temp / item["path"])
        with listen() as (listener, endpoint):
            nonce = os.urandom(16).hex()
            command = [str(args.worker), *endpoint, "--nonce", nonce]
            if args.moltenvk_loader:
                command += ["--moltenvk-asr-loader", str(args.moltenvk_loader)]
            with (args.output / "worker.stderr").open("wb") as log:
                child = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=log)
                try:
                    conn, _ = listener.accept()
                    with conn:
                        hello = json.loads(receive(conn, time.monotonic() + 30))
                        require(hello["v"] == 4 and hello["nonce"] == nonce and hello["max_frame"] >= MAX_FRAME,
                                "worker HELLO handshake differs")
                        send(conn, {"v": 4, "accept": True, "max_frame": MAX_FRAME})
                        worker = Worker(conn, child, revision, args.nvidia)
                        loaded = worker.load(manifest_path, "sha256:" + hashlib.sha256(manifest).hexdigest())
                        require(loaded["type"] == "LOADED" and loaded["asr_revision"] == revision
                                and loaded["dims"] == 2048 and "transcribe_revision" not in loaded,
                                f"worker did not acknowledge pinned ASR LOAD: {loaded}")
                        model_ref = loaded["model_ref"]
                        rss, device = worker.measure()
                        (args.output / "load.json").write_bytes(canonical({
                            "reply": loaded, "host_rss_bytes": rss, "observed_device_bytes": device,
                            "kernel_revision": hello["kernel_revision"], "manifest_digest": hello["manifest_digest"],
                        }))
                        if args.resident_limit:
                            require(device is not None and device <= args.resident_limit,
                                    "post-LOAD NVIDIA residency exceeds declared device bound")
                        failures = 0
                        with receipts.open("w") as report:
                            def record(row):
                                print(json.dumps(row), file=report, flush=True)
                                print(json.dumps(row), flush=True)
                                return not row["passed"]

                            for id in case_ids:
                                if cases[id].get("refusal"):
                                    frames = cases[id]["sample_count"] // 160
                                    request = {"type": "ASR_TRANSCRIBE", "req_id": id, "model_ref": model_ref,
                                               "mel_frames": frames, "valid_mel_frames": frames, "observe": False,
                                               "prompt_ids": [], "span": {"start": 0, "len": 0}, "max_new_tokens": 1}
                                    result = worker.run(request, bytes(frames * 512), 0)
                                    row = {"id": id, "passed": result == {"error": cases[id]["refusal"], "progress": 0}, **result}
                                else:
                                    row = grade(worker, id, teachers[id], args.tensors, model_ref, profile["tau"],
                                                args.prefill_chunk)
                                failures += record(row)
                            for row in controls(worker, model_ref, teachers, args.tensors, args.stall_check, args.peak_check,
                                                args.prefill_chunk):
                                if row["id"] == "peak-600s-full-list" and args.peak_limit:
                                    sampled = row["sampled_peak_device_bytes"]
                                    row["passed"] = sampled is not None and sampled <= args.peak_limit
                                failures += record(row)
                        if not args.stall_check:
                            conn.settimeout(5)
                            send(conn, {"type": "SHUTDOWN"})
                            require(child.wait(timeout=10) == 0, "worker exited unsuccessfully")
                        return 1 if failures else 0
                finally:
                    if child.poll() is None:
                        child.kill()
                        child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--teacher", required=True, type=Path, help="q8 directory from the sealed windowed reference run")
    parser.add_argument("--tensors", required=True, type=Path, help="FP32 external tensor cache root")
    parser.add_argument("--weights", required=True, type=Path, help="directory containing the three derived files")
    parser.add_argument("--output", required=True, type=Path, help="new evidence directory")
    parser.add_argument("--smoke", action="store_true", help="run the named ten-case subset")
    parser.add_argument("--case", action="append", help="diagnose just the specified public case (repeatable)")
    parser.add_argument("--prefill-chunk", type=int, default=PREFILL_CHUNK,
                        help="prefill chunk of the tested worker, when it is not built from this checkout")
    parser.add_argument("--moltenvk-loader", type=Path)
    parser.add_argument("--nvidia", action="store_true", help="sample NVIDIA driver memory via nvidia-smi on Linux")
    parser.add_argument("--resident-limit", type=int, help="declared post-LOAD device bound in bytes (requires --nvidia)")
    parser.add_argument("--peak-limit", type=int, help="declared device peak in bytes (requires --nvidia --peak-check)")
    parser.add_argument("--peak-check", action="store_true", help="also run a 600-second full-list memory fixture")
    parser.add_argument("--stall-check", action="store_true", help="SIGSTOP this runner's worker during prefill; takes 120 seconds")
    args = parser.parse_args()
    for key in ("worker", "teacher", "tensors", "weights", "output"):
        setattr(args, key, getattr(args, key).resolve())
    require(not (args.smoke and args.case), "choose --smoke or --case, not both")
    require(not args.peak_limit or args.peak_check, "--peak-limit needs --peak-check")
    require(not (args.resident_limit or args.peak_limit) or args.nvidia, "device limits need --nvidia")
    cases = {case["id"]: case for case in expand(read_json(REFERENCE / "qwen3-asr-corpus.json"))["cases"]}
    profile = read_json(REFERENCE / "qwen3-asr-quant-profile.json")
    require(profile["engine_slices_allowed"] and profile["status"] == "sealed", "missing sealed quantization profile")
    teachers = sealed_teacher(args.teacher, cases, profile)
    case_ids = SMOKE if args.smoke else args.case or tuple(cases)
    require(len(set(case_ids)) == len(case_ids) and set(case_ids) <= set(cases), "invalid public case selection")
    manifest = subprocess.check_output([args.worker, "--asr-load-manifest"])
    revision = subprocess.check_output([args.worker, "--asr-revision"], text=True).strip()
    return gate(args, case_ids, cases, teachers, profile, manifest, revision)


if __name__ == "__main__":
    raise SystemExit(main())
