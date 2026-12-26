#!/usr/bin/env python3
"""Select the windowed public reference from the original corpus and pinned FLEURS."""

import argparse
import csv
import json
from pathlib import Path
import tarfile

from prepare_parakeet import FLEURS_REV, audio_member, dataset_sources, fetch
from qwen3_asr_corpus import compact, dump, expand

LIBRI = ("librispeech-test-clean", "librispeech-test-other")
FLEURS = ("de", "es", "fr", "it", "nl", "pl", "ru")
NEW_FLEURS = {
    "ar": "ar_eg", "cs": "cs_cz", "hi": "hi_in", "id": "id_id",
    "ja": "ja_jp", "ko": "ko_kr",
    "ms": "ms_my", "pt": "pt_br", "ro": "ro_ro",
    "th": "th_th", "tr": "tr_tr", "vi": "vi_vn", "yue": "yue_hant_hk",
    "zh": "cmn_hans_cn",
}


def take(rows, count):
    selected = sorted(rows, key=lambda row: row["id"])[:count]
    if len(selected) != count:
        raise ValueError(f"expected {count} eligible corpus rows, found {len(selected)}")
    return selected


def old_cases(corpus):
    rows = expand(corpus)["cases"]
    by_id = {row["id"]: row for row in rows}
    unlisted = [row for row in rows if not row["terms"]]
    fleurs = tuple(f"fleurs-{code}-test" for code in FLEURS)

    def short(row):
        return row["sample_count"] // 160 <= 800

    copied = [row for split in LIBRI + fleurs for row in take(
        (row for row in unlisted if row["split"] == split and short(row)),
        20 if split in LIBRI else 2)]
    copied += [row for split in ("near-silence", "noise", "single-name") for row in take(
        (row for row in rows if row["split"] == split and short(row)), 5)]
    copied += [by_id["frontend-short"], by_id["frontend-sub-100-remainder"]]
    rebuilt = [row for split in fleurs for row in take(
        (row for row in unlisted if row["split"] == split and not short(row)), 5)]
    rebuilt += take((row for row in unlisted if row["split"] in LIBRI and not short(row)), 20)
    earnings = take((row for row in rows if row["split"] == "earnings22-test-200"
                     and row.get("tier") == 30 and row.get("baseline") is False), 10)
    for row in earnings:
        rebuilt.extend((by_id[row["id"] + "-none"], row))
    for seconds in (120, 300, 570):
        plain, listed = (by_id[f"long-form-{seconds}{suffix}"] for suffix in ("", "-list"))
        rebuilt.extend((plain, {**listed, "terms": listed["terms"][:30]}))
    rebuilt.append(by_id["frontend-over-30s"])
    return copied, rebuilt, by_id["over-limit"]


def fleurs_rows(code, config, pin, cache, choose):
    key = f"fleurs-{code}-test"
    tsv = pin[f"data/{config}/test.tsv"]
    archive = pin[f"data/{config}/audio/test.tar.gz"]
    table = fetch(tsv["url"], tsv["sha256"], cache / "sources")
    # Use the original human transcript and the recording id, not the sentence id.
    with table.open() as stream:
        # The transcripts hold plain quotation marks, which don't enclose anything.
        rows = sorted(csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE), key=lambda row: row[1])
    selected = choose(rows)
    wanted = {row[1] for row in selected}
    found = {}
    data = fetch(archive["url"], archive["sha256"], cache / "sources")
    with tarfile.open(data, "r|gz") as contents:
        for member in contents:
            name = Path(member.name).name
            if name in wanted:
                stream = contents.extractfile(member)
                if stream is None:
                    raise ValueError(f"FLEURS archive member has no audio: {member.name}")
                found[name] = {"member": member.name,
                               **audio_member(stream.read(), cache)}
    result = []
    for row in selected:
        audio = found[row[1]]
        if (audio["sample_count"], audio["sample_rate"], audio["channels"]) != (int(row[5]), 16000, 1):
            raise ValueError(f"FLEURS audio metadata mismatch: {row[1]}")
        result.append({"id": f"{key}-{Path(row[1]).stem}", "utterance_id": row[0],
                       "split": key, "ground_truth": row[2], "terms": [], "source": key,
                       **audio})
    return {key: archive, key + "-transcripts": tsv}, result


def english_pool(rows):
    # FLEURS has gender labels but no speaker IDs. Alternate the labels to
    # guarantee a speaker change at each join, without changing clip gain.
    pool = {kind: iter([row for row in rows if row[6].strip().lower() == kind])
            for kind in ("female", "male")}
    selected, samples = [], 0
    while samples <= 600 * 16000:
        kind = "female" if len(selected) % 2 == 0 else "male"
        row = next(pool[kind])
        samples += int(row[5])
        selected.append(row)
    return selected


def joined_english(rows, seconds):
    parts, samples = [], 0
    for row in rows:
        if samples + row["sample_count"] > seconds * 16000:
            break
        parts.append(row)
        samples += row["sample_count"]
    return {"id": f"fleurs-en-joined-{seconds}", "split": "fleurs-en-joined",
            "recipe": "concatenate", "parts": parts, "terms": [],
            "sample_count": seconds * 16000, "sample_rate": 16000, "channels": 1,
            "trailing_silence_samples": seconds * 16000 - samples,
            "ground_truth": " ".join(row["ground_truth"] for row in parts)}


def prepare(original, cache):
    copied, rebuilt, refusal = old_cases(original)
    configs = {**NEW_FLEURS, "en": "en_us"}
    paths = [f"data/{config}/{name}" for config in configs.values()
             for name in ("test.tsv", "audio/test.tar.gz")]
    pins = dataset_sources("google/fleurs", FLEURS_REV, paths)
    sources = {key: value for key, value in original["sources"].items()
               if key not in ("fleurs-el-test", "fleurs-el-test-transcripts")}
    novel = []
    for code, config in sorted(configs.items()):
        source, rows = fleurs_rows(code, config, pins, cache,
                                   english_pool if code == "en" else lambda rows: rows[:2])
        sources.update(source)
        novel.extend([joined_english(rows, sec) for sec in (120, 300, 600)] if code == "en" else rows)
        print(f"Prepared public FLEURS {config}", flush=True)
    cases = sorted(copied + rebuilt + novel + [refusal], key=lambda row: row["id"])
    if len(cases) != 185 or len({row["id"] for row in cases}) != len(cases):
        raise ValueError("unexpected windowed corpus population")
    return compact({"schema": original["schema"], "seed": original["seed"], "sources": sources,
                    "copied_trace_ids": sorted(row["id"] for row in copied), "cases": cases})


def stage_audio(document, cache):
    """Fetch every source once and cache only the members selected for this run."""
    import hashlib
    from qwen3_asr_reference import sha256

    def members(row):
        if row.get("recipe") == "concatenate":
            for part in row["parts"]:
                yield from members(part)
        elif "audio_sha256" in row:
            yield row

    def key(row):
        return row.get("source") or {"single-name": "librispeech-test-clean",
                                     "earnings22-test-200": "earnings22"}.get(row["split"], row["split"])

    destination = cache / "audio"
    destination.mkdir(parents=True, exist_ok=True)
    missing = {}
    for row in expand(document)["cases"]:
        for part in members(row):
            digest = part["audio_sha256"]
            path = destination / digest
            if not path.exists() or sha256(path) != digest:
                missing.setdefault(key(part), set()).add(digest)

    for name, wanted in sorted(missing.items()):
        source = document["sources"][name]
        data = fetch(source["url"], source["sha256"], cache / "sources")

        def store(raw):
            digest = hashlib.sha256(raw).hexdigest()
            if digest in wanted:
                temp = destination / (digest + ".partial")
                temp.write_bytes(raw)
                temp.replace(destination / digest)
                wanted.remove(digest)

        if source["url"].endswith(".parquet"):
            import pyarrow.parquet as pq
            for batch in pq.ParquetFile(data).iter_batches(batch_size=16, columns=["audio"]):
                for row in batch.to_pylist():
                    store(row["audio"]["bytes"])
                if not wanted:
                    break
        else:
            with tarfile.open(data, "r|gz") as contents:
                for member in contents:
                    if member.isfile():
                        stream = contents.extractfile(member)
                        if stream is None:
                            raise ValueError(f"public archive member has no audio: {member.name}")
                        store(stream.read())
                    if not wanted:
                        break
        if wanted:
            raise ValueError(f"{name} missing audio members: {sorted(wanted)}")
        print(f"Staged public audio from {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-corpus", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    original = json.loads(args.original_corpus.read_bytes())
    document = json.loads(args.output.read_bytes()) if args.output.exists() else prepare(original, args.cache)
    stage_audio(document, args.cache)
    dump(args.output, document)


if __name__ == "__main__":
    main()
