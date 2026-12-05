"""Verify the Git snapshot, replay the registered outcomes, and optionally restore release checkpoints."""
import argparse
import csv
from collections import defaultdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
DIGITS = "0123"


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def local_path(name):
    pure = PurePosixPath(name)
    ensure(name == pure.as_posix() and not pure.is_absolute() and not set(pure.parts) & {".", ".."}
           and not any(":" in p or "\\" in p for p in pure.parts), f"Unsafe member path: {name}")
    path = ROOT.joinpath(*pure.parts).resolve()
    ensure(path != ROOT and path.is_relative_to(ROOT), f"Path escapes project: {name}")
    return path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(path):
    entries = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        stamp, name = line.split("  ", 1)
        ensure(re.fullmatch(r"[0-9a-f]{64}", stamp) and name not in entries, "Invalid or duplicate manifest entry")
        entries[name] = stamp
    return entries


def read(path):
    return json.loads(path.read_bytes())


def json_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def verify_files(info):
    tracked = manifest(ROOT/"PUBLIC-SHA256.txt")
    for name, expected in tracked.items():
        ensure(digest(local_path(name)) == expected, f"Published file differs: {name}")
    snapshot_files = {}
    for snapshot in info["rounds"]:
        folder = snapshot["path"]
        index = f"{folder}/MANIFEST.sha256"
        ensure(tracked[index] == snapshot["original_manifest_sha256"], f"Original manifest differs: {index}")
        originals = manifest(local_path(index))
        checkpoint_set = {}
        for name, old_hash in originals.items():
            full_name = f"{folder}/{name}"
            if name.endswith(".pt"):
                checkpoint_set[full_name] = old_hash
            else:
                variant = info["public_variants"].get(full_name)
                if variant:
                    ensure(variant["original_sha256"] == old_hash, f"Source variant mismatch: {full_name}")
                ensure(tracked.get(full_name) == (variant["public_sha256"] if variant else old_hash),
                       f"Unexpected difference from original release: {full_name}")
        ensure(len(checkpoint_set) == snapshot["checkpoint_count"], f"Checkpoint count differs for {folder}")
        snapshot_files[snapshot["asset"]] = checkpoint_set
    return len(tracked), snapshot_files


def replay_run(keys, predictions):
    ensure(len(keys) == len(predictions), "Different numbers of answers and predictions")
    lookup = defaultdict(list)
    roles = defaultdict(dict)
    seen = set()
    for row in predictions:
        ident = row["id"]
        ensure(ident not in seen and ident in keys, "Bad or duplicate blind prediction ID")
        seen.add(ident)
        key = keys[ident]
        probs = row["probs"]
        probs = [probs[d] for d in DIGITS] if isinstance(probs, dict) else probs
        ensure(len(probs) == 4 and all(math.isfinite(p) and 0 <= p <= 1 for p in probs)
               and abs(sum(probs)-1) < 1e-5, "Invalid probability distribution")
        correct = max(range(4), key=probs.__getitem__) == int(key["answer"])
        panel = key["panel"]
        if key["task"] == "lookup":
            lookup[panel].append(correct)
        else:
            group = (panel, key.get("case_id", key.get("pair_id")))
            field = key["member"], key["task"]
            ensure(field not in roles[group], "Duplicate role in counterfactual pair")
            roles[group][field] = correct
    scores = {k: {"lookup_correct": sum(v), "lookup_total": len(v)} for k,v in lookup.items()}
    for (panel, _), answers in roles.items():
        ensure(set(answers) == {(n, t) for n in (0, 1) for t in ("actor","patient")}, "Incomplete role pair")
        result = scores[panel]
        result["pair_correct"] = result.get("pair_correct", 0) + int(all(answers.values()))
        result["pairs"] = result.get("pairs", 0) + 1
    return scores


def replay_experiments(info):
    first, second, third = [local_path(r["path"]) for r in info["rounds"]]
    with (first/"Reports/results.csv").open(encoding="utf-8-sig") as f:
        training = list(csv.DictReader(f))
    ensure(len(training) == 18, "Incomplete round-one results")
    for row in training:
        language = read(first/"Experiments/evaluation"/row["id"]/"language.json")["natural_test"]
        reference = sum(c["nll"] * c["tokens"] for c in language["per_chapter"]) / language["tokens"]
        ensure(abs(reference-float(row["natural_nll"])) < 1e-5 and
               abs(math.exp(reference)-float(row["natural_ppl"])) < 0.001, "Round-one chapter score mismatch")
    total = 0
    for project, stage in ((second,"gate"), (third,"lookup"), (third,"event")):
        key_rows = json_rows(project/"Data"/f"{stage}_key.jsonl")
        keys = {k["id"]: k for k in key_rows}
        public = json_rows(project/"Data"/f"{stage}_inputs.jsonl")
        ensure(len(keys) == len(key_rows) == len(public) and keys.keys() == {r["id"] for r in public},
               f"Missing item IDs for {stage}")
        frozen = sorted((project/"Experiments"/stage).glob("*/blind.jsonl.gz"))
        ensure(len(frozen) == (13 if project==second else 12), f"Incomplete blind runs for {stage}")
        for path in frozen:
            outcomes = json_rows(path)
            scores = replay_run(keys, outcomes)
            official = read(path.parent/"summary.json")["panels"]
            ensure(set(scores) == set(official), f"Panel set differs: {path.parent.name}")
            for panel, metrics in scores.items():
                for name, result in metrics.items():
                    ensure(result == official[panel][name], f"Blind recount differs: {stage}/{panel}/{name}")
            total += len(outcomes)
    ensure(read(third/"Experiments/lookup-decision.json")["passing_arms"] == ["content"]
           and not read(third/"Experiments/event-decision.json")["passing_arms"]
           and read(third/"Experiments/transfer-decision.json")["status"] == "skipped_by_gate", "Unexpected gate decision")
    print(f"Matched 18 round-one chapter aggregates and recounted {total:,} blind predictions from rounds two and three.")


def verify_archive(path, record, expected, restore):
    ensure(path.stat().st_size == record["bytes"] and digest(path) == record["sha256"], f"ZIP digest mismatch: {path.name}")
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        ensure(len(entries) == len(expected) and {i.filename for i in entries} == set(expected),
               f"Unexpected checkpoint names: {path.name}")
        for entry in entries:
            name = entry.filename
            target = local_path(name)
            if restore and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
                    temp = Path(output.name)
                try:
                    with archive.open(entry) as src, temp.open("wb") as dst:
                        shutil.copyfileobj(src, dst, 1024 * 1024)
                    ensure(digest(temp) == expected[name], f"Checkpoint hash mismatch: {name}")
                    if target.exists():
                        ensure(digest(target) == expected[name], f"Conflicting local file: {name}")
                    else:
                        os.replace(temp, target)
                finally:
                    temp.unlink(missing_ok=True)
            else:
                with archive.open(entry) as src:
                    ensure(hashlib.file_digest(src, "sha256").hexdigest() == expected[name], f"Checkpoint mismatch: {name}")
                if restore:
                    ensure(digest(target) == expected[name], f"Conflicting local file: {name}")
    print(f"Verified {path.name}: {len(expected)} checkpoints" + (" restored or already present." if restore else "."))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoints", action="store_true", help="Require and verify every extracted model and optimizer checkpoint")
    cli.add_argument("--assets", type=Path, help="Directory containing one or more downloaded checkpoint ZIPs")
    cli.add_argument("--restore", action="store_true", help="Install verified ZIP members in their expected project directories")
    args = cli.parse_args()
    if args.restore and args.assets is None:
        cli.error("--restore requires --assets")
    info = read(ROOT/"PUBLICATION.json")
    count, snapshots = verify_files(info)
    replay_experiments(info)
    if args.assets:
        found = False
        for record in info["assets"]:
            path = args.assets/record["name"]
            if path.is_file():
                verify_archive(path, record, snapshots[path.name], args.restore)
                found = True
        ensure(found, "No recognized checkpoint ZIP in --assets")
    if args.checkpoints:
        for expected in snapshots.values():
            for name, stamp in expected.items():
                ensure(digest(local_path(name)) == stamp, f"Extracted checkpoint mismatch: {name}")
        print(f"Verified all {sum(map(len,snapshots.values()))} extracted PyTorch files.")
    print(f"Verified {count} published files against PUBLIC-SHA256.txt.")


if __name__ == "__main__":
    main()
