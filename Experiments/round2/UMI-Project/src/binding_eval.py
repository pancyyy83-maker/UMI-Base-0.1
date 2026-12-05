"""Round-two blind next-token inference and separate scoring of matched role reversals."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

DIGITS = ("0", "1", "2", "3")
TASKS = ("actor", "patient", "lookup")
PANELS = {"gate": ("gate",), "transfer": ("old_active", "new_active", "old_passive", "new_passive",
                                          "old_focus", "new_focus")}
BATCH_SIZE = 32
PROTOCOL = "round2-binding-fp32-v1"


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        rows = []
        for index, line in enumerate(stream, 1):
            try:
                rows.append(json.loads(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{index}: invalid JSON line") from exc
    return rows


@contextmanager
def pending_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        yield staged
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def write_lines(stream, rows):
    for row in rows:
        stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def write_gzip(path, rows):
    with pending_file(path) as tmp, tmp.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=6, mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="\n") as text:
                write_lines(text, rows)


def write_json(path, data):
    with pending_file(path) as tmp:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8", newline="\n")


def index_rows(rows, name):
    indexed = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError(f"{name}: invalid item id")
        identity = row["id"]
        if identity in indexed:
            raise ValueError(f"{name}: duplicate item id {identity}")
        indexed[identity] = row
    if not indexed:
        raise ValueError(f"{name}: zero rows")
    return indexed


def public_rows(rows):
    data = index_rows(rows, "public inputs")
    for item, row in data.items():
        if set(row) != {"id", "prompt"} or not isinstance(row["prompt"], str) or not row["prompt"]:
            raise ValueError(f"{item}: blind rows must contain only id and a nonempty prompt")
    return data


def prob(value, context):
    if (not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value)
            or not 0 <= value <= 1):
        raise ValueError(f"{context}: invalid probability {value!r}")
    return float(value)


def score_item(row, pred, prompt):
    item = row["id"]
    task, gold = row.get("task"), row.get("answer")
    cast = row.get("cast")
    if (task not in TASKS or gold not in DIGITS or not isinstance(cast, list) or len(cast) != 4
            or any(not isinstance(name, str) or not name for name in cast) or len(set(cast)) != 4):
        raise ValueError(f"{item}: invalid task, answer or four-name cast")
    if (row.get("actor") not in cast or row.get("patient") not in cast or row["actor"] == row["patient"]
            or row.get("target_name") != cast[int(gold)]
            or (task in ("actor", "patient") and row[task] != row["target_name"])):
        raise ValueError(f"{item}: true roles, target name or answer disagree")
    if not isinstance(row.get("story"), str) or not row["story"]:
        raise ValueError(f"{item}: missing sealed story")
    legend = ", ".join(f"{i} {name}" for i, name in enumerate(cast))
    question = {"actor": "First actor?", "patient": "First patient?",
                "lookup": f"Number of {row['target_name']}?"}[task]
    if prompt != f"Cast: {legend}.\nStory: {row['story']}\n{question} 0-3 cast=":
        raise ValueError(f"{item}: sealed cast, story or task does not match the actual public prompt")
    values = pred.get("probs")
    if not isinstance(values, dict) or set(values) != set(DIGITS):
        raise ValueError(f"{item}: expected probabilities for exactly 0, 1, 2, 3")
    values = {d: prob(values[d], item) for d in DIGITS}
    if not math.isclose(math.fsum(values.values()), 1, rel_tol=0, abs_tol=1e-7):
        raise ValueError(f"{item}: conditional probabilities are not normalized")
    mass = prob(pred.get("valid_mass"), item)
    unrestricted = pred.get("unrestricted_id")
    if type(unrestricted) is not int or unrestricted < 0:
        raise ValueError(f"{item}: invalid unrestricted token id")
    raw = pred.get("raw_option_probs", {d: mass * values[d] for d in DIGITS})
    if not isinstance(raw, dict) or set(raw) != set(DIGITS) or any(
            not math.isclose(prob(raw[d], item), mass * values[d], rel_tol=1e-7, abs_tol=1e-15)
            for d in DIGITS):
        raise ValueError(f"{item}: raw four-option probabilities disagree with their mass")
    best = max(values.values())
    winners = [d for d in DIGITS if values[d] == best]
    selected = winners[0]
    nll = -math.log(values[gold]) if values[gold] else None
    if "log_probs" in pred:
        logs = pred["log_probs"]
        if not isinstance(logs, dict) or set(logs) != set(DIGITS) or any(
                not isinstance(logs[d], (float, int)) or not math.isfinite(logs[d]) or logs[d] > 1e-12
                or not math.isclose(math.exp(logs[d]), values[d], rel_tol=1e-7, abs_tol=1e-15)
                for d in DIGITS):
            raise ValueError(f"{item}: inconsistent conditional log probabilities")
        nll = -logs[gold]
    unrestricted_digit = pred.get("unrestricted_digit")
    if unrestricted_digit is not None and unrestricted_digit not in DIGITS:
        raise ValueError(f"{item}: invalid unrestricted digit")
    return {"id": item, "task": task, "prompt": prompt, "answer": gold, "predicted": selected,
            "target_name": row["target_name"], "predicted_name": cast[int(selected)],
            "correct": selected == gold, "tie": len(winners) > 1, "tied_digits": winners,
            "probs": values, "raw_option_probs": raw, "valid_mass": mass,
            "gold_probability": values[gold], "nll": nll, "unrestricted_id": unrestricted,
            "unrestricted_digit": unrestricted_digit, "unrestricted_correct": unrestricted_digit == gold}


def score_world(rows):
    if set(rows) != set(TASKS):
        raise ValueError(f"{tuple(rows)}: one actor, patient and lookup item required per member")
    record = rows["actor"][0]
    metadata = ("panel", "base_pair_id", "pair_id", "member", "cast", "actor", "patient", "story")
    for field in metadata:
        if field not in record or any(r[0].get(field) != record[field] for r in rows.values()):
            raise ValueError(f"{record['id']}: inconsistent world field {field}")
    verbs = {r[0].get("verb", r[0].get("predicate", "unrecorded")) for r in rows.values()}
    if len(verbs) != 1:
        raise ValueError(f"{record['id']}: inconsistent verb")
    decisions = {task: rows[task][1] for task in TASKS}
    a, p, lookup = (decisions[t] for t in TASKS)
    if any(r[0].get("lookup_name", lookup["target_name"]) != lookup["target_name"] for r in rows.values()):
        raise ValueError(f"{record['id']}: inconsistent lookup name")
    blocks = {r[0].get("sampling_block_id", r[0]["base_pair_id"]) for r in rows.values()}
    if len(blocks) != 1 or any(not isinstance(b, str) or not b for b in blocks):
        raise ValueError(f"{record['id']}: inconsistent sampling block")
    return {**{f: record[f] for f in metadata}, "verb": verbs.pop(), "decisions": decisions,
            "sampling_block_id": blocks.pop(),
            "world_both_correct": a["correct"] and p["correct"],
            "same_person_error": a["predicted_name"] == p["predicted_name"],
            "swapped_role_error": a["predicted_name"] == record["patient"]
                                  and p["predicted_name"] == record["actor"],
            "lookup_correct": lookup["correct"]}


def score_pair(worlds):
    by_member = {w["member"]: w for w in worlds}
    if len(worlds) != 2 or set(by_member) != {0, 1}:
        raise ValueError("each counterfactual pair requires both distinct members")
    first, second = by_member[0], by_member[1]
    if (any(first[k] != second[k] for k in ("panel", "pair_id", "base_pair_id", "sampling_block_id", "verb", "cast"))
            or first["actor"] != second["patient"] or first["patient"] != second["actor"]
            or first["decisions"]["lookup"]["target_name"] != second["decisions"]["lookup"]["target_name"]
            or first["story"] == second["story"]):
        raise ValueError(f"{first['pair_id']}: members must reverse the true roles with shared cast and lookup")
    a0, a1 = (w["decisions"]["actor"] for w in (first, second))
    p0, p1 = (w["decisions"]["patient"] for w in (first, second))
    # Compare each answer digit with the very same digit after the true role reverses.
    evidence = {}
    for task, d0, d1 in (("actor", a0, a1), ("patient", p0, p1)):
        g0, g1 = d0["answer"], d1["answer"]
        evidence[task] = (d0["probs"][g0] - d1["probs"][g0] + d1["probs"][g1] - d0["probs"][g1]) / 2
    return {"panel": first["panel"], "base_pair_id": first["base_pair_id"], "pair_id": first["pair_id"],
            "sampling_block_id": first["sampling_block_id"], "verb": first["verb"], "cast": first["cast"],
            "members": [0, 1], "world_both_correct": [w["world_both_correct"] for w in (first, second)],
            "item_ids": [{t: w["decisions"][t]["id"] for t in TASKS} for w in (first, second)],
            "gold_digits": [{t: w["decisions"][t]["answer"] for t in TASKS} for w in (first, second)],
            "predicted_digits": [{t: w["decisions"][t]["predicted"] for t in TASKS} for w in (first, second)],
            "pair_correct": first["world_both_correct"] and second["world_both_correct"],
            "lookup_both_correct": first["lookup_correct"] and second["lookup_correct"],
            "same_person_error": first["same_person_error"] or second["same_person_error"],
            "roles_reverse_with_evidence": (a0["predicted"] == p1["predicted"]
                                            and p0["predicted"] == a1["predicted"]
                                            and a0["predicted"] != p0["predicted"]),
            "unchanged_role_predictions": a0["predicted"] == a1["predicted"] and p0["predicted"] == p1["predicted"],
            "signed_true_role_probability_change": evidence}


def mean(values):
    materialized = list(values)
    return math.fsum(materialized) / len(materialized) if materialized else None


def counts(worlds, pairs):
    out = {"pairs": len(pairs), "pair_correct": sum(p["pair_correct"] for p in pairs),
           "worlds": len(worlds), "world_both_correct": sum(w["world_both_correct"] for w in worlds),
           "same_person_errors": sum(w["same_person_error"] for w in worlds),
           "swapped_role_errors": sum(w["swapped_role_error"] for w in worlds)}
    for task in TASKS:
        out[f"{task}_correct"] = sum(w["decisions"][task]["correct"] for w in worlds)
        out[f"{task}_total"] = len(worlds)
    return out


def task_stats(rows):
    confusion = [[0] * 4 for _ in DIGITS]
    for d in rows:
        confusion[int(d["answer"])][int(d["predicted"])] += 1
    total = len(rows)
    correct = sum(d["correct"] for d in rows)
    by_true = {}
    for digit in DIGITS:
        group = [d for d in rows if d["answer"] == digit]
        by_true[digit] = {"total": len(group), "correct": sum(d["correct"] for d in group),
                          "mean_gold_probability": mean(d["gold_probability"] for d in group)}
    gold_counts = [sum(row) for row in confusion]
    predicted_counts = [sum(row[i] for row in confusion) for i in range(4)]
    zero_nll = sum(d["nll"] is None for d in rows)
    return {"total": total, "correct": correct, "accuracy": correct / total,
            "nll": None if zero_nll else mean(d["nll"] for d in rows), "infinite_nll_count": zero_nll,
            "mean_option_mass": mean(d["valid_mass"] for d in rows),
            "mean_gold_probability": mean(d["gold_probability"] for d in rows),
            "tie_count": sum(d["tie"] for d in rows), "confusion": confusion,
            "gold_digit_counts": gold_counts, "predicted_digit_counts": predicted_counts,
            "gold_majority_digit_accuracy": max(gold_counts) / total,
            "most_chosen_digit_share": max(predicted_counts) / total, "by_true_digit": by_true,
            "gold_name_counts": dict(sorted(Counter(d["target_name"] for d in rows).items())),
            "predicted_name_counts": dict(sorted(Counter(d["predicted_name"] for d in rows).items())),
            "unrestricted_correct": sum(d["unrestricted_correct"] for d in rows),
            "unrestricted_digit_count": sum(d["unrestricted_digit"] is not None for d in rows)}


def summarize_panel(worlds, pairs):
    result = counts(worlds, pairs)
    result["tasks"] = {t: task_stats([w["decisions"][t] for w in worlds]) for t in TASKS}
    result["sampling_blocks"] = len({p["sampling_block_id"] for p in pairs})
    overall = task_stats([w["decisions"][t] for w in worlds for t in TASKS])
    for key in ("nll", "mean_option_mass", "tie_count", "infinite_nll_count"):
        result[key] = overall[key]
    result["items"] = overall["total"]
    result["pair_accuracy"] = result["pair_correct"] / result["pairs"]
    result["world_both_accuracy"] = result["world_both_correct"] / result["worlds"]
    result["lookup_accuracy"] = result["lookup_correct"] / result["lookup_total"]
    result["by_verb"] = {v: counts([w for w in worlds if w["verb"] == v], [p for p in pairs if p["verb"] == v])
                         for v in sorted({w["verb"] for w in worlds})}
    by_position = defaultdict(list)
    by_lookup = defaultdict(list)
    for w in worlds:
        d = w["decisions"]
        by_position[f"{d['actor']['answer']}->{d['patient']['answer']}"].append(w)
        lookup_target = d["lookup"]["target_name"]
        role = "actor" if lookup_target == w["actor"] else "patient" if lookup_target == w["patient"] else "distractor"
        by_lookup[role].append(d["lookup"])
    result["by_true_role_positions"] = {
        key: {"worlds": len(group), "world_both_correct": sum(w["world_both_correct"] for w in group),
              "same_person_errors": sum(w["same_person_error"] for w in group)}
        for key, group in sorted(by_position.items())}
    result["lookup_by_target_role"] = {
        role: {"total": len(by_lookup[role]), "correct": sum(d["correct"] for d in by_lookup[role]),
               "mean_gold_probability": mean(d["gold_probability"] for d in by_lookup[role])}
        for role in ("actor", "patient", "distractor")}
    result["reversal_diagnostic"] = {
        "pairs": len(pairs), "roles_reverse": sum(p["roles_reverse_with_evidence"] for p in pairs),
        "unchanged_role_predictions": sum(p["unchanged_role_predictions"] for p in pairs),
        "mean_signed_true_role_probability_change": {
            task: mean(p["signed_true_role_probability_change"][task] for p in pairs)
            for task in ("actor", "patient")},
    }
    return result


def score_rows(public, key, predictions, *, stage=None, pairs_per_panel=100):
    prompts = public_rows(public)
    truth = index_rows(key, "scoring key")
    blind = index_rows(predictions, "blind predictions")
    for name, rows in (("key", truth), ("predictions", blind)):
        if rows.keys() != prompts.keys():
            raise ValueError(f"{name} ID mismatch: {len(prompts.keys()-rows.keys())} missing; "
                             f"{len(rows.keys()-prompts.keys())} extra")
    grouped = defaultdict(dict)
    for identity in sorted(prompts):
        row = truth[identity]
        for field in ("panel", "base_pair_id", "pair_id"):
            if not isinstance(row.get(field), str) or not row[field]:
                raise ValueError(f"{identity}: missing {field}")
        if type(row.get("member")) is not int or row["member"] not in (0, 1):
            raise ValueError(f"{identity}: invalid pair member")
        d = score_item(row, blind[identity], prompts[identity]["prompt"])
        cluster = grouped[row["panel"], row["pair_id"], row["member"]]
        if d["task"] in cluster:
            raise ValueError(f"{identity}: duplicate task in world")
        cluster[d["task"]] = row, d
    worlds = [score_world(rows) for _, rows in sorted(grouped.items())]
    pair_worlds = defaultdict(list)
    for w in worlds:
        pair_worlds[w["panel"], w["pair_id"]].append(w)
    pairs = [score_pair(members) for _, members in sorted(pair_worlds.items())]
    panels = {}
    base_sets = {}
    for panel in sorted({p["panel"] for p in pairs}):
        subset = [p for p in pairs if p["panel"] == panel]
        base_sets[panel] = {p["base_pair_id"] for p in subset}
        if len(base_sets[panel]) != len(subset):
            raise ValueError(f"{panel}: more than one realization of the same base pair")
        panels[panel] = summarize_panel([w for w in worlds if w["panel"] == panel], subset)
    if stage is not None:
        if set(panels) != set(PANELS[stage]) or any(p["pairs"] != pairs_per_panel for p in panels.values()):
            raise ValueError(f"{stage}: expected {pairs_per_panel} pairs in each of {PANELS[stage]}")
        if len({frozenset(group) for group in base_sets.values()}) != 1:
            raise ValueError(f"{stage}: unpaired base populations across panels")
        by_base = {}
        for pair in pairs:
            signature = (pair["verb"], pair["sampling_block_id"], pair["gold_digits"])
            if by_base.setdefault(pair["base_pair_id"], signature) != signature:
                raise ValueError(f"{stage}: true positions, verb or sampling block differ across panels")
    # Choose one immutable example per failure type per panel. All remaining cases are in worlds/pairs.
    failures = []
    for panel in panels:
        failed = [p for p in pairs if p["panel"] == panel and (not p["pair_correct"] or not p["lookup_both_correct"])]
        failed.sort(key=lambda p: hashlib.sha256(p["base_pair_id"].encode()).digest())
        chosen = {}
        for p in failed:
            for reason, present in (("incorrect_relation_pair", not p["pair_correct"]),
                                    ("lookup_error", not p["lookup_both_correct"]),
                                    ("same_person_error", p["same_person_error"])):
                if present and reason not in chosen:
                    chosen[reason] = p["pair_id"]
        for pid in sorted(set(chosen.values())):
            failures.append({"panel": panel, "pair_id": pid, "reasons": [r for r in chosen if chosen[r] == pid],
                             "worlds": pair_worlds[panel, pid]})
    return {"panels": panels, "raw_item_count": len(truth), "worlds": len(worlds),
            "unique_sampling_blocks": len({p["sampling_block_id"] for p in pairs}),
            "pairs": len(pairs), "unique_base_pairs": len({p["base_pair_id"] for p in pairs})}, worlds, pairs, failures


def predict_blind(model, tokenizer, public, *, device="cuda"):
    """Read the next-token distribution for a public prompt without a scoring key."""
    import torch

    started = time.perf_counter()
    device = torch.device(device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.float().eval()
    prompts = public_rows(public)
    eos = tokenizer.token_to_id("<eos>")
    pad = tokenizer.token_to_id("<pad>")
    digit_ids = [tokenizer.encode(d, add_special_tokens=False).ids for d in DIGITS]
    if any(len(ids) != 1 for ids in digit_ids):
        raise ValueError("each digit option must have a single token")
    digit_ids = [ids[0] for ids in digit_ids]
    if (type(eos) is not int or type(pad) is not int or min(digit_ids + [eos, pad]) < 0
            or len(set(digit_ids + [eos, pad])) != 6):
        raise ValueError("four distinct digit IDs and distinct <eos>, <pad> IDs required")
    token_digit = dict(zip(digit_ids, DIGITS))
    context = model.cfg["context"]
    encoded = []
    for item, row in prompts.items():
        prompt = row["prompt"]
        if not prompt.endswith("="):
            raise ValueError(f"{item}: final '=' missing")
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        if not ids:
            raise ValueError(f"{item}: empty tokenized prompt")
        for digit, token in zip(DIGITS, digit_ids):
            if tokenizer.encode(prompt + digit, add_special_tokens=False).ids != ids + [token]:
                raise ValueError(f"{item}: prompt/digit boundary changes for option {digit}")
        sequence = [eos, *ids]
        if len(sequence) > context:
            raise ValueError(f"{item}: {len(sequence)} tokens including <eos> exceed model context {context}")
        encoded.append((item, sequence))
    encoded.sort(key=lambda row: (len(row[1]), row[0]))
    option_index = torch.tensor(digit_ids, dtype=torch.long, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    forward_started = time.perf_counter()
    predictions = []
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        for start in range(0, len(encoded), BATCH_SIZE):
            group = encoded[start:start+BATCH_SIZE]
            width = len(group[-1][1])
            tokens = torch.tensor([ids + [pad] * (width-len(ids)) for _, ids in group],
                                  dtype=torch.long, device=device)
            positions = torch.tensor([len(ids)-1 for _, ids in group], dtype=torch.long, device=device)
            logits = model(tokens)
            if logits.ndim != 3 or logits.shape[:2] != tokens.shape or logits.dtype != torch.float32:
                raise ValueError("expected float32 logits shaped [batch, prompt positions, vocabulary]")
            final = logits[torch.arange(len(group), device=device), positions]
            if not torch.isfinite(final).all().item():
                raise ValueError("non-finite next-token logits")
            # Perform probability arithmetic only after the model has produced its FP32 logits.
            full_log = torch.log_softmax(final.double(), dim=1)
            selected_log = full_log.index_select(1, option_index)
            mass_log = torch.logsumexp(selected_log, dim=1).clamp(max=0)
            conditional_log = torch.log_softmax(final.index_select(1, option_index).double(), dim=1)
            log_values = conditional_log.tolist()
            conditional = conditional_log.exp().tolist()
            raw = selected_log.exp().tolist()
            mass = mass_log.exp().tolist()
            unrestricted = final.argmax(dim=1).tolist()
            for i, (item, _) in enumerate(group):
                predictions.append({"id": item, "probs": dict(zip(DIGITS, conditional[i])),
                                    "log_probs": dict(zip(DIGITS, log_values[i])),
                                    "raw_option_probs": dict(zip(DIGITS, raw[i])), "valid_mass": mass[i],
                                    "unrestricted_id": unrestricted[i],
                                    "unrestricted_digit": token_digit.get(unrestricted[i])})
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ended = time.perf_counter()
    predictions.sort(key=lambda row: row["id"])
    return predictions, {
        "items": len(predictions), "batch_size": BATCH_SIZE, "sort": "token length ascending, then ID",
        "right_padding_id": pad, "prefix_eos_id": eos, "choice_token_ids": dict(zip(DIGITS, digit_ids)),
        "read_position": "final prompt token ending in '='", "digit_suffix_boundary_checked": True,
        "min_prompt_tokens": len(encoded[0][1]), "max_prompt_tokens": len(encoded[-1][1]),
        "context": context, "device": str(device), "torch_version": str(torch.__version__),
        "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "model_dtype": "float32", "probability_dtype": "float64",
        "matmul_precision": torch.get_float32_matmul_precision(), "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32, "autocast": False,
        "timing": {"tokenization_and_setup_seconds": forward_started-started,
                   "forward_and_probability_seconds": ended-forward_started, "prediction_seconds": ended-started},
    }


def frozen_metadata(checkpoint, public_path, folder):
    path = folder / "blind_metadata.json"
    blind_path = folder / "blind.jsonl.gz"
    if not path.is_file() or not blind_path.is_file():
        raise ValueError("missing committed blind probabilities or fingerprint manifest")
    record = json.loads(path.read_text(encoding="utf-8"))
    required = {"weights_sha256": file_sha256(checkpoint), "public_sha256": file_sha256(public_path),
                "blind_sha256": file_sha256(blind_path), "protocol": PROTOCOL,
                "evaluator_sha256": file_sha256(Path(__file__))}
    if any(record.get(k) != value for k, value in required.items()):
        raise ValueError("blind fingerprint mismatch for checkpoint, public inputs, evaluator or probabilities")
    return record


def freeze_predictions(checkpoint, public_path, folder, loader, *, device="cuda", tokenizer_path=None):
    """Publish the blind file and then its commit manifest. This function has no key argument."""
    started = time.perf_counter()
    if (folder / "blind_metadata.json").is_file():
        record = frozen_metadata(checkpoint, public_path, folder)
        if record["inference"]["device"] != str(device):
            raise ValueError("device differs from the committed blind run")
        if tokenizer_path is not None and record.get("tokenizer_sha256") != file_sha256(tokenizer_path):
            raise ValueError("blind tokenizer fingerprint mismatch")
        return record
    weights_hash = file_sha256(checkpoint)
    public_hash = file_sha256(public_path)
    tokenizer_hash = file_sha256(tokenizer_path) if tokenizer_path is not None else None
    evaluator_hash = file_sha256(Path(__file__))
    prompts = load_rows(public_path)
    load_started = time.perf_counter()
    model, tokenizer = loader(checkpoint, device=device)
    loaded = time.perf_counter()
    predictions, inference = predict_blind(model, tokenizer, prompts, device=device)
    if (weights_hash != file_sha256(checkpoint) or public_hash != file_sha256(public_path)
            or evaluator_hash != file_sha256(Path(__file__))
            or (tokenizer_path is not None and tokenizer_hash != file_sha256(tokenizer_path))):
        raise ValueError("an input fingerprint changed during blind inference")
    blind_path = folder / "blind.jsonl.gz"
    write_gzip(blind_path, predictions)
    record = {"protocol": PROTOCOL, "checkpoint": checkpoint.name, "public_inputs": public_path.name,
              "weights_sha256": weights_hash, "public_sha256": public_hash,
              "tokenizer_sha256": tokenizer_hash, "evaluator_sha256": evaluator_hash,
              "blind_sha256": file_sha256(blind_path), "inference": inference,
              "timing": {"model_load_seconds": loaded-load_started, "freeze_seconds": time.perf_counter()-started,
                         **inference["timing"]}}
    write_json(folder / "blind_metadata.json", record)
    return record


def score_frozen(stage, checkpoint, public_path, key_path, folder, *, pairs_per_panel=100):
    """Reopen verified blind probabilities before consulting the sealed key."""
    started = time.perf_counter()
    record = frozen_metadata(checkpoint, public_path, folder)
    public = load_rows(public_path)
    predictions = load_rows(folder / "blind.jsonl.gz")
    key_hash = file_sha256(key_path)
    key = load_rows(key_path)
    result, worlds, pairs, failures = score_rows(public, key, predictions, stage=stage, pairs_per_panel=pairs_per_panel)
    if (key_hash != file_sha256(key_path) or record["public_sha256"] != file_sha256(public_path)
            or record["blind_sha256"] != file_sha256(folder / "blind.jsonl.gz")):
        raise ValueError("a scoring input fingerprint changed during the join")
    write_gzip(folder / "worlds.jsonl.gz", worlds)
    write_gzip(folder / "pairs.jsonl.gz", pairs)
    with pending_file(folder / "failures.jsonl") as temp, temp.open("w", encoding="utf-8", newline="\n") as stream:
        write_lines(stream, failures)
    result.update({**record, "stage": stage, "run": checkpoint.stem, "key_sha256": key_hash,
                   "timing": {**record["timing"], "scoring_and_output_seconds": time.perf_counter()-started},
                   "artifact_sha256": {name: file_sha256(folder / name)
                                       for name in ("worlds.jsonl.gz", "pairs.jsonl.gz", "failures.jsonl")},
                   "definitions": {
                       "pair_correct": "Both true roles correct for both story members (four decisions).",
                       "world_both_correct": "Both true roles correct within one member.",
                       "lookup_correct": "Separate cast-index control; one decision per member.",
                       "same_person_errors": "Worlds assigning both distinct true roles to the same predicted name.",
                       "confusion": "Rows are true digits, columns are predicted digits, both ordered 0..3.",
                       "nll": "Mean negative natural log probability, conditional on the four digit options.",
                       "mean_option_mass": "Mean probability of any of the four digits in the full vocabulary.",
                       "tie_rule": "Lowest option digit; for the unrestricted vocabulary, lowest token ID.",
                       "failures": "First SHA-256(base_pair_id) example per panel and failure type, deduplicated.",
                   }})
    write_json(folder / "summary.json", result)
    return result


def run_checkpoint(stage, checkpoint, *, phase="both", device="cuda"):
    """Run the paired evaluation for one checkpoint. Relative checkpoint paths resolve against round two."""
    from round_common import ROOT, load_model

    if stage not in PANELS or phase not in ("blind", "score", "both"):
        raise ValueError("invalid evaluation stage or phase")
    checkpoint = (ROOT / Path(checkpoint)).resolve()
    public_path = ROOT / "Data" / f"{stage}_inputs.jsonl"
    folder = ROOT / "Experiments" / stage / checkpoint.stem
    if phase in ("blind", "both"):
        record = freeze_predictions(checkpoint, public_path, folder, load_model,
                                    device=device, tokenizer_path=ROOT / "Data" / "tokenizer.json")
        if phase == "blind":
            return record
    return score_frozen(stage, checkpoint, public_path, ROOT / "Data" / f"{stage}_key.jsonl", folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=tuple(PANELS))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--phase", choices=("blind", "score", "both"), default="both")
    args = parser.parse_args()
    result = run_checkpoint(args.stage, args.checkpoint, phase=args.phase)
    print(json.dumps({"stage": args.stage, "checkpoint": args.checkpoint.name, "phase": args.phase,
                      "blind_sha256": result["blind_sha256"],
                      "items": result["inference"]["items"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
