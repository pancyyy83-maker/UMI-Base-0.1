"""Score blind, closed-choice item predictions against the frozen structure panel key."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile


ATTRIBUTES = ("actor", "predicate", "patient", "polarity")
ROLES = ("actor", "patient")
SLOTS = ("e1", "e2")
FIELDS = ("answer",) + tuple(f"{slot}.{attr}" for slot in SLOTS for attr in ATTRIBUTES)
EMPTY_SLOT = dict.fromkeys(ATTRIBUTES, "none")
UNNAMED = {"none", "unknown"}
METADATA = ("world_id", "base_world_id", "pair_id", "pair_member", "quadrant", "phenomenon")
QUADRANTS = {"familiar_name_familiar_syntax", "new_name_familiar_syntax",
             "familiar_name_new_syntax", "new_name_new_syntax"}


def read_jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON line") from exc
            yield row


def index_rows(rows, name):
    result = {}
    for num, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError(f"{name} row {num}: missing string id")
        item_id = row["id"]
        if item_id in result:
            raise ValueError(f"{name}: duplicate item id {item_id}")
        result[item_id] = row
    if not result:
        raise ValueError(f"empty {name}")
    return result


def probability(value, name):
    if (not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value) or value < 0 or value > 1):
        raise ValueError(f"{name}: expected a finite probability, got {value!r}")
    return float(value)


def validate_event(value, context):
    if not isinstance(value, dict) or any(
        not isinstance(value.get(attr), str) or not value[attr] for attr in ATTRIBUTES
    ):
        raise ValueError(f"{context}: incomplete event")
    if value["polarity"] not in {"positive", "negative"}:
        raise ValueError(f"{context}: unsupported event polarity {value['polarity']!r}")
    return {attr: value[attr] for attr in ATTRIBUTES}


def execute_query(events, query):
    relevant = {e["polarity"] for e in events
                if all(e[attr] == query[attr] for attr in ("actor", "predicate", "patient"))}
    if len(relevant) != 1:
        return "unknown"
    return "yes" if query["polarity"] in relevant else "no"


def item_output(row, prediction, semantic_value):
    item_id = row["id"]
    options = row.get("choice_values")
    if not isinstance(options, dict) or not options:
        raise ValueError(f"{item_id}: missing choice_values")
    for digit, name in options.items():
        if (not isinstance(digit, str) or not digit.isascii() or not digit.isdecimal()
                or str(int(digit)) != digit or not isinstance(name, str) or not name):
            raise ValueError(f"{item_id}: invalid candidate {digit!r} -> {name!r}")
    if len(set(options.values())) != len(options):
        raise ValueError(f"{item_id}: repeated semantic value in choices")
    if row["field"] == "answer" and set(options.values()) != {"yes", "no", "unknown"}:
        raise ValueError(f"{item_id}: expected answer candidates yes, no and unknown")
    gold = row.get("label")
    if gold not in options:
        raise ValueError(f"{item_id}: unknown gold label {gold!r}")
    if row["field"] != "answer" and options[gold] != semantic_value:
        raise ValueError(f"{item_id}: gold structure field disagrees with gold_events")
    if prediction is None:
        oracle = row.get("oracle_label")
        if oracle not in options or options[oracle] != semantic_value:
            raise ValueError(f"{item_id}: stored oracle disagrees with semantic execution")
        numbers = {digit: float(digit == oracle) for digit in options}
        mass, unrestricted = 1.0, None
    else:
        choices = prediction.get("choices")
        probs = prediction.get("probs")
        if (not isinstance(choices, list) or any(not isinstance(c, str) for c in choices)
                or len(choices) != len(options) or set(choices) != set(options)
                or not isinstance(probs, list) or len(probs) != len(choices)):
            raise ValueError(f"{item_id}: predicted choices or probability shape differ from the key")
        numbers = {c: probability(p, f"{item_id}/{c}") for c, p in zip(choices, probs)}
        total = math.fsum(numbers.values())
        if not math.isclose(total, 1, abs_tol=1e-6, rel_tol=0):
            raise ValueError(f"{item_id}: choice probabilities sum to {total}")
        numbers = {c: p / total for c, p in numbers.items()}
        mass = probability(prediction.get("valid_mass"), f"{item_id}/valid_mass")
        unrestricted = prediction.get("unrestricted_id")
        if unrestricted is not None and (type(unrestricted) is not int or unrestricted < 0):
            raise ValueError(f"{item_id}: invalid unrestricted token id")
    winning = min(numbers, key=lambda digit: (-numbers[digit], int(digit)))
    probabilities = {options[c]: numbers[c] for c in sorted(options, key=int)}
    return {
        "gold": options[gold], "predicted": options[winning], "confidence": numbers[winning],
        "probabilities": probabilities, "valid_mass": mass, "unrestricted_id": unrestricted,
    }


def named_entities(slots):
    return {event[role] for event in slots for role in ROLES if event[role] not in UNNAMED}


def score_world(rows, predictions):
    sample = next(iter(rows.values()))
    world_id = sample["world_id"]
    if set(rows) != set(FIELDS):
        raise ValueError(f"{world_id}: expected fields {FIELDS}, received {tuple(sorted(rows))}")
    reference = rows["answer"]
    for name in METADATA + ("gold_events", "query"):
        if name not in reference or any(r.get(name) != reference[name] for r in rows.values()):
            raise ValueError(f"{world_id}: missing or inconsistent {name}")
    if reference["quadrant"] not in QUADRANTS:
        raise ValueError(f"{world_id}: unknown quadrant {reference['quadrant']!r}")
    for name in ("pair_id", "base_world_id", "phenomenon"):
        if not isinstance(reference[name], str) or not reference[name]:
            raise ValueError(f"{world_id}: empty or invalid {name}")
    if type(reference["pair_member"]) is not int or reference["pair_member"] not in (0, 1):
        raise ValueError(f"{world_id}: invalid pair member")
    if not isinstance(reference["gold_events"], list) or len(reference["gold_events"]) > len(SLOTS):
        raise ValueError(f"{world_id}: unsupported number of gold events")
    gold_events = [validate_event(e, world_id) for e in reference["gold_events"]]
    query = validate_event(reference["query"], world_id)
    gold_slots = gold_events + [EMPTY_SLOT] * (len(SLOTS) - len(gold_events))
    semantic = {f"{slot}.{attr}": e[attr] for slot, e in zip(SLOTS, gold_slots) for attr in ATTRIBUTES}
    semantic["answer"] = execute_query(gold_events, query) if predictions is None else None
    outputs = {}
    for field in FIELDS:
        row = rows[field]
        pred = predictions[row["id"]] if predictions is not None else None
        outputs[field] = item_output(row, pred, semantic[field])
    predicted_slots = [
        {attr: outputs[f"{slot}.{attr}"]["predicted"] for attr in ATTRIBUTES} for slot in SLOTS
    ]
    gold_names, pred_names = named_entities(gold_events), named_entities(predicted_slots)
    role_terms = [(true[role], pred[role]) for true, pred in zip(gold_events, predicted_slots)
                  for role in ROLES]
    known = [(a, b) for a, b in role_terms if a not in UNNAMED]
    ans = outputs["answer"]
    answers = ans["probabilities"]
    p_gold = answers[ans["gold"]]
    world = {attr: reference[attr] for attr in METADATA}
    world.update({
        "gold_events": gold_events, "predicted_slots": predicted_slots, "query": query,
        "gold_answer": ans["gold"], "predicted_answer": ans["predicted"],
        "answer_probabilities": answers, "answer_confidence": ans["confidence"],
        "answer_valid_mass": ans["valid_mass"], "unrestricted_answer_token_id": ans["unrestricted_id"],
        "field_valid_masses": {field: obj["valid_mass"] for field, obj in outputs.items()},
        "gold_entities": sorted(gold_names), "predicted_entities": sorted(pred_names),
        "entity_tp": len(pred_names & gold_names), "entity_fp": len(pred_names - gold_names),
        "entity_fn": len(gold_names - pred_names),
        "roles_all_correct": sum(a == b for a, b in role_terms), "roles_all_total": len(role_terms),
        "roles_known_correct": sum(a == b for a, b in known), "roles_known_total": len(known),
        "structure_correct": predicted_slots == gold_slots,
        "answer_correct": ans["gold"] == ans["predicted"],
        "answer_nll": -math.log(p_gold) if p_gold > 0 else None,
        "answer_brier": math.fsum((p - (value == ans["gold"])) ** 2 for value, p in answers.items()),
        "text": reference.get("text"),
    })
    return world


def attach_pairs(worlds):
    pairs = defaultdict(list)
    for w in worlds:
        pairs[(w["quadrant"], w["pair_id"])].append(w)
    for pair, members in pairs.items():
        if (len(members) != 2 or {w["pair_member"] for w in members} != {0, 1}
                or len({w["base_world_id"] for w in members}) != 2
                or len({w["phenomenon"] for w in members}) != 1):
            raise ValueError(f"{pair}: expected both distinct counterfactual members of one phenomenon")
        correct = all(w["answer_correct"] for w in members)
        for w in members:
            w["pair_both_correct"] = correct


def fraction(a, b):
    return a / b if b else None


def accuracy(correct, total):
    return {"correct": correct, "total": total, "accuracy": fraction(correct, total)}


def answer_confusion(worlds):
    table = defaultdict(Counter)
    for w in worlds:
        table[w["gold_answer"]][w["predicted_answer"]] += 1
    return {k: dict(sorted(v.items())) for k, v in sorted(table.items())}


def summarize(worlds):
    n = len(worlds)
    tp, fp, fn = [sum(w[f"entity_{tag}"] for w in worlds) for tag in ("tp", "fp", "fn")]
    pairs = {(w["quadrant"], w["pair_id"]): w["pair_both_correct"] for w in worlds}
    bins = [[] for _ in range(10)]
    for w in worlds:
        bins[min(9, int(10 * w["answer_confidence"]))].append(w)
    reliability, ece = [], 0.0
    for b, group in enumerate(bins):
        count = len(group)
        right = sum(w["answer_correct"] for w in group)
        conf = fraction(math.fsum(w["answer_confidence"] for w in group), count)
        acc = fraction(right, count)
        if count:
            ece += count * abs(acc - conf) / n
        reliability.append({"lower": b / 10, "upper": (b + 1) / 10, "count": count,
                            "correct": right, "accuracy": acc, "mean_confidence": conf})
    zero_gold = sum(w["answer_nll"] is None for w in worlds)
    ans = accuracy(sum(w["answer_correct"] for w in worlds), n)
    ans.update({
        "nll": None if zero_gold else math.fsum(w["answer_nll"] for w in worlds) / n,
        "zero_gold_probability_count": zero_gold,
        "brier": math.fsum(w["answer_brier"] for w in worlds) / n, "ece": ece,
        "mean_confidence": math.fsum(w["answer_confidence"] for w in worlds) / n,
        "mean_valid_mass": math.fsum(w["answer_valid_mass"] for w in worlds) / n,
        "reliability": reliability, "confusion": answer_confusion(worlds),
    })
    summary = {
        "worlds": n, "base_worlds": len({w["base_world_id"] for w in worlds}),
        "item_rows": n * len(FIELDS), "base_pairs": len({w["pair_id"] for w in worlds}),
        "entities": {"tp": tp, "fp": fp, "fn": fn, "precision": fraction(tp, tp + fp),
                     "recall": fraction(tp, tp + fn), "micro_f1": fraction(2 * tp, 2 * tp + fp + fn)},
        "structure": accuracy(sum(w["structure_correct"] for w in worlds), n),
        "pair_both": accuracy(sum(pairs.values()), len(pairs)), "answer": ans,
    }
    for metric in ("roles_all", "roles_known"):
        summary[metric] = accuracy(sum(w[f"{metric}_correct"] for w in worlds),
                                   sum(w[f"{metric}_total"] for w in worlds))
    return summary


def summarize_by(worlds, key):
    groups = defaultdict(list)
    for w in worlds:
        groups[w[key]].append(w)
    return {label: summarize(group) for label, group in sorted(groups.items())}


def field_confusion(worlds):
    counts = {f: defaultdict(Counter) for f in FIELDS}
    for w in worlds:
        counts["answer"][w["gold_answer"]][w["predicted_answer"]] += 1
        for i, (slot, prediction) in enumerate(zip(SLOTS, w["predicted_slots"])):
            gold = w["gold_events"][i] if i < len(w["gold_events"]) else EMPTY_SLOT
            for attr in ATTRIBUTES:
                counts[f"{slot}.{attr}"][gold[attr]][prediction[attr]] += 1
    return {field: {g: dict(sorted(row.items())) for g, row in sorted(matrix.items())}
            for field, matrix in counts.items()}


def example_failures(worlds):
    selected = {}
    for w in sorted(worlds, key=lambda obj: hashlib.sha256(str(obj["world_id"]).encode()).digest()):
        failures = {"wrong_answer": not w["answer_correct"],
                    "wrong_structure": not w["structure_correct"],
                    "right_answer_wrong_structure": w["answer_correct"] and not w["structure_correct"],
                    "wrong_role": w["roles_all_correct"] < w["roles_all_total"],
                    "entity_set_error": bool(w["entity_fp"] or w["entity_fn"]),
                    "pair_failed": not w["pair_both_correct"]}
        for reason, failed in failures.items():
            if failed:
                selected.setdefault((w["quadrant"], w["phenomenon"], reason), w)
    reasons = defaultdict(list)
    samples = {}
    for (_, _, reason), w in selected.items():
        reasons[w["world_id"]].append(reason)
        samples[w["world_id"]] = w
    return [dict(samples[key], selected_for=sorted(reasons[key])) for key in sorted(samples)]


def score_panel(key_rows, prediction_rows):
    """Return summary, per-world records, fixed-rule example failures and field confusion."""
    keys = index_rows(key_rows, "key")
    predictions = None
    if prediction_rows is not None:
        predictions = index_rows(prediction_rows, "predictions")
        missing = keys.keys() - predictions.keys()
        extra = predictions.keys() - keys.keys()
        if missing or extra:
            raise ValueError(f"item ID mismatch: {len(missing)} missing {sorted(missing)[:3]}, "
                             f"{len(extra)} extra {sorted(extra)[:3]}")
    grouped = defaultdict(dict)
    for row in keys.values():
        field = row.get("field")
        world_id = row.get("world_id")
        if not isinstance(world_id, str) or not world_id or field not in FIELDS:
            raise ValueError(f"{row['id']}: invalid world or field")
        if field in grouped[world_id]:
            raise ValueError(f"{world_id}: duplicate {field}")
        grouped[world_id][field] = row
    worlds = [score_world(grouped[wid], predictions) for wid in sorted(grouped)]
    attach_pairs(worlds)
    quadrants = defaultdict(list)
    for w in worlds:
        quadrants[w["quadrant"]].append(w)
    summary = {
        "schema": "umi-structure-scores-v1",
        "mode": "semantic_oracle" if predictions is None else "blind_predictions",
        "definitions": {
            "entities": "Micro TP/FP/FN over each world's union of predicted or gold actor/patient names, including predicted names in absent slots. Excludes none and unknown.",
            "roles": "Actor and patient of existing gold events in narrative order. roles_known excludes gold none/unknown. roles_all counts them.",
            "structure": "Exact equality on both ordered slots and all four fields, including every absent-slot sentinel.",
            "pair_both": "Both end answers correct for the two members sharing quadrant and pair_id. Each quadrant realization counts once.",
            "answer": "Natural-log NLL and summed multiclass Brier over normalized legal-choice probabilities. Zero gold probability makes NLL infinite, encoded as null with its count.",
            "ece": "Top-choice confidence, ten equal-width bins, left closed; the last bin includes 1. Empty-bin means are null.",
            "tie_break": "Smallest numerical choice digit among equal probabilities.",
            "failures": "For each quadrant, phenomenon and listed error type, choose lowest SHA-256 of world_id. A chosen world can cover several conditions.",
        },
        "all": summarize(worlds),
        "by_quadrant": {q: summarize(g) for q, g in sorted(quadrants.items())},
        "by_phenomenon": summarize_by(worlds, "phenomenon"),
        "by_quadrant_phenomenon": {q: summarize_by(g, "phenomenon") for q, g in sorted(quadrants.items())},
    }
    return summary, worlds, example_failures(worlds), field_confusion(worlds)


def write_jsonl(rows, stream):
    for row in rows:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def write_outputs(out, summary, worlds, failures, confusion):
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".scoring-", dir=out) as folder:
        stage = Path(folder)
        for filename, data in (("summary.json", summary), ("confusion.json", confusion)):
            (stage / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
                                         + "\n", encoding="utf-8")
        with (stage / "failures.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            write_jsonl(failures, stream)
        with (stage / "worlds.jsonl.gz").open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8", newline="\n") as stream:
                    write_jsonl(worlds, stream)
        for filename in ("worlds.jsonl.gz", "failures.jsonl", "confusion.json", "summary.json"):
            os.replace(stage / filename, out / filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pred", type=Path, help="blind JSONL or gzipped JSONL predictions")
    source.add_argument("--oracle", action="store_true", help="score semantic execution independently")
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scores = score_panel(read_jsonl(args.key), None if args.oracle else read_jsonl(args.pred))
    write_outputs(args.out, *scores)
    print(f"{scores[0]['mode']}: {scores[0]['all']['worlds']} worlds scored in {args.out}")


if __name__ == "__main__":
    main()
