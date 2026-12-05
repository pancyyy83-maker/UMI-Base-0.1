"""Read-only CPU diagnostic for the lookup branch. Use --self-test for synthetic inputs."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

DIGITS = tuple("0123")
TASKS = ("actor", "patient", "lookup")
GROUPS = ("natural", "control_other", "actor", "patient", "lookup")
NAME = r"[A-Za-z]+(?: [A-Za-z]+)*"


def symbol_from_text(prompt):
    """Decode punctuation-delimited names and displayed digits using only the public string."""
    lines = prompt.splitlines()
    if len(lines) != 3:
        raise ValueError("expected cast, story and question lines")
    legend = re.fullmatch(r"Cast: (.+)\.", lines[0])
    if not legend or not lines[1].startswith("Story: "):
        raise ValueError("missing cast or story delimiter")
    cast = {}
    for entry in legend.group(1).split(", "):
        match = re.fullmatch(rf"([0-3]) ({NAME})", entry)
        if not match or match[2] in cast or match[1] in cast.values():
            raise ValueError("ambiguous cast name or digit")
        cast[match[2]] = match[1]
    if set(cast.values()) != set(DIGITS):
        raise ValueError("incomplete cast")
    lookup = re.fullmatch(rf"Number of ({NAME})\? 0-3 cast=", lines[2])
    if lookup:
        task, name = "lookup", lookup[1]
    else:
        question = re.fullmatch(r"First (actor|patient)\? 0-3 cast=", lines[2])
        statement = re.fullmatch(rf"Story: ({NAME}) (?:helped|called|followed) ({NAME})\.", lines[1])
        if not question or not statement:
            raise ValueError("outside the registered active-role control grammar")
        task = question[1]
        name = statement[1 if task == "actor" else 2]
    if name not in cast:
        raise ValueError("exact name absent from cast")
    return task, name, cast[name]


def blind_bytes(public):
    """Immutable decision bytes, canonical by opaque ID, computed before opening a key."""
    seen, predictions = set(), []
    for row in public:
        if set(row) != {"id", "prompt"} or not isinstance(row["id"], str) or not row["id"] or row["id"] in seen:
            raise ValueError("invalid, duplicated or non-public input")
        seen.add(row["id"])
        try:
            task, name, digit = symbol_from_text(row["prompt"])
            decision = {"task": task, "name": name, "digit": digit}
        except ValueError as error:
            decision = {"task": None, "name": None, "digit": None, "parse_error": str(error)}
        predictions.append({"id": row["id"], **decision})
    if not predictions:
        raise ValueError("empty public input")
    return b"".join((json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                    for item in sorted(predictions, key=lambda p: p["id"]))


def digit_counts(counts):
    return {d: counts[d] for d in DIGITS}


def score_symbols(blob, key):
    predictions = {r["id"]: r for r in map(json.loads, blob.splitlines())}
    gold = {r["id"]: r for r in key}
    if len(gold) != len(key) or gold.keys() != predictions.keys():
        raise ValueError("symbolic predictions and labels are not one-to-one")
    out = {}
    for task in TASKS:
        rows = [row for row in key if row["task"] == task]
        confusion = {d: Counter() for d in DIGITS}
        errors, correct, parsed = [], 0, 0
        for row in rows:
            p = predictions[row["id"]]
            digit = row["answer"]
            if digit not in DIGITS:
                raise ValueError(f"invalid supervised digit at {row['id']}")
            interpreted = p["task"] == task and p["digit"] is not None
            parsed += interpreted
            ok = interpreted and p["digit"] == digit
            correct += ok
            confusion[digit][p["digit"] if interpreted else "unparsed"] += 1
            if not ok and len(errors) < 5:
                errors.append({"id": row["id"], "label": digit, "prediction": p})
        out[task] = {"correct": correct, "total": len(rows), "parsed": parsed,
                     "accuracy": correct / len(rows) if rows else None,
                     "gold_digit_counts": {d: sum(confusion[d].values()) for d in DIGITS},
                     "confusion_gold_to_predicted": {d: dict(confusion[d]) for d in DIGITS}, "examples": errors}
    if sum(section["total"] for section in out.values()) != len(key):
        raise ValueError("unexpected task in labeled controls")
    return {"blind_predictions_sha256": hashlib.sha256(blob).hexdigest(), "items": len(key), "by_task": out}


class Checks:
    """Keep discrepancies countable even if one item fails multiple independent checks."""

    def __init__(self):
        self.counts = Counter()
        self.examples = {}

    def check(self, valid, category, where):
        if not valid:
            self.counts[category] += 1
            examples = self.examples.setdefault(category, [])
            if len(examples) < 3:
                examples.append(str(where))

    def report(self):
        return {"all_passed": not self.counts, "discrepancies_by_check": dict(self.counts),
                "first_examples_by_check": self.examples}


def boundary_audit(tok, public, context, gold=None):
    options = {d: tok.encode(d, add_special_tokens=False).ids for d in DIGITS}
    if any(len(ids) != 1 for ids in options.values()) or len({ids[0] for ids in options.values()}) != 4:
        raise ValueError("options do not provide four distinct single-token digits")
    checks, bad_by_digit = Checks(), Counter()
    lengths, full_lengths, labels = [], [], {}
    for row in public:
        prompt, item = row["prompt"], row["id"]
        prefix = tok.encode(prompt, add_special_tokens=False).ids
        lengths.append(1 + len(prefix))  # EOS, then the complete public prompt through '='.
        checks.check(bool(prefix) and prompt.endswith("="), "final_equals", item)
        for digit in DIGITS:
            ok = tok.encode(prompt + digit, add_special_tokens=False).ids == prefix + options[digit]
            bad_by_digit[digit] += int(not ok)
            checks.check(ok, "digit_suffix_boundary", f"{item}/{digit}")
        if gold is not None:
            digit = gold[item]
            all_tokens = tok.encode(prompt + digit + "\n", add_special_tokens=False).ids
            label = len(prefix)
            checks.check(all_tokens[:label+1] == prefix + options[digit], "full_target_and_newline_boundary", item)
            labels[item] = (label, options[digit][0], prefix[-1] if prefix else None)
            full_lengths.append(len(all_tokens)+1)  # Target EOS at the end, preceding EOS is an input.
    result = {"items": len(public), "checked_option_boundaries": len(public)*4,
              "digit_token_ids": {d: ids[0] for d, ids in options.items()},
              "failed_boundaries_by_digit": digit_counts(bad_by_digit), "context_limit": context,
              "prompt_tokens_with_eos_min_max": [min(lengths), max(lengths)],
              "prompts_exceeding_context": sum(n > context for n in lengths), **checks.report()}
    if full_lengths:
        result.update(complete_training_target_tokens_min_max=[min(full_lengths), max(full_lengths)],
                      complete_training_records_exceeding_context=sum(n > context for n in full_lengths))
    return result, labels


def objective_shares(raw, weight, lookup_only=False):
    weighted = dict(raw)
    for task in (("lookup",) if lookup_only else ("actor", "patient")):
        weighted[task] *= weight
    total, denominator = sum(raw.values()), sum(weighted.values())
    return {"raw": dict(raw), "raw_fraction": {k: v / total for k, v in raw.items()},
            "weighted": weighted, "weighted_fraction": {k: v / denominator for k, v in weighted.items()},
            "all_targets": total, "weighted_denominator": denominator,
            "controlled_targets": total-raw["natural"], "controlled_fraction": 1-raw["natural"]/total,
            "weighted_controlled_fraction": 1-weighted["natural"]/denominator}


def expected_loss(row, weight, lookup_only=False):
    tokens = row["tokens"]
    digit_class = "lookup" if lookup_only else "role"
    n = row[digit_class + "_digits"]
    excess = (weight-1)*n
    return (tokens*row["token_nll"] + excess*row[digit_class+"_digit_nll"]) / (tokens+excess)


def structure_tally():
    return {"presented": Counter(), "answer_digits": {t: Counter() for t in TASKS},
            "reset_before_answer": Counter(), "answer_immediately_after_eos": Counter(),
            "retained_prompt_tokens": {t: Counter() for t in TASKS}, "targets": Counter(),
            "padding": 0, "missing_targets": 0, "extra_targets": 0, "examples": {}, "checks": Checks()}


def inspect_batch(sampler, selection, cut, batch, stats, raw, labels, eos, pad, tally, step):
    """Walk real training tensors and compare every target and answer mark with its original record."""
    import numpy as np

    x, y, marks = (tensor.numpy() for tensor in batch)
    checks = tally["checks"]
    expected_marks = np.zeros_like(marks)
    row_index = expected_tokens = 0
    targeted = Counter()
    for j, index in enumerate(selection.record_ids):
        record, item = sampler.records[index], raw[index]
        task, digit = item["task"], item["answer"]
        label, expected_id, previous = labels[record.id]
        checks.check(record.id == item["id"] and record.task == task and record.label_index == label,
                     "record_index_and_answer_offset", record.id)
        split = selection.cuts.get(j) if cut else None
        ranges = [(0, split), (split, len(record.tokens))] if split else [(0, len(record.tokens))]
        tally["presented"][task] += 1
        tally["answer_digits"][task][digit] += 1
        targeted[task] += 1
        if split:
            tally["reset_before_answer"][task] += 1
        for left, right in ranges:
            target = record.tokens[left:right]
            size = len(target)
            expected_tokens += size
            checks.check(np.array_equal(y[row_index, :size], target), "controlled_target_conservation", record.id)
            checks.check(x[row_index, 0] == eos and np.array_equal(x[row_index, 1:size], target[:-1]),
                         "causal_shift_and_eos", record.id)
            if left <= label < right:
                pos = label-left
                mark = 2 if task == "lookup" else 1
                expected_marks[row_index, pos] = mark
                checks.check(y[row_index, pos] == expected_id and marks[row_index, pos] == mark,
                             "answer_token_or_loss_mark", record.id)
                checks.check(x[row_index, pos] == (eos if pos == 0 else previous), "input_at_answer_position", record.id)
                tally["answer_immediately_after_eos"][task] += int(pos == 0)
                tally["retained_prompt_tokens"][task][pos] += 1
                state = "reset_at_answer" if pos == 0 else "reset" if split else "full"
                tally["examples"].setdefault(f"{task}/{state}", {
                    "step": step, "id": record.id, "answer": digit, "answer_token": int(y[row_index, pos]),
                    "input_at_answer": int(x[row_index, pos]), "mark": int(marks[row_index, pos]),
                    "original_label_index": label, "segment_label_index": pos})
            row_index += 1
    natural = 0
    for offset in selection.natural_offsets:
        size = sampler.cfg["natural_length"]
        source = sampler.natural[offset:offset+size+1]
        checks.check(np.array_equal(x[row_index, :size], source[:-1]) and np.array_equal(y[row_index, :size], source[1:]),
                     "natural_input_target_window", f"{step}/{offset}")
        natural += size
        row_index += 1
    nonpad = y != -100
    got = int(nonpad.sum())
    tally["padding"] += int((~nonpad).sum())
    tally["missing_targets"] += max(0, expected_tokens+natural-got)
    tally["extra_targets"] += max(0, got-expected_tokens-natural)
    checks.check(row_index == len(y) and got == expected_tokens+natural == stats["tokens"],
                 "all_supervised_targets_preserved", step)
    checks.check(np.array_equal(marks, expected_marks), "all_and_only_answer_positions_marked", step)
    checks.check((x[~nonpad] == pad).all(), "right_padding", step)
    checks.check(int((marks == 1).sum()) == stats["role_digits"] and int((marks == 2).sum()) == stats["lookup_digits"]
                 and natural == stats["natural_tokens"], "loss_mark_counts", step)
    groups = {"natural": natural, "control_other": expected_tokens-sum(targeted.values()),
              **{t: targeted[t] for t in TASKS}}
    tally["targets"].update(groups)
    return groups


def displayed_tally(tally):
    return {"answers_presented": {t: tally["presented"][t] for t in TASKS},
            "answer_digit_frequencies": {t: digit_counts(tally["answer_digits"][t]) for t in TASKS},
            "prefix_resets_before_answer": {t: tally["reset_before_answer"][t] for t in TASKS},
            "answers_immediately_after_reset_eos": {t: tally["answer_immediately_after_eos"][t] for t in TASKS},
            "retained_prompt_token_histogram_at_answer": {t: dict(sorted(tally["retained_prompt_tokens"][t].items()))
                                                         for t in TASKS},
            "discarded_supervised_targets": tally["missing_targets"], "extra_supervised_targets": tally["extra_targets"],
            "ignored_padding_positions": tally["padding"], "observed_position_examples": tally["examples"],
            "supervised_target_checks": tally["checks"].report()}


def audit_seed(root, cfg, raw, records, labels, tok, seed, *, lookup_only=False):
    from batches import Sampler
    from round_common import read_json, read_rows, sha

    recipes = ["lookup-only"] if lookup_only else cfg["recipe_priority"]
    steps = 512 if lookup_only else cfg["steps"]
    sampler = Sampler(records, cfg, seed, lookup_only=lookup_only)
    eos, pad = tok.token_to_id("<eos>"), tok.token_to_id("<pad>")
    states = {}
    for recipe in recipes:
        tag = f"gpt-{recipe}-s{seed}"
        summary_path = root/"Experiments/runs"/tag/"summary.json"
        log_path = root/"Logs"/f"{tag}.jsonl"
        run, log = read_json(summary_path), read_rows(log_path)
        if run["id"] != tag or run["steps"] != steps or len(log) != steps:
            raise ValueError(f"incomplete optimizer history: {tag}")
        states[recipe] = {"tag": tag, "run": run, "log": log, "weight": 32 if lookup_only or recipe.endswith("w32") else 1,
                          "checks": Checks(), "max_abs_loss_error": 0.0, "step_fractions": Counter(),
                          "summary_sha256": sha(summary_path), "log_sha256": sha(log_path),
                          "schedule": hashlib.sha256(), "targets": hashlib.sha256()}
    modes = {recipe.startswith("cut-") for recipe in recipes}
    tallies = {cut: structure_tally() for cut in sorted(modes)}
    for index in range(steps):
        selected = sampler.select(index)
        for cut, tally in tallies.items():
            batch, stats = sampler.build(selected, cut, eos, pad)
            groups = inspect_batch(sampler, selected, cut, batch, stats, raw, labels, eos, pad, tally, index+1)
            for recipe, state in states.items():
                if recipe.startswith("cut-") != cut:
                    continue
                log = state["log"][index]
                check = state["checks"].check
                check(log["step"] == index+1, "optimizer_step_order", index+1)
                for field in ("tokens", "natural_tokens", "role_digits", "lookup_digits", "reset_records",
                              "reset_roles", "schedule_hash", "target_hash"):
                    check(log[field] == stats[field], "logged_"+field, index+1)
                weight = state["weight"]
                reconstructed = expected_loss(log, weight, lookup_only)
                state["max_abs_loss_error"] = max(state["max_abs_loss_error"], abs(reconstructed-log["loss"]))
                check(math.isclose(reconstructed, log["loss"], rel_tol=2e-5, abs_tol=1e-7),
                      "normalized_loss_matches_logged_objective", index+1)
                state["step_fractions"].update(objective_shares(groups, weight, lookup_only)["weighted_fraction"])
                state["schedule"].update(stats["schedule_hash"].encode("ascii"))
                state["targets"].update(stats["target_hash"].encode("ascii"))
    report = {}
    for recipe, state in states.items():
        cut = recipe.startswith("cut-")
        tally = tallies[cut]
        counts, run, check = tally["targets"], state["run"], state["checks"].check
        weights = objective_shares(counts, state["weight"], lookup_only)
        actual = {"targets": sum(counts.values()), "natural_targets": counts["natural"],
                  "role_digits": counts["actor"]+counts["patient"], "lookup_digits": counts["lookup"],
                  "reset_records": sum(tally["reset_before_answer"].values()),
                  "reset_roles": sum(tally["reset_before_answer"][t] for t in ("actor", "patient")),
                  "schedule_hash": state["schedule"].hexdigest(), "target_hash": state["targets"].hexdigest()}
        for field, value in actual.items():
            check(run[field] == value, "receipt_"+field, state["tag"])
        weights["mean_per_update_weighted_fraction"] = {g: state["step_fractions"][g]/steps for g in GROUPS}
        panel_path = root/"Experiments/gate"/state["tag"]/"summary.json"
        gate = read_json(panel_path)
        p = gate["panels"]["gate"]
        check(gate["weights_sha256"] == run["weights_sha256"], "gate_weight_identity", state["tag"])
        check(gate["blind_sha256"] == sha(panel_path.parent/"blind.jsonl.gz"), "gate_sealed_predictions", state["tag"])
        check(gate["key_sha256"] == sha(root/"Data/gate_key.jsonl") and
              gate["public_sha256"] == sha(root/"Data/gate_inputs.jsonl"), "gate_identity", state["tag"])
        report[recipe] = {"run": state["tag"], "seed": seed, "steps": steps, "cut": cut,
                          "boosted_tasks": ["lookup"] if lookup_only else ["actor", "patient"],
                          "digit_weight": state["weight"], "target_accounting": weights,
                          "position_replay": displayed_tally(tally), "replayed_totals": actual,
                          "max_absolute_logged_objective_error": state["max_abs_loss_error"],
                          "optimizer_record_checks": state["checks"].report(),
                          "model_gate": {k: p[k] for k in ("actor_correct", "actor_total", "patient_correct", "patient_total",
                                                            "lookup_correct", "lookup_total", "pair_correct", "pairs")},
                          "model_gate_lookup_digits": {k: p["tasks"]["lookup"][k] for k in
                                                      ("gold_digit_counts", "predicted_digit_counts", "confusion",
                                                       "nll", "mean_option_mass")},
                          "provenance": {"training_log_sha256": state["log_sha256"],
                                         "training_receipt_sha256": state["summary_sha256"],
                                         "gate_score_sha256": sha(panel_path), "gate_blind_sha256": gate["blind_sha256"],
                                         "weights_sha256_from_receipt": run["weights_sha256"]}}
    return report


def run_audit():
    from round_common import ROOT, read_json, read_rows, sha, tokenizer, write_json

    decision_path = ROOT/"Experiments/gate-decision.json"
    if not decision_path.is_file() or read_json(decision_path).get("lookup_diagnostic") is not True:
        raise RuntimeError("The recorded gate decision must explicitly activate lookup_diagnostic.")
    started, cpu_started = time.perf_counter(), time.process_time()
    from batches import encode_records
    import psutil
    import torch

    torch.set_num_threads(1)
    cfg = read_json(ROOT/"configs/round2.json")
    gate_public = read_rows(ROOT/"Data/gate_inputs.jsonl")
    gate_prediction = blind_bytes(gate_public)
    gate_commit = hashlib.sha256(gate_prediction).hexdigest()
    # Only now may the CPU diagnostic open the gate key, its seal, or any scored model record.
    gate_key = read_rows(ROOT/"Data/gate_key.jsonl")
    gate_symbol = score_symbols(gate_prediction, gate_key)
    if gate_commit != gate_symbol["blind_predictions_sha256"]:
        raise ValueError("gate symbolic decisions changed at scoring time")
    training = read_rows(ROOT/"Data/train.jsonl")
    training_public = [{"id": r["id"], "prompt": r["prompt"]} for r in training]
    training_symbol = score_symbols(blind_bytes(training_public), training)
    tok = tokenizer()
    gate_boundaries, _ = boundary_audit(tok, gate_public, cfg["context"])
    training_boundaries, labels = boundary_audit(tok, training_public, cfg["context"],
                                                {r["id"]: r["answer"] for r in training})
    if not training_boundaries["all_passed"]:
        raise ValueError(f"cannot recreate the trainer's answer contract: {training_boundaries}")
    records = encode_records(ROOT/"Data/train.jsonl", tok)
    seal_path = ROOT/"Experiments/freeze.json"
    frozen = read_json(seal_path)["files"]
    dependencies = ("configs/round2.json", "Experiments/protocol.md", "Data/tokenizer.json", "Data/natural_train.bin",
                    "Data/train.jsonl", "Data/gate_inputs.jsonl", "Data/gate_key.jsonl",
                    "src/batches.py", "src/train_binding.py", "src/binding_eval.py")
    fingerprints = {name: sha(ROOT/name) for name in dependencies}
    if any(frozen.get(name) != digest for name, digest in fingerprints.items()):
        raise ValueError("a source, input or scoring key differs from its training-time seal")
    primary = {}
    for seed in cfg["seeds"]:
        primary[str(seed)] = audit_seed(ROOT, cfg, training, records, labels, tok, seed)
        print(f"Replayed seed {seed}.", flush=True)
    isolated = audit_seed(ROOT, cfg, training, records, labels, tok, 17, lookup_only=True)["lookup-only"]
    gate_prediction_rows = [json.loads(line) for line in gate_prediction.splitlines()]
    all_runs = [r for group in primary.values() for r in group.values()]+[isolated]
    errors = [r["run"] for r in all_runs if not (r["optimizer_record_checks"]["all_passed"]
                                                   and r["position_replay"]["supervised_target_checks"]["all_passed"])]
    from datetime import datetime, timezone

    result = {
        "schema": "round2-lookup-interface-audit-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "trigger": {"lookup_diagnostic": True, "decision_sha256": sha(decision_path), "freeze_sha256": sha(seal_path)},
        "provenance": {"cpu_diagnostic_sha256": sha(Path(__file__)), "checked_against_frozen_sha256": fingerprints},
        "scope": {"training_runs_audited": len(all_runs), "primary_runs": len(all_runs)-1,
                  "isolated_lookup_control_runs": 1, "seeds": cfg["seeds"],
                  "sources_of_model_decisions": "Previously committed FP32 gate predictions and scores."},
        "text_symbolic_ceiling": {
            "method": "Read the four numbered names between delimiters. Match the complete lookup name to its printed digit.",
            "role_control": "For active-role controls, parse the two names around helped/called/followed and map to the printed digit.",
            "scope": "Deterministic reference for these prompt formats. Model measurements are recorded separately in model_gate.",
            "training": training_symbol, "gate": gate_symbol, "gate_blind_decisions": gate_prediction_rows,
        },
        "token_boundaries": {"training": training_boundaries, "gate_public": gate_boundaries,
                             "inference_prefix": "prepend one EOS and read final prompt token ending with '='"},
        "objective_formulas": {
            "groups": "N = natural + control_other + actor + patient + lookup, all non-padding next-token targets.",
            "primary": "R=actor+patient; D=N+(w-1)*R; L=(N*token_NLL+(w-1)*R*role_digit_NLL)/D.",
            "lookup_only": "Q=lookup; D=N+31*Q; L=(N*token_NLL+31*Q*lookup_digit_NLL)/D. No natural or role items are sampled.",
            "weighted_fraction": "Sum of group weights divided by all group weights over the complete run.",
            "mean_per_update_weighted_fraction": "Mean of each group's per-update weight/denominator over equally counted optimizer steps.",
            "positions": "y at zero-based len(tokenize(prompt)) is the digit. x there is the last prompt token in full context; if reset exactly at the answer x is EOS. Mark=1 for roles, 2 for lookup; padding=-100.",
            "truncation": "Counters distinguish discarded targets/context overflow from resets. Each split retains both segments' targets and gives the right segment an EOS prefix.",
        },
        "by_seed": primary, "isolated_lookup_control": isolated,
        "outcome": {"runs_with_logged_or_tensor_mismatch": errors, "all_13_replays_match": len(all_runs) == 13 and not errors,
                    "gate_prompts_exceeding_context": gate_boundaries["prompts_exceeding_context"],
                    "training_full_records_exceeding_context": training_boundaries["complete_training_records_exceeding_context"]},
        "diagnostic_resources": {"device": "CPU", "trainable_parameters": 0, "optimizer_steps": 0,
                                 "model_forward_passes": 0, "gpu_compute_seconds": 0,
                                 "process_cpu_seconds": time.process_time()-cpu_started,
                                 "wall_seconds": time.perf_counter()-started,
                                 "peak_process_rss_bytes": getattr(psutil.Process().memory_info(), "peak_wset", None)},
    }
    write_json(ROOT/"Reports/lookup-audit.json", result)
    print(json.dumps({"gate_symbolic_lookup": gate_symbol["by_task"]["lookup"], "outcome": result["outcome"],
                      "audit_seconds": result["diagnostic_resources"]["wall_seconds"]}, ensure_ascii=False))
    return result


def self_test():
    """Exercise the public parser, frozen bytes, answer positions and loss formula with handmade inputs."""
    from types import SimpleNamespace

    import numpy as np
    from batches import Record, Sampler, Selection

    legend = "Cast: 3 Ann Reed, 1 Ann, 2 Eve Reed, 0 Ian."
    story = "Story: Ann Reed helped Ann."
    tasks = [("actor", "First actor?", "3"), ("patient", "First patient?", "1"),
             ("lookup", "Number of Eve Reed?", "2")]
    rows = [{"id": task, "task": task, "answer": digit, "prompt": f"{legend}\n{story}\n{question} 0-3 cast="}
            for task, question, digit in tasks]
    public = [{k: r[k] for k in ("id", "prompt")} for r in rows]
    before = blind_bytes(public)
    assert before == blind_bytes(public[::-1])
    result = score_symbols(before, rows[::-1])
    assert all(result["by_task"][t]["correct"] == 1 for t in TASKS)
    malformed = [dict(public[-1], prompt=public[-1]["prompt"].replace("0 Ian", "3 Ian"))]
    assert score_symbols(blind_bytes(malformed), [rows[-1]])["by_task"]["lookup"]["parsed"] == 0
    changed_key = [*rows[:-1], dict(rows[-1], answer="0")]
    assert score_symbols(before, changed_key)["by_task"]["lookup"]["correct"] == 0
    try:
        score_symbols(before, rows[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError("incomplete keys must fail")

    class TinyTokens:
        def encode(self, text, add_special_tokens=False):
            assert not add_special_tokens
            return SimpleNamespace(ids=[ord(c)+2 for c in text])

    tok, eos, pad = TinyTokens(), 1, 0
    boundary, labels = boundary_audit(tok, public, 256, {r["id"]: r["answer"] for r in rows})
    assert boundary["checked_option_boundaries"] == 12 and boundary["all_passed"]
    assert boundary["complete_training_records_exceeding_context"] == 0
    assert boundary_audit(tok, public, 5)[0]["prompts_exceeding_context"] == 3
    records = [Record(r["id"], r["task"], np.array(tok.encode(r["prompt"]+r["answer"]+"\n").ids + [eos]),
                      labels[r["id"]][0]) for r in rows]
    sampler = Sampler.__new__(Sampler)
    sampler.records, sampler.cfg, sampler.natural = records, {"context": 256, "natural_length": 4}, np.arange(18)
    selection = Selection(np.arange(3), np.array([2]), {0: records[0].label_index, 2: 4}, "fixture")
    for cut in (True, False):
        batch, stats = sampler.build(selection, cut, eos, pad)
        tally = structure_tally()
        groups = inspect_batch(sampler, selection, cut, batch, stats, rows, labels, eos, pad, tally, 1)
        assert tally["checks"].report()["all_passed"] and tally["missing_targets"] == 0
        assert tally["answer_immediately_after_eos"]["actor"] == int(cut)
        assert tally["reset_before_answer"]["lookup"] == int(cut) and tally["answer_digits"]["lookup"]["2"] == 1
        assert groups["natural"] == 4 and groups["lookup"] == 1
        full = objective_shares(groups, 32)
        assert full["weighted_denominator"] == stats["tokens"]+62 and math.isclose(sum(full["weighted_fraction"].values()), 1)
        batch[2][batch[2] == 2] = 0
        bad = structure_tally()
        inspect_batch(sampler, selection, cut, batch, stats, rows, labels, eos, pad, bad, 1)
        assert bad["checks"].counts["answer_token_or_loss_mark"] == 1
    losses = {"tokens": 10, "token_nll": 2., "role_digits": 2, "role_digit_nll": 1.,
              "lookup_digits": 1, "lookup_digit_nll": .5}
    assert expected_loss(losses, 32) == (20+62)/(10+62)
    assert expected_loss(losses, 32, True) == (20+31*.5)/(10+31)
    print("Passed handmade parser, ID-order, independent scoring, digit boundary, tensor alignment, reset and objective checks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run synthetic fixtures only")
    if parser.parse_args().self_test:
        self_test()
    else:
        run_audit()


if __name__ == "__main__":
    main()
