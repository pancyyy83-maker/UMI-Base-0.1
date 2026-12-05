"""Aggregate completed paired runs. The self-test uses only hand-built in-memory records."""

import argparse
from collections import defaultdict
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import random
import statistics


ROOT = Path(__file__).resolve().parents[1]
METHODS = {"A": "gpt", "B": "candidate", "C": "ablation"}
HARD = "new_name_new_syntax"
ENDPOINTS = ("structure", "pair_both")
PAIRED_METRICS = ("natural_nll", "entity_f1", "role_accuracy", "structure", "pair_both",
                  "answer_accuracy", "answer_nll", "answer_brier", "answer_ece")
BOOT_SEED = 202611247


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def avg(values):
    values = list(values)
    if not values or any(v is None for v in values):
        return None
    return statistics.fmean(values)


def describe(values):
    values = list(values)
    if any(v is None for v in values):
        return {"mean": None, "min": None, "max": None, "n": len(values),
                "n_defined": sum(v is not None for v in values)}
    return {"mean": avg(values), "min": min(values), "max": max(values), "n": len(values)}


def describe_dicts(records):
    return {k: describe(row[k] for row in records) for k in records[0]}


def percentile(sorted_values, q):
    position = (len(sorted_values) - 1) * q
    j = int(position)
    return sorted_values[j] + (sorted_values[min(j + 1, len(sorted_values) - 1)] - sorted_values[j]) * (position - j)


def number(raw):
    try:
        v = float(raw.strip().split()[0])
        return v if math.isfinite(v) and v >= 0 else None
    except (IndexError, ValueError):
        return None


def telemetry(lines, device_count=1, max_gap=1.5):
    """Current logger writes five headerless fields without a device id (one GPU host)."""
    devices = defaultdict(list)
    invalid = ambiguous = 0
    for record in csv.reader(lines):
        cells = [v.strip() for v in record]
        if not cells or "timestamp" in cells[0].lower():
            continue
        if len(cells) not in (5, 6):
            invalid += 1
            continue
        stamp = cells[0]
        if len(cells) == 6:
            device, values = cells[1], cells[2:]
        elif device_count == 1:
            device, values = "0", cells[1:]
        else:
            ambiguous += 1
            continue
        try:
            instant = dt.datetime.fromisoformat(stamp.replace("/", "-"))
        except ValueError:
            invalid += 1
            continue
        devices[device].append((instant, *(number(v) for v in values)))
    result = {}
    for device, points in devices.items():
        joules = covered = omitted = 0.0
        gaps = resets = missing = intervals = 0
        for left, right in zip(points, points[1:]):
            seconds = (right[0] - left[0]).total_seconds()
            if seconds <= 0:
                resets += 1
            elif seconds > max_gap:
                omitted += seconds
                gaps += 1
            elif left[1] is None or right[1] is None:
                omitted += seconds
                missing += 1
            else:
                covered += seconds
                joules += seconds * (left[1] + right[1]) / 2
                intervals += 1
        def maximum(column):
            v = [p[column] for p in points if p[column] is not None]
            return max(v) if v else None
        result[device] = {
            "samples": len(points), "first_local": points[0][0].isoformat(), "last_local": points[-1][0].isoformat(),
            "integrated_intervals": intervals, "covered_seconds": covered, "omitted_seconds": omitted,
            "long_gaps": gaps, "missing_endpoint_intervals": missing, "nonpositive_intervals": resets,
            "board_energy_Wh_observed": joules / 3600 if intervals else None,
            "board_power_mean_W_time_weighted": joules / covered if covered else None,
            "board_power_max_W_sampled": maximum(1), "utilization_peak_pct_sampled": maximum(2),
            "board_memory_peak_MiB_sampled": maximum(3), "temperature_peak_C_sampled": maximum(4),
        }
    energies = [v["board_energy_Wh_observed"] for v in result.values()]
    return {"devices": result, "malformed_lines": invalid, "unidentifiable_multi_device_rows": ambiguous,
            "board_energy_Wh_observed": sum(energies) if energies and None not in energies else None,
            "max_integrated_gap_seconds": max_gap}


def primary_clusters(worlds):
    paired, signature = defaultdict(dict), {}
    for w in worlds:
        key = (w["quadrant"], w["phenomenon"], w["pair_id"], w["pair_member"])
        if key in signature:
            raise ValueError(f"Repeated paired world: {key}")
        signature[key] = (w["world_id"], w["base_world_id"], w["gold_answer"])
        if w["quadrant"] == HARD:
            paired[w["phenomenon"], w["pair_id"]][w["pair_member"]] = w
    out = defaultdict(dict)
    for (phenomenon, pid), group in paired.items():
        if set(group) != {0, 1}:
            raise ValueError(f"Unpaired {phenomenon} / {pid}")
        a, b = group[0], group[1]
        pair_ok = bool(a["answer_correct"] and b["answer_correct"])
        if any(bool(w["pair_both_correct"]) != pair_ok for w in (a, b)):
            raise ValueError(f"Inconsistent strict pair record {pid}")
        out[phenomenon][pid] = ((int(a["structure_correct"]) + int(b["structure_correct"])) / 2, int(pair_ok))
    return dict(out), signature


def cluster_interval(left, right, replicates, seed=BOOT_SEED):
    """Each argument is one cluster table per paired seed, in the same order."""
    strata = []
    for phen in sorted(left[0]):
        pairs = []
        for pid in sorted(left[0][phen]):
            pairs.append(tuple(avg(l[phen][pid][j] - r[phen][pid][j] for l, r in zip(left, right))
                               for j in range(2)))
        strata.append(pairs)
    expected = [(p, sorted(v)) for p, v in sorted(left[0].items())]
    for table in [*left, *right]:
        if [(p, sorted(v)) for p, v in sorted(table.items())] != expected:
            raise ValueError("Missing or unmatched pair cluster")
    n = sum(map(len, strata))
    point = [sum(row[j] for group in strata for row in group) / n for j in (0, 1)]
    rng = random.Random(seed)
    draws = [[], []]
    for _ in range(replicates):
        totals = [0., 0.]
        for group in strata:
            for x, y in rng.choices(group, k=len(group)):
                totals[0] += x
                totals[1] += y
        for j in (0, 1):
            draws[j].append(totals[j] / n)
    ci = {}
    for j, metric in enumerate(ENDPOINTS):
        d = sorted(draws[j])
        ci[metric] = {"point": point[j], "lower": percentile(d, .025), "upper": percentile(d, .975)}
    return ci


def metric_block(block):
    a = block["answer"]
    confusion = a["confusion"]
    directional = sum(row.get(c, 0) for row in confusion.values() for c in ("yes", "no"))
    correct_directional = sum(confusion.get(c, {}).get(c, 0) for c in ("yes", "no"))
    return {"entity_f1": block["entities"]["micro_f1"], "role_accuracy": block["roles_known"]["accuracy"],
            "role_all_accuracy": block["roles_all"]["accuracy"], "structure": block["structure"]["accuracy"],
            "pair_both": block["pair_both"]["accuracy"], "answer_accuracy": a["accuracy"],
            "answer_nll": a["nll"], "answer_brier": a["brier"], "answer_ece": a["ece"],
            "answer_mean_confidence": a["mean_confidence"], "answer_mean_valid_mass": a["mean_valid_mass"],
            "non_unknown_coverage": directional / a["total"],
            "non_unknown_risk": 1 - correct_directional / directional if directional else None}


def cell_metrics(summary):
    result = {"all": metric_block(summary["all"])}
    result.update({q: metric_block(v) for q, v in summary["by_quadrant"].items()})
    result.update({"phen/" + p: metric_block(v) for p, v in summary["by_phenomenon"].items()})
    for q, groups in summary["by_quadrant_phenomenon"].items():
        result.update({f"{q}/{p}": metric_block(v) for p, v in groups.items()})
    return result


def validation_curve(run):
    return {str(row["step"]): {f"{domain}_{m}": row[domain][m]
                              for domain in ("natural", "control") for m in ("nll", "ppl", "top1")}
            for row in run["validation"]}


def resources(root, tag, run, cfg, data, device_count):
    venue = root / "Experiments/runs" / tag
    log = root / "Logs" / (tag + "-gpu.csv")
    if log.exists():
        with log.open(encoding="utf-8-sig", errors="replace", newline="") as f:
            tele = telemetry(f, device_count)
    else:
        tele = telemetry([], device_count)
    devices = list(tele["devices"].values())
    sole = devices[0] if len(devices) == 1 else {}
    budget = "full" if run["fraction"] == 1 else "half"
    streams = data["streams"]
    natural, control = (streams[f"{d}_{budget}_train"] for d in ("natural", "control"))
    allocated = {k: run[k] for k in ("params", "steps", "tokens", "natural_tokens", "control_tokens",
                 "train_seconds", "run_wall_seconds", "cpu_seconds", "tokens_per_second",
                 "peak_allocated_bytes", "peak_reserved_bytes", "peak_sampled_rss_bytes",
                 "first8_train_loss", "last8_train_loss")}
    model_path = root / "Models" / (tag + ".pt")
    actual = cfg["actual"]
    allocated.update({
        "natural_available_utf8_bytes": natural["utf8_content_bytes"],
        "control_available_utf8_bytes": control["utf8_content_bytes"],
        "natural_available_tokens": natural["tokens"], "control_available_tokens": control["tokens"],
        "available_packed_train_bytes": natural["bytes"] + control["bytes"],
        "logical_window_uint16_bytes": 2 * run["steps"] * actual["batch"] * (actual["context"] + 1),
        "weights_file_bytes": model_path.stat().st_size, "resume_file_bytes": (venue / "resume.pt").stat().st_size,
        "board_energy_Wh_observed": tele["board_energy_Wh_observed"],
        "board_power_peak_W_sampled": sole.get("board_power_max_W_sampled"),
        "board_memory_peak_MiB_sampled": sole.get("board_memory_peak_MiB_sampled"),
        "energy_coverage_seconds": sole.get("covered_seconds"),
        "sampled_energy_span_over_run_wall": (sole["covered_seconds"] / run["run_wall_seconds"]
                                              if sole and run["run_wall_seconds"] else None),
    })
    return allocated, tele


def compact_generation(samples):
    by_mode = defaultdict(list)
    for sample in samples:
        by_mode[sample["mode"]].append(sample)
    return {mode: {"samples": len(rows), **{k: avg(r[k] for r in rows) for k in
                ("generated_tokens", "distinct_bigram_ratio", "repeated_4gram_fraction", "elapsed_s")}}
            for mode, rows in by_mode.items()}


def load_run(root, method, fraction, seed, data, device_count):
    budget = "full" if fraction == 1 else "half"
    tag = f"{METHODS[method]}-{budget}-s{seed}"
    venue, dest = root / "Experiments/runs" / tag, root / "Experiments/evaluation" / tag
    run, cfg = read_json(venue / "summary.json"), read_json(venue / "config.json")
    lang, scores = read_json(dest / "language.json"), read_json(dest / "summary.json")
    if not (run["id"] == cfg["id"] == lang["run"] == tag and run["seed"] == seed
            and run["kind"] == METHODS[method] and run["fraction"] == fraction
            and run["weights_sha256"] == lang["weights_sha256"] and scores["mode"] == "blind_predictions"):
        raise ValueError(f"Run or evaluation identity mismatch: {tag}")
    with gzip.open(dest / "worlds.jsonl.gz", "rt", encoding="utf-8") as f:
        clusters, signature = primary_clusters(json.loads(line) for line in f)
    if len(signature) != 640 or len(clusters) != 10 or any(len(group) != 8 for group in clusters.values()):
        raise ValueError(f"Incomplete 4 × 10 × 8-pair panel: {tag}")
    cells = cell_metrics(scores)
    hard = cells[HARD]
    for j, metric in enumerate(ENDPOINTS):
        value = avg(v[j] for group in clusters.values() for v in group.values())
        if not math.isclose(hard[metric], value, abs_tol=1e-12):
            raise ValueError(f"Worlds disagree with the summary: {metric}, {tag}")
    nat = lang["natural_test"]
    ids = data["streams"]["natural_test"]["document_ids"]
    if len(ids) != len(nat["per_chapter"]) or sum(c["tokens"] for c in nat["per_chapter"]) != nat["tokens"]:
        raise ValueError("Held-out chapter identity/count mismatch")
    chapters = dict(zip(ids, nat["per_chapter"]))
    if not math.isclose(nat["nll"], sum(c["nll"] * c["tokens"] for c in chapters.values()) / nat["tokens"]):
        raise ValueError("Corpus NLL must weight chapters by target tokens")
    resource, tele = resources(root, tag, run, cfg, data, device_count)
    performance = {"natural_nll": nat["nll"], "natural_ppl": nat["ppl"], "natural_top1": nat["top1"],
                   "natural_test_tokens": nat["tokens"], "latency_p50_ms": lang["latency"]["p50_ms"],
                   "latency_p95_ms": lang["latency"]["p95_ms"], "eval_seconds": lang["wall_seconds"],
                   "eval_peak_allocated_bytes": lang["peak_allocated_bytes"], **hard}
    return {"id": tag, "method": method, "fraction": fraction, "seed": seed, "train": run, "config": cfg,
            "performance": performance, "resource": resource, "telemetry": tele, "cells": cells, "chapters": chapters,
            "learning_curve": validation_curve(run), "clusters": clusters, "signature": signature,
            "generation": compact_generation(read_json(dest / "generations.json")), "panel": lang["panel"]}


def fairness(runs, seeds, fractions, data):
    reference = runs[0]
    checks = {"all_worlds_matched": all(r["signature"] == reference["signature"] for r in runs),
              "shared_test_inputs": len({r["panel"]["input_sha256"] for r in runs}) == 1,
              "shared_protocol_sha256": len({r["config"]["protocol"] for r in runs}) == 1,
              "shared_tokenizer": all(r["config"]["data"]["tokenizer.json"] == data["tokenizer"]["sha256"]
                                      for r in runs),
              "paired_seed_fraction": {}}
    for fraction in fractions:
        for seed in seeds:
            group = {r["method"]: r for r in runs if r["seed"] == seed and r["fraction"] == fraction}
            base, b, c = (group[k] for k in ("A", "B", "C"))
            check = {
                "same_run_geometry_optimizer_schedule_precision": all(r["config"]["actual"] == base["config"]["actual"]
                                                                      for r in group.values()),
                "same_optimizer_and_sampler_code": all(all(r["config"]["source"][s] == base["config"]["source"][s]
                                                            for s in ("train.py", "streams.py"))
                                                       for r in group.values()),
                "same_training_and_validation_stream_hashes": all(r["config"]["data"] == base["config"]["data"]
                                                                 for r in group.values()),
                "same_batch_sequence_hash": len({r["train"]["batch_sequence_sha256"] for r in group.values()}) == 1,
                "same_training_tokens_and_steps": len({(r["train"]["tokens"], r["train"]["steps"])
                                                       for r in group.values()}) == 1,
                "B_C_equal_initial_tensors": b["train"]["init_sha256"] == c["train"]["init_sha256"],
                "B_C_equal_parameter_count": b["train"]["params"] == c["train"]["params"],
            }
            checks["paired_seed_fraction"][f"{fraction:g}/s{seed}"] = check
    checks["passed"] = (all(v for k, v in checks.items() if k != "paired_seed_fraction")
                        and all(all(row.values()) for row in checks["paired_seed_fraction"].values()))
    return checks


def group_summary(group):
    cells = {scope: describe_dicts([r["cells"][scope] for r in group]) for scope in group[0]["cells"]}
    learning = {step: describe_dicts([r["learning_curve"][step] for r in group])
                for step in group[0]["learning_curve"]}
    chapters = {cid: describe_dicts([r["chapters"][cid] for r in group]) for cid in group[0]["chapters"]}
    return {"seeds": [r["seed"] for r in group], "per_run_endpoints": describe_dicts([r["performance"] for r in group]),
            "resource": describe_dicts([r["resource"] for r in group]), "learning_curve": learning,
            "natural_test_by_chapter": chapters, "structure_by_scope": cells,
            "generation": {mode: describe_dicts([r["generation"][mode] for r in group])
                           for mode in group[0]["generation"]}}


def compare(left, right, replicates):
    if [r["seed"] for r in left] != [r["seed"] for r in right] or len(left) != 3:
        raise ValueError("Three aligned seeds required")
    pairs = []
    for lrun, rrun in zip(left, right):
        one = {"seed": lrun["seed"]}
        for metric in PAIRED_METRICS:
            x, y = lrun["performance"][metric], rrun["performance"][metric]
            one[metric] = x - y if x is not None and y is not None else None
        pairs.append(one)
    deltas = {key: describe(row[key] for row in pairs) for key in PAIRED_METRICS}
    ci = cluster_interval([r["clusters"] for r in left], [r["clusters"] for r in right], replicates)
    checks = {}
    for k in ENDPOINTS:
        if not math.isclose(ci[k]["point"], deltas[k]["mean"], abs_tol=1e-12):
            raise ValueError("Cluster point estimate does not match the seed-average summary")
        checks[k] = {"mean_at_least_5pp": deltas[k]["mean"] >= .05 - 1e-12,
                     "three_seed_directions_positive": all(r[k] > 0 for r in pairs),
                     "paired_interval_lower_above_zero": ci[k]["lower"] > 0}
    return {"paired_seed_differences": pairs, "deltas": deltas, "new_new_cluster_ci95": ci,
            "endpoint_gate_checks": checks, "structure_gate": all(all(c.values()) for c in checks.values())}


def judge(comparisons, design_ok):
    primary = {budget: {
        "B_minus_A_new_new_pass": comparisons[f"B {budget} - A {budget}"]["structure_gate"],
        "B_minus_C_new_new_pass": comparisons[f"B {budget} - C {budget}"]["structure_gate"],
        "B_minus_A_natural_NLL_at_most_0.02": comparisons[f"B {budget} - A {budget}"]["deltas"]["natural_nll"]["mean"] <= .02,
        "matched_design_checks": design_ok,
    } for budget in ("full", "half")}
    for row in primary.values():
        row["pass"] = all(row.values())
    cross = comparisons["B half - A full"]["deltas"]
    nested = {"B_half_reaches_A_full_natural_nll": cross["natural_nll"]["mean"] <= 0,
              "B_half_reaches_A_full_structure": cross["structure"]["mean"] >= 0,
              "B_half_reaches_A_full_pair": cross["pair_both"]["mean"] >= 0,
              "matched_design_checks": design_ok}
    for method in ("A", "C"):
        same = comparisons[f"B half - {method} half"]["deltas"]
        nested[f"B_half_better_than_{method}_half_on_all_three"] = (
            same["natural_nll"]["mean"] < 0 and all(same[k]["mean"] > 0 for k in ENDPOINTS))
    nested["pass"] = all(nested.values())
    return {"primary_full": primary["full"], "same_criteria_half_diagnostic": primary["half"],
            "nested_data_observation": nested}


def totals(runs):
    fields = ("steps", "tokens", "natural_tokens", "control_tokens", "train_seconds", "cpu_seconds",
              "run_wall_seconds", "weights_file_bytes", "resume_file_bytes", "logical_window_uint16_bytes")
    data = {metric: sum(r["resource"][metric] for r in runs) for metric in fields}
    energies = [r["resource"]["board_energy_Wh_observed"] for r in runs]
    data.update(formal_runs=len(runs), energy_logs_with_integrable_power=sum(v is not None for v in energies),
                formal_eval_seconds=sum(r["performance"]["eval_seconds"] for r in runs),
                board_energy_Wh_observed=sum(v for v in energies if v is not None) if any(v is not None for v in energies) else None)
    return data


def device_count_from_report(hardware):
    lines = [line for line in hardware.get("gpu_inventory", "").splitlines() if line.strip()]
    return len(lines) - 1 if lines and "name" in lines[0].lower() else 0


def persist(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    tmp.replace(path)


def aggregate(root, replicates):
    if replicates < 5000:
        raise ValueError("Use at least 5000 stratified bootstrap replicates")
    cfg = read_json(root / "configs/round1.json")
    seeds, fractions = sorted(cfg["seeds"]), sorted(cfg["fractions"], reverse=True)
    if len(seeds) != 3 or fractions != [1., .5]:
        raise ValueError("Expected the predeclared three seeds and two data fractions")
    data = read_json(root / "Data/data_manifest.json")
    devices = device_count_from_report(read_json(root / "Reports/hardware.json"))
    groups = {(budget, m): [load_run(root, m, frac, s, data, devices) for s in seeds]
              for frac, budget in ((1., "full"), (.5, "half")) for m in METHODS}
    runs = [r for g in groups.values() for r in g]
    design = fairness(runs, seeds, fractions, data)
    launch_data = {"tokenizer.json": data["tokenizer"]["sha256"]}
    launch_data.update({Path(s["path"]).name: s["sha256"] for s in data["streams"].values()})
    design["configs_match_declared_input_digest"] = all(all(launch_data.get(k) == v for k, v in r["config"]["data"].items())
                                                        for r in runs)
    panel_sha = sha(root / "Data/panel/inputs.jsonl")
    design["inputs_match_frozen_public_panel"] = all(r["panel"]["input_sha256"] == panel_sha for r in runs)
    design["blind_prediction_file_hashes_match_language_receipts"] = all(
        sha(root / "Experiments/evaluation" / r["id"] / "blind.jsonl.gz") == r["panel"]["predictions_sha256"]
        for r in runs)
    same_tokens = {r["train"]["tokens"] for r in runs}
    design["fixed_optimizer_update_and_token_budget_across_fractions"] = (
        len(same_tokens) == 1 and len({r["train"]["steps"] for r in runs}) == 1 and
        all(r["config"]["actual"] == runs[0]["config"]["actual"] for r in runs))
    design["passed"] = all(v for k, v in design.items() if k != "paired_seed_fraction")
    comparisons = {}
    for budget in ("full", "half"):
        for method in ("A", "C"):
            comparisons[f"B {budget} - {method} {budget}"] = compare(groups[budget, "B"], groups[budget, method], replicates)
    comparisons["B half - A full"] = compare(groups["half", "B"], groups["full", "A"], replicates)
    gates = judge(comparisons, design["passed"])
    pilot_name = f"pilot-gpt-full-s{cfg['pilot_seed']}"
    pilot_dir = root / "Experiments/runs" / pilot_name
    pilot_run = read_json(pilot_dir / "summary.json")
    pilot_res, pilot_tele = resources(root, pilot_name, pilot_run, read_json(pilot_dir / "config.json"), data, devices)
    report = {
        "schema": "umi-round1-comparison-v1", "models": METHODS,
        "scopes": "all; quadrant; phen/<phenomenon>; <quadrant>/<phenomenon>. Unqualified structural endpoints in each run are new_name_new_syntax.",
        "aggregation": "Arithmetic mean and observed min/max across three matched seeds. Per-run chapter natural NLL is weighted by scored tokens. Null denotes an undefined or nonfinite metric.",
        "interval": {"replicates": replicates, "rng_seed": BOOT_SEED, "level": .95, "quantiles": [.025, .975],
                     "procedure": "For each matched pair ID in the new-name/new-syntax quadrant, average the between-model difference across the three fixed seeds. Exact structure averages its two worlds. Both-correct is one indicator per pair. Resample eight pair IDs with replacement separately in each of the ten phenomena, preserving both endpoints jointly. Percentile intervals use linear interpolation; no independence claim across prompts, seeds or external authors."},
        "gate_definition": "Full fraction is primary. Both candidate contrasts require mean gains >=0.05, all three positive seed differences and CI lower >0 for both structural endpoints. Only B-A natural NLL has the <=0.02 constraint, evaluated on its three-seed mean. For the two-fraction observation, 'reaches' uses non-worse means on three endpoints; 'better' uses strict means at matched half data.",
        "energy_scope": "Trapezoid on sampled NVIDIA whole-board power during each logged run including validation and checkpointing. Samples are nominally 0.5 s apart. Skip gaps >1.5 s, missing power endpoints and nonincreasing timestamps; no extrapolation or idle subtraction. Unindexed data require a one-GPU inventory. This is observed board energy, not per-process, wall-plug or all-system electricity. CUDA, process RSS and board-level memory peaks have distinct scopes.",
        "data_scope": "Available UTF-8 bytes and packed corpus size describe material once; logical uint16 window bytes include overlap and repeated exposures. Physical storage reads and human annotation time were not measured. Matching hashes and blind receipts do not independently establish physical isolation or absence of every shortcut.",
        "matched_design": design, "groups": {f"{m}_{b}": group_summary(g) for (b, m), g in groups.items()},
        "comparisons": comparisons, "gates": gates, "formal_totals": totals(runs),
        "pilot_separate": {"id": pilot_name, "resources": pilot_res, "telemetry": pilot_tele,
                           "learning_curve": validation_curve(pilot_run)},
        "run_telemetry": {r["id"]: r["telemetry"] for r in runs},
        "run_validation": {r["id"]: r["learning_curve"] for r in runs},
        "run_natural_chapters": {r["id"]: r["chapters"] for r in runs},
    }
    compact_rows = []
    hard_names = set(runs[0]["cells"][HARD])
    for run in runs:
        row = {k: run[k] for k in ("id", "method", "fraction", "seed")}
        row.update({("new_new_" + k if k in hard_names else k): v for k, v in run["performance"].items()})
        row.update(run["resource"])
        row["batch_sequence_sha256"] = run["train"]["batch_sequence_sha256"]
        row["initial_tensor_sha256"] = run["train"]["init_sha256"]
        row["weights_sha256"] = run["train"]["weights_sha256"]
        compact_rows.append(row)
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(compact_rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(compact_rows)
    persist(root / "Reports/results.csv", out.getvalue())
    persist(root / "Reports/comparison.json", json.dumps(report, ensure_ascii=False, allow_nan=False,
                                                          separators=(",", ":")) + "\n")
    print(json.dumps({"formal_runs": len(runs), "matched_design": design["passed"], "gates": gates,
                      "formal_totals": report["formal_totals"]}, indent=2))
    return report


def self_test():
    fixture = [
        "2026/11/24 10:00:00.000, 20, 88, 100, 45",
        "2026/11/24 10:00:00.500, 40, 90, 200, 48",
        "2026/11/24 10:00:04.000, 100, 99, 300, 50",
        "2026/11/24 10:00:04.500, [N/A], 88, 250, 46",
    ]
    record = telemetry(fixture)["devices"]["0"]
    assert math.isclose(record["board_energy_Wh_observed"], 15 / 3600)
    assert record["covered_seconds"] == .5 and record["long_gaps"] == 1
    assert record["missing_endpoint_intervals"] == 1 and record["omitted_seconds"] == 4
    assert record["board_memory_peak_MiB_sampled"] == 300
    assert telemetry(fixture, 2)["board_energy_Wh_observed"] is None
    def fake(kind):
        rows = [{"quadrant": HARD, "phenomenon": "swap", "pair_id": f"p{p}", "pair_member": m,
                 "world_id": f"w{p}{m}", "base_world_id": f"b{p}{m}", "gold_answer": ("yes", "no")[m],
                 "answer_correct": bool(kind), "structure_correct": bool(kind), "pair_both_correct": bool(kind)}
                for p in (0, 1) for m in (0, 1)]
        clusters, signature = primary_clusters(rows)
        assert len(signature) == 4
        return [{"seed": s, "clusters": clusters,
                 "performance": {k: -kind if k == "natural_nll" else kind for k in PAIRED_METRICS}}
                for s in (17, 41, 73)]
    win = compare(fake(1), fake(0), 5000)
    tie = compare(fake(0), fake(0), 5000)
    assert win["structure_gate"] and not tie["structure_gate"]
    assert win["new_new_cluster_ci95"]["pair_both"] == {"point": 1., "lower": 1., "upper": 1.}
    assert win["deltas"]["natural_nll"]["mean"] == -1.
    mock = {f"B {b} - {m} {b}": win for b in ("half", "full") for m in ("A", "C")}
    mock["B half - A full"] = tie
    assert judge(mock, True)["nested_data_observation"]["pass"]
    assert not judge(mock, False)["primary_full"]["pass"]
    print("Hand-built energy, gap, seed-pair, bootstrap, matched and nested gate fixtures passed.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["self-test", "aggregate"])
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--replicates", type=int, default=10000)
    args = cli.parse_args()
    if args.action == "self-test":
        self_test()
    else:
        aggregate(args.root, args.replicates)
