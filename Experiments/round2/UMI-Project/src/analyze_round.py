"""Round-two CPU analysis of committed role-binding outcomes and the matched GPT factorial."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import random
import statistics


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("actor", "patient", "lookup")
DIGITS = ("0", "1", "2", "3")
PANELS = tuple(f"{name}_{syntax}" for name in ("old", "new") for syntax in ("active", "passive", "focus"))
PRIMARY = ("new_passive", "new_focus")
METHODS = ("gpt", "candidate", "ablation")


def read_json(path):
    return json.loads(path.read_bytes())


def gz_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_result(path, text):
    blob = text.encode("utf-8")
    if path.is_file() and path.read_bytes() == blob:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(blob)
    temp.replace(path)


def mean(values):
    values = list(values)
    return statistics.fmean(values) if values and all(x is not None for x in values) else None


def describe(values):
    values = list(values)
    if not values or any(x is None for x in values):
        return {"mean": None, "min": None, "max": None, "n_defined": sum(x is not None for x in values)}
    return {"mean": mean(values), "min": min(values), "max": max(values)}


def four_option(rows):
    n = len(rows)
    bins = [[] for _ in range(10)]
    briers, losses, confs, masses = [], [], [], []
    for d in rows:
        probs, gold = d["probs"], d["answer"]
        if (set(probs) != set(DIGITS) or any(not math.isfinite(p) or not 0 <= p <= 1 for p in probs.values())
                or not math.isclose(sum(probs.values()), 1, abs_tol=1e-7)):
            raise ValueError("Invalid conditional four-option probabilities")
        predicted = max(DIGITS, key=probs.__getitem__)
        correct = predicted == gold
        if correct != d["correct"] or predicted != d["predicted"]:
            raise ValueError("Saved decision disagrees with conditional probabilities")
        confidence = probs[predicted]
        nll = d["nll"]
        if probs[gold] > 0 and (nll is None or not math.isclose(nll, -math.log(probs[gold]), abs_tol=1e-6)):
            raise ValueError("Saved gold log probability disagrees with probability")
        bins[min(int(10 * confidence), 9)].append((int(correct), confidence))
        briers.append(sum((p - int(digit == gold)) ** 2 for digit, p in probs.items()))
        losses.append(nll)
        confs.append(confidence)
        masses.append(d["valid_mass"])
    # |sum(correct-confidence)| is the bin's sample-weighted calibration error.
    ece = sum(abs(math.fsum(h - conf for h, conf in group)) for group in bins) / n
    return {"items": n, "nll": mean(losses), "infinite_nll_count": sum(x is None for x in losses),
            "brier": mean(briers), "ece10_pct": 100 * ece, "confidence_pct": 100 * mean(confs),
            "valid_mass_pct": 100 * mean(masses)}


def summarize_panel(worlds, pairs, expect_count):
    by_pair = defaultdict(dict)
    for w in worlds:
        group = by_pair[w["base_pair_id"]]
        if w["member"] in group:
            raise ValueError("Duplicate counterfactual member")
        group[w["member"]] = w
    pair_data = {}
    for p in pairs:
        base = p["base_pair_id"]
        member = by_pair[base]
        if base in pair_data or set(member) != {0, 1}:
            raise ValueError("Missing or duplicated base case")
        for m in (0, 1):
            w = member[m]
            a, b = (w["decisions"][k] for k in ("actor", "patient"))
            matching = (w["pair_id"] == p["pair_id"] and w["sampling_block_id"] == p["sampling_block_id"]
                        and w["panel"] == p["panel"] and w["lookup_correct"] == w["decisions"]["lookup"]["correct"]
                        and w["world_both_correct"] == (a["correct"] and b["correct"])
                        and w["same_person_error"] == (a["predicted_name"] == b["predicted_name"])
                        and w["swapped_role_error"] == (a["predicted_name"] == w["patient"] and b["predicted_name"] == w["actor"]))
            if not matching:
                raise ValueError(f"Inconsistent world scoring in {base}")
        strict = all(w["world_both_correct"] for w in member.values())
        if strict != p["pair_correct"] or set(p["members"]) != {0, 1}:
            raise ValueError("Strict-pair checkpoint disagrees with four role decisions")
        pair_data[base] = (int(strict), p["sampling_block_id"])
    if len(pair_data) != expect_count or len(worlds) != 2 * expect_count or len(by_pair) != expect_count:
        raise ValueError("Panel size differs from the frozen protocol")
    n = len(worlds)
    decisions = {t: [w["decisions"][t] for w in worlds] for t in TASKS}
    count = {"pairs_n": expect_count, "worlds_n": n, "pair_correct": sum(s for s, _ in pair_data.values()),
             "world_correct": sum(w["world_both_correct"] for w in worlds),
             "same_person_errors": sum(w["same_person_error"] for w in worlds),
             "swapped_role_errors": sum(w["swapped_role_error"] for w in worlds)}
    count.update({f"{t}_correct": sum(d["correct"] for d in ds) for t, ds in decisions.items()})
    metrics = {"pair_pct": 100 * count["pair_correct"] / expect_count,
               "world_pct": 100 * count["world_correct"] / n,
               "same_person_error_pct": 100 * count["same_person_errors"] / n,
               "swapped_role_error_pct": 100 * count["swapped_role_errors"] / n}
    metrics.update({t + "_pct": 100 * count[t + "_correct"] / n for t in TASKS})
    tasks = {**decisions, "roles": decisions["actor"] + decisions["patient"],
             "all": decisions["actor"] + decisions["patient"] + decisions["lookup"]}
    for task, ds in tasks.items():
        scores = four_option(ds)
        metrics.update({f"{task}_{k}": v for k, v in scores.items() if k not in ("items", "infinite_nll_count")})
        count[f"{task}_infinite_nll_count"] = scores["infinite_nll_count"]
    return {"counts": count, "metrics": metrics, "clusters": pair_data}


def load_stage(root, stage, tag, run):
    dest = root / "Experiments" / stage / tag
    scored = read_json(dest / "summary.json")
    if (scored["weights_sha256"] != run["weights_sha256"] or scored["run"] != tag or scored["stage"] != stage
            or any(digest(dest / name) != scored["artifact_sha256"][name]
                   for name in ("worlds.jsonl.gz", "pairs.jsonl.gz"))):
        raise ValueError(f"Unmatched training weights, stage or scored artifact in {stage}/{tag}")
    ws, ps = gz_rows(dest / "worlds.jsonl.gz"), gz_rows(dest / "pairs.jsonl.gz")
    world_groups, pair_groups = defaultdict(list), defaultdict(list)
    for row in ws:
        world_groups[row["panel"]].append(row)
    for row in ps:
        pair_groups[row["panel"]].append(row)
    expected = {"gate"} if stage == "gate" else set(PANELS)
    if set(world_groups) != expected or set(pair_groups) != expected or set(scored["panels"]) != expected:
        raise ValueError(f"Unmatched panel names in {stage}/{tag}")
    out = {}
    for panel in sorted(expected):
        summary = summarize_panel(world_groups[panel], pair_groups[panel], 100)
        published = scored["panels"][panel]
        for code, label in (("pair_correct", "pair_correct"), ("world_correct", "world_both_correct"),
                            ("same_person_errors", "same_person_errors"), ("swapped_role_errors", "swapped_role_errors"),
                            *((t + "_correct", t + "_correct") for t in TASKS)):
            if summary["counts"][code] != published[label]:
                raise ValueError(f"{tag}/{panel}/{code} disagrees with original scorer")
        for task in TASKS:
            measured, declared = summary["metrics"][task + "_nll"], published["tasks"][task]["nll"]
            if (measured is None) != (declared is None) or (
                    measured is not None and not math.isclose(measured, declared, rel_tol=1e-7, abs_tol=1e-9)):
                raise ValueError("Task NLL differs from the original scorer")
        out[panel] = summary
    return out


def training_summary(record):
    keys = ("kind", "recipe", "seed", "steps", "params", "targets", "natural_targets", "role_digits",
            "lookup_digits", "reset_records", "reset_roles", "tokens_per_s", "train_s", "run_s", "cpu_s",
            "cuda_peak", "cuda_reserved_peak", "rss_peak", "final32_train_nll")
    facts = {k: record[k] for k in keys}
    facts.update(natural_val_nll=record["natural_validation"]["nll"], natural_val_ppl=record["natural_validation"]["ppl"],
                 natural_val_targets=record["natural_validation"]["targets"])
    return facts


def describe_rows(records):
    return {metric: describe(r[metric] for r in records) for metric in records[0]}


def effect_name(metric):
    return metric[:-4] + "_pp" if metric.endswith("_pct") else metric


def linear_effect(cells, factors):
    return {effect_name(k): (math.fsum(coef * cells[cell][k] for cell, coef in factors.items())
                            if all(cells[cell][k] is not None for cell in factors) else None)
            for k in next(iter(cells.values()))}


def factorial_effects(cells_by_seed):
    designs = {
        "full_minus_cut_at_w1": {"full-w1": 1, "cut-w1": -1},
        "full_minus_cut_at_w32": {"full-w32": 1, "cut-w32": -1},
        "w32_minus_w1_with_full_context": {"full-w32": 1, "full-w1": -1},
        "w32_minus_w1_with_cut_context": {"cut-w32": 1, "cut-w1": -1},
        "interaction_full_weight_gain_minus_cut_weight_gain": {"full-w32": 1, "full-w1": -1, "cut-w32": -1, "cut-w1": 1},
    }
    return contrasts_by_seed(cells_by_seed, designs)


def contrasts_by_seed(cells_by_seed, designs):
    result = {}
    for name, coefs in designs.items():
        rows = {str(s): linear_effect(cells, coefs) for s, cells in cells_by_seed.items()}
        result[name] = {"by_seed": rows, "across_three_paired_seeds": describe_rows(list(rows.values()))}
    return result


def quantile(sorted_samples, probability):
    pos = (len(sorted_samples) - 1) * probability
    j = int(pos)
    return sorted_samples[j] + (sorted_samples[min(j + 1, len(sorted_samples) - 1)] - sorted_samples[j]) * (pos - j)


def bootstrap(values, reps, seed):
    n = len(values)
    rng = random.Random(seed)
    sampled = sorted(sum(rng.choices(values, k=n)) / n for _ in range(reps))
    return {"units": n, "mean_difference_pp": mean(values), "lower95_pp": quantile(sampled, .025),
            "upper95_pp": quantile(sampled, .975)}


def matched_pair_difference(left, right, seeds, reps, rng_seed, minimum_pp, expected_base=100, expected_blocks=50):
    reference = left[seeds[0]]
    order = sorted(reference)
    if len(order) != expected_base:
        raise ValueError("Incorrect number of matched base pairs")
    for table in [*left.values(), *right.values()]:
        if sorted(table) != order or any(table[b][1] != reference[b][1] for b in order):
            raise ValueError("Mismatch of base_pair_id or sampling_block_id across matched checkpoints")
    by_seed = {str(s): 100 * mean(left[s][b][0] - right[s][b][0] for b in order) for s in seeds}
    by_pair = [100 * mean(left[s][b][0] - right[s][b][0] for s in seeds) for b in order]
    grouped = defaultdict(list)
    for b, delta in zip(order, by_pair):
        grouped[reference[b][1]].append(delta)
    if len(grouped) != expected_blocks or any(len(v) != expected_base // expected_blocks for v in grouped.values()):
        raise ValueError("Incorrect mirror-block membership")
    pair_ci = bootstrap(by_pair, reps, rng_seed)
    mirror_ci = bootstrap([mean(grouped[k]) for k in sorted(grouped)], reps, rng_seed)
    if not math.isclose(pair_ci["mean_difference_pp"], mirror_ci["mean_difference_pp"], abs_tol=1e-10):
        raise ValueError("Pair weighting changed between full and mirrored resampling")
    above = pair_ci["mean_difference_pp"] >= minimum_pp - 1e-12
    positive = all(x > 0 for x in by_seed.values())
    return {"difference_pp_by_seed": by_seed, "base_case_bootstrap": pair_ci, "mirror_block_bootstrap": mirror_ci,
            "mean_at_least_threshold": above, "each_paired_seed_positive": positive,
            "registered_pass": above and positive and pair_ci["lower95_pp"] > 0,
            "also_passes_mirror_block_sensitivity": above and positive and mirror_ci["lower95_pp"] > 0}


def public_summary(panel_result):
    return {k: v for k, v in panel_result.items() if k != "clusters"}


def transfer_report(stage, recipe, cfg):
    seeds = cfg["seeds"]
    records = {method: {s: stage[f"{method}-{recipe}-s{s}"] for s in seeds} for method in METHODS}
    def block_membership(summary):
        return {base: block for base, (_, block) in summary["clusters"].items()}
    expected = block_membership(records["gpt"][seeds[0]]["old_active"])
    if any(block_membership(row) != expected for group in records.values() for panels in group.values()
           for row in panels.values()):
        raise ValueError("Six-panel comparisons require matched base pairs and mirror blocks in every model/seed")
    within_designs = {
        **{f"new_minus_old_at_{syntax}": {"new_" + syntax: 1, "old_" + syntax: -1}
           for syntax in ("active", "passive", "focus")},
        **{f"{syntax}_minus_active_for_{n}_names": {n + "_" + syntax: 1, n + "_active": -1}
           for n in ("old", "new") for syntax in ("passive", "focus")},
        **{f"name_by_{syntax}_relative_to_active": {"new_" + syntax: 1, "old_" + syntax: -1,
                                                   "new_active": -1, "old_active": 1}
           for syntax in ("passive", "focus")},
    }
    # All contrasts use identical bootstrap draws when their ordered base IDs/blocks match.
    output = {"passing_recipe": recipe, "per_seed_panel_scores": {}, "panel_means_and_ranges": {},
              "within_method_factors": {}, "candidate_pair_differences": {}}
    for method, runs in records.items():
        output["per_seed_panel_scores"][method] = {
            str(s): {p: public_summary(v) for p, v in runs[s].items()} for s in seeds}
        output["panel_means_and_ranges"][method] = {
            p: describe_rows([runs[s][p]["metrics"] for s in seeds]) for p in PANELS}
        metrics = {s: {p: runs[s][p]["metrics"] for p in PANELS} for s in seeds}
        output["within_method_factors"][method] = contrasts_by_seed(metrics, within_designs)
    good = []
    sensitive = []
    for reference in ("gpt", "ablation"):
        by_panel = {}
        for panel in PANELS:
            left = {s: records["candidate"][s][panel]["clusters"] for s in seeds}
            right = {s: records[reference][s][panel]["clusters"] for s in seeds}
            out = matched_pair_difference(left, right, seeds, cfg["bootstrap_reps"], cfg["bootstrap_seed"],
                                          cfg["transfer_advantage_pp"])
            by_panel[panel] = out
            if panel in PRIMARY:
                good.append(out["registered_pass"])
                sensitive.append(out["also_passes_mirror_block_sensitivity"])
        output["candidate_pair_differences"]["candidate_minus_" + reference] = by_panel
    output["primary"] = {"panels": list(PRIMARY), "mean_advantage_threshold_pp": cfg["transfer_advantage_pp"],
                         "passes_all_four_registered_contrasts": all(good),
                         "passes_all_mirror_block_sensitivity_checks": all(sensitive)}
    return output


def stage_dirs(root, stage):
    folder = root / "Experiments" / stage
    sets = [{p.parent.name for p in folder.glob("*/" + name)}
            for name in ("summary.json", "worlds.jsonl.gz", "pairs.jsonl.gz")]
    if sets[0] != sets[1] or sets[0] != sets[2]:
        raise ValueError(f"Incomplete committed {stage} scoring set")
    return sorted(sets[0])


def aggregate(root):
    cfg = read_json(root / "configs/round2.json")
    seeds, recipes = cfg["seeds"], cfg["recipe_priority"]
    if len(seeds) != 3 or set(recipes) != {"full-w1", "full-w32", "cut-w1", "cut-w32"}:
        raise ValueError("Unexpected design size")
    decision = read_json(root / "Experiments/gate-decision.json")
    raw = {p.parent.name: read_json(p) for p in sorted((root / "Experiments/runs").glob("*/summary.json"))}
    for tag, run in raw.items():
        if tag != run["id"]:
            raise ValueError(f"Training summary identity disagrees with directory {tag}")
    gates = {tag: load_stage(root, "gate", tag, raw[tag])["gate"] for tag in stage_dirs(root, "gate")}
    training = {tag: training_summary(run) for tag, run in raw.items()}
    gate_sets = {recipe: {r["seed"]: r for r in decision["gate"][recipe]} for recipe in recipes}
    shared = ("steps", "targets", "natural_targets", "role_digits", "lookup_digits", "target_hash",
              "schedule_hash", "init_sha256", "seal_sha256")
    cells, factorial_csv, truth = {}, [], {}
    for seed in seeds:
        cells[seed], truth[seed] = {}, {}
        budget = None
        for recipe in recipes:
            tag = f"gpt-{recipe}-s{seed}"
            score, resource = gates[tag], training[tag]
            observed = score["counts"]
            record = gate_sets[recipe][seed]
            checks = (observed["pair_correct"] == record["pair_correct"],
                      observed["lookup_correct"] == record["lookup_correct"],
                      record["roles_pass"] == (observed["pair_correct"] >= cfg["gate_required"]),
                      record["lookup_pass"] == (observed["lookup_correct"] >= cfg["lookup_reliable"]))
            if not all(checks):
                raise ValueError(f"Gate decision disagrees with raw committed rows for {tag}")
            stamps = {f:raw[tag][f] for f in shared}
            if (budget is not None and budget != stamps) or stamps != decision["paired_training"][str(seed)]:
                raise ValueError(f"Factorial optimizer budget/initialization not aligned in {tag}")
            budget = stamps
            truth[seed][recipe] = bool(record["roles_pass"])
            metrics = {**score["metrics"], "natural_val_nll": resource["natural_val_nll"],
                       "natural_val_ppl": resource["natural_val_ppl"]}
            cells[seed][recipe] = metrics
            factorial_csv.append({"run": tag, **resource, **observed, **score["metrics"]})
    passing = [r for r in recipes if all(truth[s][r] for s in seeds)]
    chosen = passing[0] if passing else None
    if chosen != decision["passing_recipe"] or passing != decision["all_passing_recipes"]:
        raise ValueError("Gate routing does not reproduce the preregistered priority")
    transfer_tags = stage_dirs(root, "transfer")
    transfer = None
    if chosen:
        expected = {f"{method}-{chosen}-s{s}" for method in METHODS for s in seeds}
        if set(transfer_tags) != expected or not expected <= set(gates):
            raise ValueError("Required transfer and its gate runs are incomplete")
        for s in seeds:
            runs = [raw[f"{m}-{chosen}-s{s}"] for m in METHODS]
            common = ("steps", "targets", "natural_targets", "role_digits", "lookup_digits", "target_hash", "schedule_hash", "seal_sha256")
            if any(any(run[k] != runs[0][k] for k in common) for run in runs):
                raise ValueError(f"Transfer comparison budget mismatch for seed {s}")
            if (runs[1]["init_sha256"], runs[1]["params"]) != (runs[2]["init_sha256"], runs[2]["params"]):
                raise ValueError(f"Candidate and ablation are not initialization-matched for seed {s}")
        stage = {tag: load_stage(root, "transfer", tag, raw[tag]) for tag in transfer_tags}
        transfer = transfer_report(stage, chosen, cfg)
    elif transfer_tags:
        raise ValueError("Transfer scores exist although no GPT setting passed")
    report = {
        "schema": "round2-factorial-analysis-v1",
        "units": {"rates": "Observed percentages use _pct. Contrasts between percentages use _pp (percentage points).",
                  "pair": "A case succeeds only when actor and patient are correct in each of its two swapped worlds.",
                  "world": "Both role answers correct in one story; lookup has its own accuracy.",
                  "errors": "same_person and swapped_role rates divide by the number of worlds.",
                  "probabilities": "The four-option NLL (natural log), summed multiclass Brier and top-choice ECE use the conditional distribution over cast digits 0..3. Ten ECE bins have equal width, left-closed; the last includes 1. ECE is given in percent. Roles pools actor/patient. All pools the three tasks. Option mass retains the full-vocabulary perspective.",
                  "natural": "Validation NLL and PPL come from the final checkpoint on the separate previous-round natural validation corpus.",
                  "factorial": "Full-minus-cut isolates context at fixed role weight. W32-minus-w1 isolates role weighting at fixed context. Interaction = (full32-full1) - (cut32-cut1). All differences are paired within seed.",
                  "bootstrap": "Average each base case's candidate-minus-control difference over the three fixed seeds. Percentile bounds resample matched base_pair_id (100) with replacement, holding both worlds, models and seeds together. A sensitivity analysis resamples the 50 equal-size sampling_block_id twins, always retaining both base cases. No row, seed or role question is treated as an independent case."},
        "design": {"seeds": seeds, "gate_pairs": cfg["gate_pairs"], "gate_required": cfg["gate_required"],
                   "lookup_required": cfg["lookup_reliable"], "bootstrap_reps": cfg["bootstrap_reps"],
                   "bootstrap_seed": cfg["bootstrap_seed"], "recipe_priority": recipes,
                   "stage_counts": {"training_runs": len(raw), "gate_runs": len(gates), "transfer_runs": len(transfer_tags)}},
        "gate_decision": decision, "matched_training_check": True,
        "factorial_by_recipe": {r: describe_rows([cells[s][r] for s in seeds]) for r in recipes},
        "factorial_contrasts": factorial_effects(cells),
        "gate_by_run": {tag: public_summary(v) for tag, v in gates.items()},
        "actual_training": training, "transfer": transfer,
        "provenance": {"analysis_source_sha256": digest(Path(__file__)),
                       "gate_decision_sha256": digest(root / "Experiments/gate-decision.json")},
    }
    st = io.StringIO(newline="")
    writer = csv.DictWriter(st, fieldnames=list(factorial_csv[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(factorial_csv)
    write_result(root / "Reports/factorial.csv", st.getvalue())
    write_result(root / "Reports/analysis.json", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"runs": len(raw), "factorial": len(factorial_csv), "passing_recipe": chosen,
                      "transfer_runs": len(transfer_tags),
                      "transfer_primary": transfer["primary"] if transfer else None}, ensure_ascii=False))
    return report


def self_test():
    def decision(gold, predicted):
        opts = {d: .7 if d == predicted else .1 for d in DIGITS}
        return {"probs": opts, "answer": gold, "predicted": predicted, "correct": gold == predicted,
                "predicted_name": ("Ada", "Bea", "Cy", "Dean")[int(predicted)], "nll": -math.log(opts[gold]), "valid_mass": .5}
    fixture = four_option([decision("0", "0"), decision("1", "0")])
    assert math.isclose(fixture["brier"], .72) and math.isclose(fixture["ece10_pct"], 20)
    assert math.isclose(fixture["nll"], -(math.log(.7) + math.log(.1)) / 2)
    worlds = []
    for i in (0, 1):
        d = {"actor": decision(str(i), "0"), "patient": decision(str(1-i), str(1-i)), "lookup": decision("2", "2")}
        worlds.append({"base_pair_id": "b", "pair_id": "p", "sampling_block_id": "x", "panel": "gate", "member": i,
                       "actor": ("Ada", "Bea")[i], "patient": ("Bea", "Ada")[i], "decisions": d,
                       "same_person_error": bool(i), "swapped_role_error": False, "lookup_correct": True,
                       "world_both_correct": not i})
    pair = {"base_pair_id": "b", "pair_id": "p", "sampling_block_id": "x", "panel": "gate",
            "members": [0, 1], "pair_correct": False}
    scored = summarize_panel(worlds, [pair], 1)
    assert (scored["metrics"]["pair_pct"], scored["metrics"]["world_pct"], scored["metrics"]["lookup_pct"],
            scored["counts"]["same_person_errors"]) == (0, 50, 100, 1)
    seeds = (17, 41, 73)
    cells = {s: {r: {"pair_pct": value} for r, value in
                 (("full-w32", 70), ("full-w1", 35), ("cut-w32", 30), ("cut-w1", 20))} for s in seeds}
    effects = factorial_effects(cells)
    assert effects["interaction_full_weight_gain_minus_cut_weight_gain"]["by_seed"]["41"]["pair_pp"] == 25
    assert effects["full_minus_cut_at_w32"]["across_three_paired_seeds"]["pair_pp"]["mean"] == 40
    left = {s: {str(j): (1, str(j // 2)) for j in range(4)} for s in seeds}
    right = {s: {str(j): (0, str(j // 2)) for j in range(4)} for s in seeds}
    result = matched_pair_difference(left, right, seeds, 512, 980, 5, expected_base=4, expected_blocks=2)
    assert result["registered_pass"] and result["also_passes_mirror_block_sensitivity"]
    assert result["base_case_bootstrap"]["lower95_pp"] == result["mirror_block_bootstrap"]["upper95_pp"] == 100
    same = matched_pair_difference(left, left, seeds, 512, 980, 5, expected_base=4, expected_blocks=2)
    assert not same["registered_pass"] and same["base_case_bootstrap"]["lower95_pp"] == 0
    print("Hand-calculated four-option NLL/Brier/ECE, two-world pair, factorial and mirrored bootstrap fixtures passed.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("self-test", "aggregate"))
    cli.add_argument("--root", type=Path, default=ROOT)
    args = cli.parse_args()
    if args.action == "self-test":
        self_test()
    else:
        aggregate(args.root)
