"""Reconcile round-three label, token, time, memory and board-energy receipts on CPU."""

import argparse
import csv
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
PHASES = ("lookup", "event", "transfer")
TASKS = ("lookup", "actor", "patient")
MAX_SAMPLE_GAP_S = 1.5


def check(condition, context):
    if not condition:
        raise ValueError(context)


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, body):
    data = body.encode("utf-8")
    if path.is_file() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def number(cell):
    try:
        n = float(cell)
        return n if math.isfinite(n) and n >= 0 else None
    except ValueError:
        return None


def telemetry(stream, device_count=1):
    """Keep the logger's time order; invalid lines interrupt adjacent observations."""
    first = last = previous = None
    windows = []
    peaks = [None]*4
    covered = joules = gap_s = without_power_s = 0.
    good = malformed = long_gaps = nonpositive = missing = integrated = 0
    for cells in csv.reader(stream, skipinitialspace=True):
        try:
            if len(cells) != 5:
                raise ValueError("unrecognized telemetry row")
            stamp = datetime.strptime(cells[0].strip(), "%Y/%m/%d %H:%M:%S.%f")
        except (ValueError, IndexError):
            malformed += 1
            previous = None
            continue
        values = [number(col) for col in cells[1:]]
        good += 1
        missing += int(values[0] is None)
        first = stamp if first is None else min(first, stamp)
        last = stamp if last is None else max(last, stamp)
        for i, value in enumerate(values):
            if value is not None and (peaks[i] is None or value > peaks[i]):
                peaks[i] = value
        if previous is not None and device_count == 1:
            prev_t, prev_w = previous
            delta = (stamp - prev_t).total_seconds()
            if delta > MAX_SAMPLE_GAP_S:
                long_gaps += 1
                gap_s += delta
            elif delta <= 0:
                nonpositive += 1
            elif prev_w is None or values[0] is None:
                without_power_s += delta
            else:
                joules += delta * (prev_w + values[0]) / 2
                covered += delta
                integrated += 1
                if windows and windows[-1][1] == prev_t:
                    windows[-1][1] = stamp
                else:
                    windows.append([prev_t, stamp])
        previous = (stamp, values[0])
    span = (last-first).total_seconds() if first is not None else None
    return {"sample_rows": good, "unparsed_rows": malformed, "missing_power_samples": missing,
            "device_count_at_freeze": device_count, "logger_local_first": first.isoformat() if first else None,
            "logger_local_last": last.isoformat() if last else None, "logger_span_s": span,
            "integrated_intervals": integrated, "energy_covered_s": covered, "covered_fraction_of_logger_span": covered/span if span else None,
            "coverage_windows_local": [[a.isoformat(), b.isoformat()] for a,b in windows],
            "gaps_above_threshold": long_gaps, "skipped_long_gap_s": gap_s, "skipped_missing_power_s": without_power_s,
            "nonpositive_intervals": nonpositive, "observed_board_energy_Wh": joules/3600 if integrated else None,
            "mean_board_watts_over_covered_intervals": joules/covered if covered else None,
            "peak_board_watts": peaks[0], "peak_utilization_pct": peaks[1], "peak_board_memory_MiB": peaks[2],
            "peak_temperature_C": peaks[3]}


def summarize_steps(steps):
    check(len(steps) >= 32 and [r["step"] for r in steps] == list(range(1, len(steps)+1)), "Discontinuous step receipts")
    check(all(r["train_s"] > 0 and r["prompt_tokens"] >= r["examples"] > 0 for r in steps), "Impossible step measurement")
    losses = [r["loss"] for r in steps]
    return {"steps": len(steps), "examples": sum(r["examples"] for r in steps),
            "prompt_tokens": sum(r["prompt_tokens"] for r in steps), "train_s": math.fsum(r["train_s"] for r in steps),
            "cuda_peak": max(r["cuda_peak"] for r in steps), "reserved_peak": max(r["reserved_peak"] for r in steps),
            "rss_peak": max(r["rss"] for r in steps), "loss_first": losses[0], "loss_last": losses[-1],
            "loss_first32": statistics.fmean(losses[:32]), "loss_last32": statistics.fmean(losses[-32:]),
            "accuracy_first32": statistics.fmean(r["accuracy"] for r in steps[:32]),
            "accuracy_last32": statistics.fmean(r["accuracy"] for r in steps[-32:]),
            "min_microbatch": min(r["microbatch"] for r in steps), "max_microbatch": max(r["microbatch"] for r in steps),
            "schedule_sha256": hashlib.sha256("".join(r["ordering_sha256"] for r in steps).encode("ascii")).hexdigest()}


def input_tokens(path, tokenizer):
    rows = lines(path)
    lengths = []
    for i in range(0, len(rows), 512):
        encoded = tokenizer.encode_batch([r["prompt"] for r in rows[i:i+512]], add_special_tokens=False)
        lengths.extend(len(entry.ids)+1 for entry in encoded)  # project.encode_prompt prepends one <eos>.
    by_id = dict(zip([r["id"] for r in rows], lengths))
    check(len(by_id) == len(rows), f"{path} has duplicate IDs")
    return {"items": len(rows), "prompt_tokens": sum(lengths), "sha256": sha(path), "length_by_id": by_id}


def read_training(root, path, cfg, devices, val_inputs):
    raw = read(path)
    tag, stage, seed, arm = (raw[k] for k in ("tag", "stage", "seed", "arm"))
    check(tag == path.parent.name == f"{stage}-{arm}-s{seed}", "Training run identity changed")
    steps_path, gpu_path = (root/"Logs"/(tag+suffix) for suffix in (".jsonl", "-gpu.csv"))
    trace = lines(steps_path)
    calc = summarize_steps(trace)
    for k in ("steps", "examples", "prompt_tokens", "cuda_peak", "reserved_peak", "rss_peak", "schedule_sha256"):
        check(calc[k] == raw[k], f"{tag} stepwise total disagrees for {k}")
    for k in ("loss_first32", "loss_last32", "train_s"):
        check(math.isclose(calc[k], raw[k], rel_tol=1e-10, abs_tol=1e-9), f"{tag} stepwise {k} mismatch")
    batch = cfg[stage+"_batch"]
    labels = {task: count*len(trace) for task,count in batch.items()}
    check(calc["steps"] == cfg[stage+"_steps"] and all(r["examples"] == sum(batch.values()) for r in trace), f"{tag} changes budget")
    curves = read(path.parent/"validation.json")
    check(curves[0] == {"step": 0, "tasks": raw["initial_val"]} and curves[-1] == {"step": raw["steps"], "tasks": raw["final_val"]},
          f"{tag} endpoint validation changed")
    for curve in curves:
        check(sum(v["total"] for v in curve["tasks"].values()) == val_inputs["items"], f"{tag} incomplete validation set")
    with gpu_path.open(encoding="utf-8-sig") as stream:
        gpu = telemetry(stream, devices)
    stats = {**calc, **{k:raw[k] for k in ("tag", "stage", "arm", "seed", "parameters", "backbone_params", "run_s", "cpu_s",
                 "initial_sha256", "initial_backbone_sha256", "final_sha256", "final_backbone_sha256", "weights_sha256",
                 "parent_weights_sha256", "seal_sha256", "started_or_resumed_utc", "ended_utc")}}
    stats.update({"weights_bytes": (root/"Models"/(tag+".pt")).stat().st_size,
                  "parent_training_tag": f"lookup-{arm}-s{seed}" if stage == "event" else None,
                  "head_parameters": raw["parameters"]-raw["backbone_params"], "labels_by_task": labels,
                  "raw_BPE_prompt_tokens": raw["prompt_tokens"]-raw["examples"],
                  "labels_per_training_s": raw["examples"]/calc["train_s"], "prompt_tokens_per_training_s": raw["prompt_tokens"]/calc["train_s"],
                  "initial_validation": raw["initial_val"], "final_validation": raw["final_val"],
                  "validation_passes": len(curves), "validation_steps": [c["step"] for c in curves],
                  "validation_label_exposures": val_inputs["items"]*len(curves), "validation_prompt_tokens": val_inputs["prompt_tokens"]*len(curves),
                  "board": gpu, "source_sha256": {"summary": sha(path), "steps": sha(steps_path), "gpu_csv": sha(gpu_path)}})
    check(math.isclose(stats["labels_per_training_s"], raw["examples_per_s"]) and
          math.isclose(stats["prompt_tokens_per_training_s"], raw["tokens_per_s"]), f"{tag} rate mismatch")
    return stats


def max_present(values):
    return max((x for x in values if x is not None), default=None)


def training_totals(rows):
    if not rows:
        return None
    sums = {k: sum(r[k] for r in rows) for k in ("examples", "steps", "prompt_tokens", "raw_BPE_prompt_tokens", "train_s", "run_s", "cpu_s",
                                                 "validation_passes", "validation_label_exposures", "validation_prompt_tokens", "weights_bytes")}
    sums.update({k:max(r[k] for r in rows) for k in ("cuda_peak", "reserved_peak", "rss_peak")})
    board = [r["board"] for r in rows]
    energies = [g["observed_board_energy_Wh"] for g in board if g["observed_board_energy_Wh"] is not None]
    covered = sum(g["energy_covered_s"] for g in board)
    spans = sum(g["logger_span_s"] or 0. for g in board)
    sums.update({"completed_runs": len(rows), "labels_by_task": {t:sum(r["labels_by_task"].get(t,0) for r in rows) for t in TASKS},
                 "labels_per_training_s": sums["examples"]/sums["train_s"], "prompt_tokens_per_training_s": sums["prompt_tokens"]/sums["train_s"],
                 "board": {"runs_with_integrable_power": len(energies), "observed_board_energy_Wh": sum(energies) if energies else None,
                           "energy_covered_s": covered, "sum_logger_spans_s": spans, "covered_fraction_of_logged_spans": covered/spans if spans else None,
                           "sum_skipped_long_gap_s": sum(g["skipped_long_gap_s"] for g in board),
                           "peak_board_watts": max_present(g["peak_board_watts"] for g in board),
                           "peak_board_memory_MiB": max_present(g["peak_board_memory_MiB"] for g in board),
                           "peak_temperature_C": max_present(g["peak_temperature_C"] for g in board)}})
    return sums


def read_prediction(path, stage, public, training, seal):
    rec = read(path)
    arm_seed = f"{rec['arm']}-s{rec['seed']}"
    origin = "lookup" if stage == "lookup" else "event"
    run = training[f"{origin}-{arm_seed}"]
    check(rec["stage"] == stage and path.parent.name == arm_seed and rec["training_stage"] == origin and
          rec["inputs_sha256"] == public["sha256"] and rec["weights_sha256"] == run["weights_sha256"] and
          rec["seal_sha256"] == seal and rec["count"] == public["items"] and
          rec["blind_sha256"] == sha(path.parent/"blind.jsonl.gz"), f"{stage}/{arm_seed} unpaired inference receipt")
    timing = rec["timings"]
    ids = sorted(public["length_by_id"])[:32]
    check(timing["batch1_samples"] == len(ids) and timing["batch_prediction_s"] > 0 and
          timing["model_load_to_commit_s"] >= timing["batch_prediction_s"] and timing["batch1_median_ms"] >= 0,
          "Invalid inference timing")
    return {"arm": rec["arm"], "seed": rec["seed"], "stage": stage, "checkpoint_tag": run["tag"],
            "device": rec["device"], "public_questions": rec["count"], "prompt_tokens": public["prompt_tokens"],
            "raw_BPE_prompt_tokens": public["prompt_tokens"]-public["items"],
            "latency_repeated_prompts": len(ids), "latency_repeated_prompt_tokens": sum(public["length_by_id"][i] for i in ids),
            **timing, "batch_questions_per_s": rec["count"]/timing["batch_prediction_s"],
            "batch_prompt_tokens_per_s": public["prompt_tokens"]/timing["batch_prediction_s"],
            "cuda_peak": rec["cuda_peak"], "reserved_peak": None, "rss_peak": None, "board_energy_Wh": None,
            "receipt_sha256": sha(path)}


def inference_totals(rows):
    if not rows:
        return None
    sums = {k: sum(r[k] for r in rows) for k in ("public_questions", "prompt_tokens", "raw_BPE_prompt_tokens",
            "latency_repeated_prompts", "latency_repeated_prompt_tokens", "batch_prediction_s", "model_load_to_commit_s")}
    latencies = [r["batch1_median_ms"] for r in rows]
    return {"completed_runs":len(rows), **sums, "batch_questions_per_s": sums["public_questions"]/sums["batch_prediction_s"],
            "batch_prompt_tokens_per_s": sums["prompt_tokens"]/sums["batch_prediction_s"],
            "range_of_run_batch1_medians_ms": {"min":min(latencies), "max":max(latencies)},
            "cuda_peak":max(r["cuda_peak"] for r in rows), "reserved_peak":None, "rss_peak":None, "board_energy_Wh":None}


def training_csv(rows):
    expanded = []
    for record in rows:
        row = {k:v for k,v in record.items() if not isinstance(v, (list,dict))}
        for t in TASKS:
            row[f"labels_{t}"] = record["labels_by_task"].get(t,0)
        for endpoint in ("initial_validation", "final_validation"):
            for t in TASKS:
                info = record[endpoint].get(t,{})
                for metric in ("correct", "total", "accuracy", "nll"):
                    row[f"{endpoint}_{t}_{metric}"] = info.get(metric)
        row.update({k:v for k,v in record["board"].items() if not isinstance(v,list)})
        expanded.append(row)
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(expanded[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(expanded)
    return buf.getvalue()


def aggregate(root):
    from tokenizers import Tokenizer
    root = root.resolve()
    cfg = read(root/"configs/round3.json")
    seal_path = root/"Experiments/freeze.json"
    freeze = read(seal_path)
    seal = sha(seal_path)
    devices = len(freeze["hardware"]["smi_name_driver_total_free_mib_sm"].splitlines())
    tokenizer = Tokenizer.from_file(str(root/"Data/tokenizer.json"))
    runs, predictions, phases = {}, {}, {}
    expected = {f"{arm}-s{seed}" for arm in cfg["arms"] for seed in cfg["seeds"]}
    for stage in PHASES:
        decision = read(root/"Experiments"/(stage+"-decision.json"))
        status = decision["status"]
        check(status in ("scored", "skipped_by_gate") and stage == decision["stage"], f"Incomplete {stage} decision")
        active = status == "scored"
        if stage != "transfer":
            run_paths = sorted((root/"Experiments/runs").glob(stage+"-*/summary.json"))
            check({p.parent.name.removeprefix(stage+"-") for p in run_paths} == (expected if active else set()), f"Partial training for {stage}")
            if active:
                val_inputs = input_tokens(root/"Data"/(stage+"_val.jsonl"), tokenizer)
                for path in run_paths:
                    row = read_training(root, path, cfg, devices, val_inputs)
                    parent = runs.get(row["parent_training_tag"])
                    check(row["seal_sha256"] == seal and sha(root/"Models"/(row["tag"]+".pt")) == row["weights_sha256"], "Training weight/source digest differs")
                    if stage == "event":
                        check(parent is not None and parent["weights_sha256"] == row["parent_weights_sha256"] and
                              parent["final_sha256"] == row["initial_sha256"] and parent["final_backbone_sha256"] == row["initial_backbone_sha256"],
                              "Incorrect event parent")
                    else:
                        check(row["parent_weights_sha256"] is None and parent is None, "Unexpected lookup parent")
                    runs[row["tag"]] = row
        receipt_paths = sorted((root/"Experiments"/stage).glob("*/receipt.json"))
        check({p.parent.name for p in receipt_paths} == (expected if active else set()), f"Partial inference for {stage}")
        stage_predictions = {}
        if active:
            public = input_tokens(root/"Data"/(stage+"_inputs.jsonl"), tokenizer)
            stage_predictions = {p.parent.name: read_prediction(p, stage, public, runs, seal) for p in receipt_paths}
        eval_sum = inference_totals(list(stage_predictions.values()))
        check((eval_sum["public_questions"] if eval_sum else 0) == decision["evaluation"]["public_rows_scored"], "Independent evaluation row-count mismatch")
        stage_training = [r for r in runs.values() if r["stage"] == stage]
        phases[stage] = {"status": status, "training": training_totals(stage_training),
                         "training_by_arm": {a:training_totals([r for r in stage_training if r["arm"] == a])
                                             for a in cfg["arms"]} if stage_training else None,
                         "inference": eval_sum, "inference_by_arm": {arm:inference_totals([r for r in stage_predictions.values() if r["arm"] == arm]) for arm in cfg["arms"]} if active else None}
        predictions[stage] = stage_predictions if active else None
    check({p.parent.name for p in (root/"Experiments/runs").glob("*/summary.json")} == set(runs), "Unexpected training run")
    ordered = [runs[f"{stage}-{arm}-s{s}"] for stage in ("lookup", "event") for arm in cfg["arms"] for s in cfg["seeds"] if f"{stage}-{arm}-s{s}" in runs]
    report = {"schema": "round3-resource-accounting-v1", "hardware_at_freeze": freeze["hardware"],
              "semantics": {
                  "labels": "Examples are terminal training digit labels, one per selected question per optimizer step; repeated epochs count. Validation exposures and blind predictions are separate.",
                  "tokens": "prompt_tokens counts nonpadding model inputs, including one prepended EOS per question. raw_BPE_prompt_tokens excludes that sentinel. Single-example latency probes reuse public prompts and do not create additional predictions.",
                  "rates": "All aggregate rates divide exposure totals by summed measured seconds. Train seconds sum synchronized optimizer steps. Per-run wall seconds also cover validation/checkpoints. Times sum across model runs, not end-to-end project elapsed time.",
                  "validation": "initial/final validation NLLs are conditional on four digits in every arm. Optimization loss spans the full vocabulary for vocab and four options for the three other arms.",
                  "inference": "Batch timing uses batches up to 64. The range describes per-run medians on 32 synchronized one-question repeats. Load-to-commit includes routine batch prediction, diagnostic repetition, and file writing/hashing. It excludes earlier public dataset preparation and subsequent CPU scoring. Predictor recorded allocated CUDA memory but no reserved/RSS, CPU-time or board-power trace.",
                  "energy": "Logged whole-board training-period power, including other GPU uses. Trapezoidal integral over two adjacent valid watt readings with 0 < dt <= 1.5 s. No idle subtraction/extrapolation/wall-plug measurement. Clock stamps are local to nvidia-smi. The logger lacks a device ID, so energy is calculated only if one board was listed at freeze.",
                  "memory": "CUDA allocated/reserved and process RSS use bytes. Training RSS is the largest optimizer-step sample. Board memory is nvidia-smi MiB. Peak metrics across rows are maxima."},
              "phases": phases, "all_training": training_totals(ordered),
              "all_blind_inference": inference_totals([r for items in predictions.values() if items for r in items.values()]),
              "training_by_run": runs, "inference_by_stage_and_run": predictions,
              "source_sha256": sha(Path(__file__)), "freeze_sha256": seal}
    write(root/"Reports/training.csv", training_csv(ordered))
    write(root/"Reports/resources.json", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"training_runs": len(ordered), "training_labels": report["all_training"]["examples"],
                      "official_inference_questions": report["all_blind_inference"]["public_questions"],
                      "stages": {stage:p["status"] for stage,p in phases.items()}}))
    return report


def self_test():
    fixture = io.StringIO("\n".join(f"2026/12/01 04:05:{s}, {p}, 73, 1200, 65" for s,p in (
        ("01.000", "20"), ("02.500", "40"), ("05.000", "100"), ("05.500", "60"), ("06.000", "N/A"), ("06.500", "80"))))
    board = telemetry(fixture)
    check(board["integrated_intervals"] == 2 and board["energy_covered_s"] == 2 and board["skipped_long_gap_s"] == 2.5 and
          board["skipped_missing_power_s"] == 1. and board["observed_board_energy_Wh"] == 85/3600 and
          board["mean_board_watts_over_covered_intervals"] == 42.5 and len(board["coverage_windows_local"]) == 2,
          "Failed trapezoid/gap fixture")
    fixture.seek(0)
    check(telemetry(fixture, device_count=2)["observed_board_energy_Wh"] is None, "Device identities conflated")
    trace = [{"step":i+1, "examples":4, "prompt_tokens":112, "train_s":.25, "loss":i+1, "accuracy":.5,
              "microbatch":4, "cuda_peak":10+i, "reserved_peak":100, "rss":40+i, "ordering_sha256":"x"} for i in range(40)]
    step = summarize_steps(trace)
    check((step["examples"], step["prompt_tokens"], step["train_s"], step["loss_first32"], step["loss_last32"], step["rss_peak"]) ==
          (160,4480,10.,16.5,24.5,79), "Failed step/timing fixture")
    train = {**step, "raw_BPE_prompt_tokens":4320, "run_s":12, "cpu_s":3, "validation_passes":2,
             "validation_label_exposures":16, "validation_prompt_tokens":448, "weights_bytes":120,
             "labels_by_task":{"lookup":160}, "board":board, "initial_validation":{}, "final_validation":{}}
    combined = training_totals([train,{**train, "train_s":30}])
    check(combined["labels_by_task"] == {"lookup":320, "actor":0, "patient":0} and
          combined["labels_per_training_s"] == 8 and combined["prompt_tokens_per_training_s"] == 224 and
          combined["board"]["observed_board_energy_Wh"] == 170/3600, "Incorrect training totals")
    csv_row = next(csv.DictReader(io.StringIO(training_csv([train]))))
    check(csv_row["labels_lookup"] == "160" and csv_row["initial_validation_actor_nll"] == "" and
          float(csv_row["observed_board_energy_Wh"]) == 85/3600, "CSV units or missing values changed")
    a = {"public_questions":10, "prompt_tokens":280, "raw_BPE_prompt_tokens":270, "latency_repeated_prompts":2,
         "latency_repeated_prompt_tokens":56, "batch_prediction_s":1., "model_load_to_commit_s":1.5, "cuda_peak":90, "batch1_median_ms":3.}
    agg = inference_totals([a,{**a, "batch_prediction_s":3., "model_load_to_commit_s":3.5, "batch1_median_ms":5.}])
    check(agg["batch_questions_per_s"] == 5 and agg["batch_prompt_tokens_per_s"] == 140 and
          agg["public_questions"] == 20 and agg["range_of_run_batch1_medians_ms"] == {"min":3., "max":5.}, "Incorrect weighted inference accounting")
    print("Hand-calculated board energy, missing measurements, step windows and weighted throughput passed.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("self-test", "aggregate"))
    cli.add_argument("--root", type=Path, default=ROOT)
    args = cli.parse_args()
    if args.action == "self-test":
        self_test()
    else:
        aggregate(args.root)
