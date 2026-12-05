"""Fit matched linear full-name probes on a trained GPT and its untrained initialization."""

import argparse
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

import psutil
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round_common import BASE, ROOT, load_model, make_model, read_json, read_rows, save_state, sha, weights_hash, write_json


ROLE_TASKS = ("actor", "patient")
UPDATES, BATCH_SIZE, LR = 256, 64, 0.01
READOUT_SEED, ORDER_SEED = 19031, 90221


def digest_rows(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    return digest.hexdigest()


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as out:
        if path.suffix == ".gz":
            stream = gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0)
        else:
            stream = out
        for row in rows:
            stream.write((json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode())
        if stream is not out:
            stream.close()
    os.replace(tmp, path)


def select_training(data, classes):
    selected = []
    index = {name: i for i, name in enumerate(classes)}
    for row in data:
        if row["task"] not in ROLE_TASKS or not set(row["cast"]) <= index.keys():
            continue
        cast = row["cast"]
        if len(cast) != 4 or len(set(cast)) != 4 or str(row["answer"]) not in {"0", "1", "2", "3"}:
            raise ValueError(f"Invalid four-candidate training label at {row['id']}")
        # The only supervisory transformation is de-indexing the existing answer.
        name = cast[int(row["answer"])]
        if name != row["target_name"]:
            raise ValueError(f"Inconsistent source label at {row['id']}")
        selected.append({"id": row["id"], "prompt": row["prompt"], "task": row["task"],
                         "class": index[name], "name": name})
    if len({r["id"] for r in selected}) != len(selected) or {r["name"] for r in selected} != set(classes):
        raise ValueError("Training rows must have unique IDs and contain all fixed name classes")
    return selected


def tokenize_prompts(tok, rows, max_context):
    eos = tok.token_to_id("<eos>")
    if eos is None:
        raise ValueError("Missing initial EOS used by the training presentation")
    encodings = tok.encode_batch([row["prompt"] for row in rows], add_special_tokens=False)
    encoded = []
    for row, item in zip(rows, encodings):
        prompt = row["prompt"]
        if not prompt.endswith("=") or not item.ids or 1 + len(item.ids) > max_context:
            raise ValueError(f"Invalid prompt length or terminal '=' at {row['id']}")
        if item.offsets[-1][1] != len(prompt) or item.offsets[-1][0] > len(prompt) - 1:
            raise ValueError(f"Final token omits '=' at {row['id']}")
        encoded.append([eos, *item.ids])
    return encoded


@torch.inference_mode()
def extract(model, tokens, pad, device):
    # Index only the hidden vector at each unpadded prompt's final token.
    result = torch.empty((len(tokens), model.cfg["width"]), dtype=torch.float32, device="cpu")
    order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
    current_indices = None
    captured = []

    def capture(_module, _inputs, hidden):
        row, last = current_indices
        captured.append(hidden[row, last].detach().to("cpu", dtype=torch.float32))

    hook = model.final_norm.register_forward_hook(capture)
    try:
        for pos in range(0, len(order), BATCH_SIZE):
            batch = order[pos:pos + BATCH_SIZE]
            size = len(tokens[batch[-1]])
            padded = [tokens[i] + [pad] * (size - len(tokens[i])) for i in batch]
            current_indices = (torch.arange(len(batch), device=device),
                               torch.tensor([len(tokens[i]) - 1 for i in batch], device=device))
            model(torch.tensor(padded, dtype=torch.long, device=device))
            if len(captured) != 1:
                raise RuntimeError("Expected one final layer-normalization output")
            result[batch] = captured.pop()
    finally:
        hook.remove()
    return result


def batch_schedule(n):
    generator = torch.Generator(device="cpu").manual_seed(ORDER_SEED)
    count = UPDATES * BATCH_SIZE
    order = torch.cat([torch.randperm(n, generator=generator) for _ in range(math.ceil(count / n))])
    return order[:count].reshape(UPDATES, BATCH_SIZE).contiguous()


def initialize_readout(width, classes):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(READOUT_SEED)
        return nn.Linear(width, classes)


def fit(train_x, labels, schedule, n_classes, device):
    center = train_x.mean(0)
    scale = train_x.std(0, unbiased=False).clamp_min(1e-6)
    x = ((train_x - center) / scale).to(device)
    y = torch.as_tensor(labels, device=device)
    head = initialize_readout(x.shape[1], n_classes)
    init_sha = weights_hash(head)
    head.to(device).train()
    optimizer = torch.optim.AdamW(head.parameters(), lr=LR, betas=(0.9, 0.999),
                                  eps=1e-8, weight_decay=0.01)
    for ids in schedule.to(device):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(head(x[ids]), y[ids])
        loss.backward()
        optimizer.step()
    return head.eval(), center, scale, init_sha


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_arm(model, arm, out, train_tokens, gate_tokens, training, shared_ids, classes, pad, device, schedule):
    clock = perf_counter()
    model.requires_grad_(False).eval()
    base_sha = weights_hash(model)
    process = psutil.Process()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    cpu_before = sum(process.cpu_times()[:2])
    sync(device)
    tick = perf_counter()
    train_x = extract(model, train_tokens, pad, device)
    extraction = perf_counter() - tick
    tick = perf_counter()
    with torch.enable_grad():
        head, center, scale, init_sha = fit(train_x, [r["class"] for r in training], schedule, len(classes), device)
    sync(device)
    fit_time = perf_counter() - tick
    tick = perf_counter()
    gate_x = extract(model, gate_tokens, pad, device)
    with torch.inference_mode():
        logits = head(((gate_x - center) / scale).to(device)).to("cpu", dtype=torch.float64)
        logs = logits.log_softmax(dim=-1)
    scoring_time = perf_counter() - tick
    if not torch.isfinite(logs).all() or weights_hash(model) != base_sha:
        raise RuntimeError("Nonfinite probabilities or changed frozen backbone")
    blind = [{"id": row_id, "predicted_name": classes[int(v.argmax())], "log_probs": v.tolist()}
             for row_id, v in zip(shared_ids, logs)]
    write_rows(out / "blind_predictions.jsonl.gz", blind)
    save_state(out / "readout.pt", {
        "arm": arm, "classes": classes, "head": {k: v.detach().cpu() for k, v in head.state_dict().items()},
        "center": center, "scale": scale, "backbone_sha256": base_sha, "init_head_sha256": init_sha,
        "final_head_sha256": weights_hash(head),
    })
    memory = process.memory_info()
    return blind, {
        "backbone_tensor_sha256": base_sha, "initial_head_sha256": init_sha,
        "final_head_sha256": weights_hash(head), "head_parameters": sum(p.numel() for p in head.parameters()),
        "backbone_parameters": sum(p.numel() for p in model.parameters()),
        "log_probability_precision": "float64 log-softmax of float32 readout logits",
        "feature_dtype": "float32", "train_feature_bytes": train_x.numel() * train_x.element_size(),
        "gate_feature_bytes": gate_x.numel() * gate_x.element_size(),
        "train_feature_seconds": extraction, "linear_fit_seconds": fit_time,
        "gate_features_and_readout_seconds": scoring_time, "arm_wall_seconds": perf_counter() - clock,
        "process_cpu_seconds": sum(process.cpu_times()[:2]) - cpu_before, "rss_end_bytes": memory.rss,
        "process_lifetime_peak_rss_bytes": getattr(memory, "peak_wset", None),
        "arm_peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "arm_peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
    }


def logsumexp(values):
    peak = max(values)
    return peak + math.log(sum(math.exp(value - peak) for value in values))


def score_blind(blind, key, classes):
    class_id = {name: i for i, name in enumerate(classes)}
    preds = {r["id"]: r for r in blind}
    if len(preds) != len(blind) or len(key) != len(preds) or {r["id"] for r in key} != preds.keys():
        raise ValueError("Blind prediction/key ID mismatch")
    groups, fields = {}, []
    for row in key:
        prediction = preds[row["id"]]
        cast, member, task = row["cast"], int(row["member"]), row["task"]
        if (len(cast) != 4 or len(set(cast)) != 4 or not set(cast) <= class_id.keys()
                or member not in (0, 1) or task not in (*ROLE_TASKS, "lookup") or str(row["answer"]) not in {"0", "1", "2", "3"}):
            raise ValueError(f"Invalid gate metadata at {row['id']}")
        target = cast[int(row["answer"])]
        if target != row["target_name"] or (task in ROLE_TASKS and target != row[task]):
            raise ValueError(f"Gold identity mismatch at {row['id']}")
        logs = prediction["log_probs"]
        if len(logs) != len(classes) or any(not math.isfinite(p) for p in logs) or abs(logsumexp(logs)) > 1e-7:
            raise ValueError(f"Invalid full-class probability vector at {row['id']}")
        called = classes[max(range(len(classes)), key=lambda i: logs[i])]
        if called != prediction["predicted_name"]:
            raise ValueError(f"Blind argmax mismatch at {row['id']}")
        cast_log_mass = logsumexp([logs[class_id[name]] for name in cast])
        raw_nll = -logs[class_id[target]]
        field = {
            "id": row["id"], "panel": row["panel"], "pair_id": row["pair_id"],
            "base_pair_id": row["base_pair_id"], "member": member, "task": task,
            "target_name": target, "predicted_name": called, "correct": called == target,
            "raw_nll": raw_nll, "cast_conditional_nll": raw_nll + cast_log_mass,
            "cast_mass": math.exp(cast_log_mass), "argmax_in_cast": called in cast,
        }
        grouped = groups.setdefault((row["panel"], row["pair_id"], member), {})
        if task in grouped:
            raise ValueError("Repeated task in a member")
        grouped[task] = field
        fields.append(field)

    members, pair_members = [], {}
    for (panel, pair_id, member), items in sorted(groups.items()):
        if items.keys() != {"actor", "patient", "lookup"}:
            raise ValueError("A gate member needs both role fields and a lookup")
        actor, patient = items["actor"], items["patient"]
        current = {
            "panel": panel, "pair_id": pair_id, "base_pair_id": actor["base_pair_id"], "member": member,
            "actor_correct": actor["correct"], "patient_correct": patient["correct"],
            "lookup_correct": items["lookup"]["correct"],
            "both_correct": actor["correct"] and patient["correct"],
            "same_person_prediction": actor["predicted_name"] == patient["predicted_name"],
            "actor_gold": actor["target_name"], "patient_gold": patient["target_name"],
            "actor_prediction": actor["predicted_name"], "patient_prediction": patient["predicted_name"],
        }
        members.append(current)
        pair_members.setdefault((panel, pair_id), []).append(current)
    pairs = []
    for (panel, pair_id), pair in sorted(pair_members.items()):
        if len(pair) != 2 or [m["member"] for m in pair] != [0, 1]:
            raise ValueError("Counterfactual pair lacks both members")
        a, b = pair
        if (a["actor_gold"], a["patient_gold"]) != (b["patient_gold"], b["actor_gold"]):
            raise ValueError("Counterfactual pair does not exchange the actor and patient")
        pairs.append({"panel": panel, "pair_id": pair_id, "base_pair_id": a["base_pair_id"],
                      "correct": a["both_correct"] and b["both_correct"],
                      "correct_fields": sum(m[t + "_correct"] for m in pair for t in ROLE_TASKS)})
    return fields, members, pairs


def summarize(fields, members, pairs):
    def field_metrics(group):
        return {
            "rows": len(group), "correct": sum(f["correct"] for f in group),
            "accuracy": mean(f["correct"] for f in group), "raw_name_nll": mean(f["raw_nll"] for f in group),
            "nll_given_four_cast_names": mean(f["cast_conditional_nll"] for f in group),
            "mean_probability_on_cast": mean(f["cast_mass"] for f in group),
            "argmax_in_cast_fraction": mean(f["argmax_in_cast"] for f in group),
        }
    roles = [f for f in fields if f["task"] in ROLE_TASKS]
    by_task = {k: field_metrics([f for f in fields if f["task"] == k]) for k in (*ROLE_TASKS, "lookup")}
    return {
        "roles": field_metrics(roles), "by_task": by_task,
        "worlds": len(members), "world_both_correct": sum(m["both_correct"] for m in members),
        "world_both_accuracy": mean(m["both_correct"] for m in members),
        "same_person_errors": sum(m["same_person_prediction"] for m in members),
        "pairs": len(pairs), "pair_correct": sum(p["correct"] for p in pairs),
        "pair_accuracy": mean(p["correct"] for p in pairs),
    }


def chance(size):
    p = 1 / size
    return {"field_accuracy": p, "both_roles_one_member": p ** 2, "four_roles_per_pair": p ** 4,
            "field_nll_nats": math.log(size)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    args = parser.parse_args()
    run_start = perf_counter()
    device = torch.device(args.device)
    checkpoint = (ROOT / args.checkpoint).resolve()
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    cfg, kind, backbone_seed = state["config"], state["kind"], state["seed"]
    del state
    if kind != "gpt":
        raise ValueError("This preregistered readout compares GPT with its matched untrained initialization")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    data = ROOT / "Data"
    training_receipt = read_json(ROOT / "Experiments/runs" / checkpoint.stem / "summary.json")
    checkpoint_sha = sha(checkpoint)
    if training_receipt["weights_sha256"] != checkpoint_sha or training_receipt["seed"] != backbone_seed:
        raise ValueError("Checkpoint disagrees with its training receipt")
    model, tok = load_model(checkpoint, args.device)
    roster_file = BASE / "Data/control/manifest.json"
    classes = sorted(read_json(roster_file)["seen_name_vocabulary"])
    if len(classes) != 32 or len(set(classes)) != 32 or any(len(tok.encode(" " + n).ids) != 1 for n in classes):
        raise ValueError("Expected 32 familiar full names with one space-prefixed token")
    training = select_training(read_rows(data / "train.jsonl"), classes)
    public = read_rows(data / "gate_inputs.jsonl")
    if any(set(row) != {"id", "prompt"} for row in public) or len({r["id"] for r in public}) != len(public):
        raise ValueError("Expected blind, uniquely identified public gate prompts")
    train_tokens = tokenize_prompts(tok, training, cfg["context"])
    gate_tokens = tokenize_prompts(tok, public, cfg["context"])
    gate_ids = [r["id"] for r in public]
    schedule = batch_schedule(len(training))
    path = ROOT / "Experiments/name_probe" / checkpoint.stem
    training_rows = [{k: r[k] for k in ("id", "task", "class", "name")} for r in training]
    write_json(path / "training_ids.json", training_rows)
    pad = tok.token_to_id("<pad>")
    if pad is None:
        raise ValueError("Tokenizer has no padding token")
    predictions, resources = {}, {}
    for arm in ("trained", "random"):
        if arm == "random":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(backbone_seed)
                model = make_model(cfg, kind).to(device).eval()
        expected_hash = training_receipt["final_sha256" if arm == "trained" else "init_sha256"]
        if weights_hash(model) != expected_hash:
            raise ValueError(f"{arm} backbone differs from its recorded tensor fingerprint")
        predictions[arm], resources[arm] = run_arm(
            model, arm, path / arm, train_tokens, gate_tokens, training, gate_ids, classes, pad, device, schedule)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if resources["trained"]["initial_head_sha256"] != resources["random"]["initial_head_sha256"]:
        raise RuntimeError("The two probe readouts started at different parameters")

    # The gate key is opened only after both blind, unrestricted predictions have been written.
    key = read_rows(data / "gate_key.jsonl")
    scores, pair_outcomes = {}, {}
    for arm in ("trained", "random"):
        fields, members, pairs = score_blind(predictions[arm], key, classes)
        write_rows(path / arm / "fields.jsonl", fields)
        write_rows(path / arm / "members.jsonl", members)
        write_rows(path / arm / "pairs.jsonl", pairs)
        scores[arm] = summarize(fields, members, pairs)
        pair_outcomes[arm] = {(r["panel"], r["pair_id"]): r["correct"] for r in pairs}
    tr, rand = scores["trained"], scores["random"]
    contingencies = {f"trained_{str(t).lower()}_random_{str(r).lower()}": 0 for t in (False, True) for r in (False, True)}
    for pair, value in pair_outcomes["trained"].items():
        other = pair_outcomes["random"][pair]
        name = f"trained_{str(value).lower()}_random_{str(other).lower()}"
        contingencies[name] += 1
    summary = {
        "checkpoint": checkpoint.name, "checkpoint_sha256": checkpoint_sha, "backbone_seed": backbone_seed,
        "classes": classes, "class_count": len(classes), "gate_panel": "familiar single-token names",
        "source_sha256": {p.name: sha(p) for p in (Path(__file__), data / "train.jsonl",
                          data / "gate_inputs.jsonl", data / "gate_key.jsonl", data / "tokenizer.json", roster_file)},
        "features": "prepend EOS exactly as in training; final frozen GPT LayerNorm at the token ending the public '=' prompt",
        "training": {
            "rows": len(training), "class_counts": {s: sum(r["name"] == s for r in training) for s in classes},
            "selected_ids_file_sha256": sha(path / "training_ids.json"), "id_and_label_sha256": digest_rows(training_rows),
            "selected_prompts_sha256": digest_rows([[r["id"], r["prompt"]] for r in training]),
            "unique_prompts": len({r["prompt"] for r in training}),
            "exact_train_gate_prompt_overlap": len({r["prompt"] for r in training} & {r["prompt"] for r in public}),
            "updates": UPDATES, "batch_size": BATCH_SIZE, "examples_seen": UPDATES * BATCH_SIZE,
            "optimizer": "AdamW", "lr": LR, "weight_decay": 0.01, "eps": 1e-8, "betas": [0.9, 0.999],
            "init_seed": READOUT_SEED, "permutation_seed": ORDER_SEED, "schedule_sha256": digest_rows(schedule.tolist()),
            "standardization": "per feature, selected train rows only, population std floored at 1e-6",
        },
        "metrics": scores, "resources": resources, "device": args.device, "torch": str(torch.__version__),
        "paired_trained_minus_random": {
            "role_accuracy": tr["roles"]["accuracy"] - rand["roles"]["accuracy"],
            "raw_name_nll": tr["roles"]["raw_name_nll"] - rand["roles"]["raw_name_nll"],
            "four_candidate_conditional_nll": tr["roles"]["nll_given_four_cast_names"] - rand["roles"]["nll_given_four_cast_names"],
            "member_both_accuracy": tr["world_both_accuracy"] - rand["world_both_accuracy"],
            "pair_accuracy": tr["pair_accuracy"] - rand["pair_accuracy"],
            "paired_four_field_counts": contingencies,
        },
        "uniform_independent_guesses": {"entire_roster": chance(len(classes)), "four_cast_names": chance(4)},
        "interpretation": "Positive paired accuracy or negative paired NLL favors trained features with the same supervised head. Lookup is a transfer diagnostic; both probes trained on actor/patient identity labels. Native next-token binding is evaluated separately.",
        "probability_units": "natural log per requested field; raw NLL normalizes over all 32 names, secondary NLL only over the supplied four",
        "wall_seconds": perf_counter() - run_start,
    }
    write_json(path / "summary.json", summary)
    print(json.dumps({"checkpoint": checkpoint.name, "pairs": tr["pairs"], "trained_correct": tr["pair_correct"],
                      "random_correct": rand["pair_correct"]}, ensure_ascii=True))


if __name__ == "__main__":
    main()
