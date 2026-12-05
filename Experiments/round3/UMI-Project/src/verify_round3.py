"""Independent CPU reconstruction of round-three training budgets, gates and saved-weight inference."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readouts import MatchModel

ROOT = Path(__file__).resolve().parents[1]
PARENT_HASHES = {"round1": "e8a1bf1b4b5a4a074de7d730cf79b97e9918b9694e967b4bfe6e84c748ff496e",
                 "round2": "5515c9482fe178a71b78bee0167358ba868a8db8169605de3a889c14c19a68da"}
PANELS = {"lookup": ("lookup", "permuted", "remapped"), "event": ("active",),
          "transfer": ("old_active", "new_active", "old_passive", "new_passive", "old_focus", "new_focus")}
TASKS = ("lookup", "actor", "patient")
ARMS = ("vocab", "digits", "content", "position")
ATOL, RTOL = 5e-5, 1e-4  # FP32 CPU v. CUDA; every argmax must also agree exactly.


def require(condition, context):
    if not condition:
        raise ValueError(context)


def equal(actual, expected, context):
    if actual != expected:
        raise ValueError(f"{context}: observed {actual!r}, expected {expected!r}")


def fields(source, expected, context):
    for name, value in expected.items():
        equal(source[name], value, context+"/"+name)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream]


def index(items, context):
    by_id = {row["id"]: row for row in items}
    require(len(by_id) == len(items) and by_id and all(isinstance(k, str) and k for k in by_id), context)
    return by_id


def state_digest(state):
    h = hashlib.sha256()
    for key, value in state.items():
        h.update(key.encode("utf-8"))
        h.update(value.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def frozen_sources(root):
    path = root/"Experiments/freeze.json"
    seal = read(path)
    equal(seal["parents"], PARENT_HASHES, "parent fingerprints before training")
    required = {"configs/round3.json", "Experiments/protocol.md", "Data/tokenizer.json",
                "Data/manifest.json", "Data/schema.md", "src/train.py", "src/project.py", "src/predict.py",
                "src/score_round.py", "src/readouts.py", "src/backbone.py", "src/make_data.py", "src/freeze.py",
                "src/test_inputs.py", "src/test_readouts.py", "src/test_score.py"}
    required.update("Data/"+stage+"_"+part+".jsonl" for stage in ("lookup", "event") for part in ("train", "val"))
    required.update("Data/"+stage+"_"+part+".jsonl" for stage in PANELS for part in ("inputs", "key"))
    require(required <= seal["files"].keys(), "essential data or code absent from round-three freeze")
    for name, expected in seal["files"].items():
        target = (root/name).resolve()
        require(target.is_relative_to(root.resolve()), "seal path outside package: "+name)
        equal(digest(target), expected, "frozen/"+name)
    return {"sha256": digest(path), "files_checked": len(seal["files"]), "files": seal["files"]}


def parent_package(root, expected):
    manifest = root/"MANIFEST.sha256"
    equal(digest(manifest), expected, "prior release manifest "+str(manifest))
    registered = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        checksum, name = line.split("  ", 1)
        require(name not in registered and re.fullmatch("[0-9a-f]{64}", checksum), "malformed parent manifest")
        registered[name] = checksum
    actual = {p.relative_to(root).as_posix(): p for p in root.rglob("*")
              if p.is_file() and p != manifest and "__pycache__" not in p.parts}
    require(set(registered) == set(actual), "prior release file inventory changed: "+str(root))
    for name, file in actual.items():
        equal(digest(file), registered[name], "prior release file "+name)
    return {"manifest_sha256": expected, "files_rehashed": len(actual),
            "bytes_rehashed": sum(p.stat().st_size for p in actual.values())}


def training_references(cfg, stage, train, tok):
    """Build a complete per-task stream by concatenating independently seeded whole-epoch permutations."""
    index(train, stage+"/train IDs")
    lengths = np.array([1+len(x.ids) for x in tok.encode_batch([row["prompt"] for row in train], add_special_tokens=False)])
    require(lengths.max() <= cfg["context"], "training context overflow")
    counts = cfg[stage+"_batch"]
    steps = cfg[stage+"_steps"]
    groups = {task: np.array([i for i,r in enumerate(train) if r["task"] == task], dtype="<i8") for task in counts}
    require(sum(map(len, groups.values())) == len(train), "unexpected task in training data")
    reference = {}
    for seed in cfg["seeds"]:
        streams = []
        for task, count in counts.items():
            needed = count*steps
            require(len(groups[task]) and count > 0, "missing supervised task: "+task)
            epochs = math.ceil(needed/len(groups[task]))
            permutations = [np.random.default_rng([seed, 17093, TASKS.index(task), epoch]).permutation(groups[task])
                            for epoch in range(epochs)]
            streams.append(np.concatenate(permutations)[:needed].reshape(steps, count))
        order = np.concatenate(streams, axis=1)
        hashes = [hashlib.sha256(batch.astype("<i8", copy=False).tobytes()).hexdigest() for batch in order]
        reference[seed] = {"step_hashes": hashes, "lengths": lengths[order].sum(1).tolist(),
                           "schedule_sha256": hashlib.sha256("".join(hashes).encode("ascii")).hexdigest(),
                           "examples_per_update": sum(counts.values()), "steps": steps,
                           "supervised_by_task": {k: steps*n for k,n in counts.items()}}
    return reference


def seeded_model(cfg, arm, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return MatchModel(cfg, arm).cpu().float().eval()


def load_state(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def optimizer_steps(optimizer, model, steps):
    parameters = list(model.parameters())
    groups = [[p for p in parameters if p.ndim >= 2], [p for p in parameters if p.ndim < 2]]
    ids = []
    equal(len(optimizer["param_groups"]), len(groups), "AdamW groups")
    for saved, expected in zip(optimizer["param_groups"], groups):
        equal(len(saved["params"]), len(expected), "AdamW parameters by weight-decay group")
        for serial, param in zip(saved["params"], expected):
            entry = optimizer["state"][serial]
            equal(entry["step"].item(), steps, "AdamW final parameter step")
            for name in ("exp_avg", "exp_avg_sq"):
                moment = entry[name]
                require(moment.shape == param.shape and moment.dtype == torch.float32
                        and torch.isfinite(moment).all().item(), "invalid optimizer moment: "+name)
            require((entry["exp_avg_sq"] >= 0).all().item(), "negative AdamW second moment")
            ids.append(serial)
    require(len(set(ids)) == len(ids) and set(ids) == set(optimizer["state"]), "AdamW state population")
    return len(ids)


def audit_training(root, cfg, seal, stage, arm, seed, ref, parent):
    steps, batch = ref["steps"], ref["examples_per_update"]
    tag = f"{stage}-{arm}-s{seed}"
    folder = root/"Experiments/runs"/tag
    file = root/"Models"/(tag+".pt")
    logged = rows(root/"Logs"/(tag+".jsonl"))
    equal(len(logged), steps, tag+" logged steps")
    total_tokens = sum(ref["lengths"])
    for i, log in enumerate(logged):
        fields(log, {"step": i+1, "examples": batch, "prompt_tokens": ref["lengths"][i],
                     "ordering_sha256": ref["step_hashes"][i]}, tag+f"/update-{i+1}")
        require(all(math.isfinite(log[k]) and log[k] >= 0 for k in ("loss", "grad_norm", "lr"))
                and 0 <= log["accuracy"] <= 1 and log["train_s"] > 0, tag+" invalid measurement")
    model = seeded_model(cfg, arm, seed)
    if parent is None:
        initial = state_digest(model.state_dict())
        initial_backbone = state_digest(model.backbone.state_dict())
        parent_weight = None
    else:
        initial = parent["final_sha256"]
        initial_backbone = parent["final_backbone_sha256"]
        parent_weight = parent["weights_sha256"]
    config = read(folder/"configuration.json")
    fields(config, {"tag": tag, "arm": arm, "stage": stage, "seed": seed, "cfg": cfg, "steps": steps,
                    "seal_sha256": seal["sha256"], "parent_weights_sha256": parent_weight,
                    "train_sha256": seal["files"][f"Data/{stage}_train.jsonl"],
                    "val_sha256": seal["files"][f"Data/{stage}_val.jsonl"]}, tag+"/configuration")
    final = load_state(file)
    fields(final, {"arm": arm, "stage": stage, "seed": seed, "step": steps, "config": cfg,
                   "seal_sha256": seal["sha256"], "tokenizer_sha256": seal["files"]["Data/tokenizer.json"]}, tag+"/weights")
    model.load_state_dict(final["model"], strict=True)
    require(all(p.dtype == torch.float32 and torch.isfinite(p).all().item() for p in model.parameters()),
            tag+" non-finite/non-FP32 model")
    weight_hash = digest(file)
    expected = {"tag": tag, "arm": arm, "stage": stage, "seed": seed, "steps": steps, "examples": steps*batch,
                "prompt_tokens": total_tokens, "schedule_sha256": ref["schedule_sha256"], "seal_sha256": seal["sha256"],
                "parent_weights_sha256": parent_weight, "initial_sha256": initial, "initial_backbone_sha256": initial_backbone,
                "final_sha256": state_digest(model.state_dict()), "final_backbone_sha256": state_digest(model.backbone.state_dict()),
                "weights_sha256": weight_hash, "parameters": sum(p.numel() for p in model.parameters()),
                "backbone_params": sum(p.numel() for p in model.backbone.parameters())}
    require(initial != expected["final_sha256"], tag+" final state identical to starting state")
    recorded = read(folder/"summary.json")
    fields(recorded, expected, tag+"/summary")
    resume = load_state(folder/"resume.pt")
    fields(resume, {"tag": tag, "step": steps, "seal_sha256": seal["sha256"]}, tag+"/resume")
    equal(state_digest(resume["model"]), expected["final_sha256"], tag+" resumed/final tensors")
    require(resume["history"] == logged, tag+" resumed history differs from log")
    curves = read(folder/"validation.json")
    require(curves == resume["curves"], tag+" resumed validation history")
    equal([r["step"] for r in curves], sorted({0, steps, *range(cfg["validate_every"], steps+1, cfg["validate_every"])}),
          tag+" validation steps")
    fields(recorded, {"initial_val": curves[0]["tasks"], "final_val": curves[-1]["tasks"]}, tag+"/validation")
    states = optimizer_steps(resume["optimizer"], model, steps)
    return {**expected, "optimizer_states_checked": states, "optimizer_step_per_parameter": steps,
            "supervised_examples_by_task": ref["supervised_by_task"],
            "optimizer_log_sha256": digest(root/"Logs"/(tag+".jsonl")), "resume_sha256": digest(folder/"resume.pt")}


def independent_scores(stage, public, key, blind, case_count):
    require(set(public) == set(key) == set(blind), "blind/key/public ID populations differ")
    cases = {p: defaultdict(dict) for p in PANELS[stage]}
    for ident in sorted(key):
        prob = blind[ident]["probs"]
        require(isinstance(prob, list) and len(prob) == 4 and all(type(x) in (int, float) and
                math.isfinite(x) and 0 <= x <= 1 for x in prob) and abs(math.fsum(prob)-1) <= 2e-6,
                "invalid four-digit probabilities "+ident)
        require(set(public[ident]) == {"id", "prompt"}, "unexpected fields in public data")
        row = key[ident]
        panel, case_id, member, task = (row[k] for k in ("panel","case_id","member","task"))
        require(panel in cases and type(member) is int and task in TASKS and row["answer"] in tuple("0123"),
                "invalid sealed key row: "+ident)
        case = cases[panel][case_id]
        require((member, task) not in case, "duplicate sealed case member/task")
        guess = prob.index(max(prob))
        case[member, task] = (guess, int(row["answer"]))
    counts = {}
    reference_ids = None
    for panel, group in cases.items():
        equal(len(group), case_count, panel+" case denominator")
        if reference_ids is not None:
            require(set(group) == reference_ids, "case not aligned across panels")
        reference_ids = set(group)
        total = {"cases": len(group), "items": sum(map(len, group.values()))}
        tasks = ("lookup",) if stage == "lookup" else TASKS
        members = (0,) if stage == "lookup" else (0, 1)
        expected = {(m,t) for m in members for t in tasks}
        for task in tasks:
            total[task+"_correct"] = total[task+"_total"] = 0
        if stage != "lookup":
            total.update(pairs=len(group), pair_correct=0, worlds=len(group)*2, world_both_correct=0,
                         same_person_errors=0, swapped_role_errors=0)
        for case_id, decisions in group.items():
            require(decisions.keys() == expected, f"incomplete {panel}/{case_id}")
            full_members = []
            for m in members:
                for t in tasks:
                    predicted, gold = decisions[m,t]
                    total[t+"_total"] += 1
                    total[t+"_correct"] += predicted == gold
                if stage != "lookup":
                    actor, actor_gold = decisions[m,"actor"]
                    patient, patient_gold = decisions[m,"patient"]
                    other = 1-m
                    require(actor_gold != patient_gold and actor_gold == decisions[other,"patient"][1]
                            and patient_gold == decisions[other,"actor"][1], "sealed roles failed to exchange")
                    both = actor == actor_gold and patient == patient_gold
                    total["same_person_errors"] += actor == patient
                    total["swapped_role_errors"] += actor == patient_gold and patient == actor_gold
                    total["world_both_correct"] += both
                    full_members.append(both)
            if stage != "lookup":
                total["pair_correct"] += all(full_members)
        counts[panel] = total
    return counts


def encode_cpu(prompt, tok, context):
    """Reconstruct printed digit columns and the whole body directly from raw BPE offsets."""
    header, newline, body = prompt.partition("\n")
    require(newline and header.startswith("Cast: ") and header.endswith(".") and body.endswith("="), "CPU input form")
    encoding = tok.encode(prompt, add_special_tokens=False)
    cast = {}
    for m in re.finditer(r"([0-3]) ([A-Za-z]+)(?=,|\.)", header):
        left, right = m.span(2)
        hits = [i for i,(a,b) in enumerate(encoding.offsets) if a < right and b > left]
        require(len(hits) == 1 and tok.decode([encoding.ids[hits[0]]]).strip() == m[2], "CPU single-name token")
        cast[int(m[1])] = hits[0]+1
    require(set(cast) == {0,1,2,3} and len(set(cast.values())) == 4, "CPU distinct printed cast entries")
    sequence = [tok.token_to_id("<eos>"), *encoding.ids]
    # No padding is needed to replay a single prompt's causal prefix.
    require(len(sequence) <= context and tok.decode([sequence[-1]]) == "=", "CPU context/terminal token")
    mask = [False]+[left >= len(header)+1 and right > left for left,right in encoding.offsets]
    require(mask[-1] and not any(mask[i] for i in cast.values()), "CPU whole-body mask")
    digits = [tok.encode(str(i), add_special_tokens=False).ids for i in range(4)]
    require(all(len(x) == 1 for x in digits) and len({x[0] for x in digits}) == 4, "CPU digit tokenization")
    for i in range(4):
        require(tok.encode(prompt+str(i), add_special_tokens=False).ids == encoding.ids+digits[i],
                "CPU prompt to digit boundary changed")
    return (torch.tensor([sequence]), torch.tensor([len(sequence)-1]), torch.tensor([[cast[i] for i in range(4)]]),
            torch.tensor([mask], dtype=torch.bool), torch.tensor([x[0] for x in digits]))


@torch.inference_mode()
def cpu_replay(model, args, arm, predictions, ident):
    output, full = model(*args, return_aux=True)
    digit_ids = args[-1]
    selected = output[:, digit_ids] if arm == "vocab" else output
    p = selected.double().softmax(1)[0].tolist()
    ref = predictions[ident]
    saved = ref["probs"]
    require(len(saved) == 4 and all(math.isclose(x,y,abs_tol=ATOL,rel_tol=RTOL) for x,y in zip(p, saved)),
            f"{ident}: CPU probabilities {p!r} differ from committed {saved!r}")
    chosen = p.index(max(p))
    equal(chosen, saved.index(max(saved)), "CPU digit argmax "+ident)
    mass, unrestricted = None, None
    if full is not None:
        mass = min(1., full.double().softmax(1)[0, digit_ids].sum().item())
        unrestricted = int(full[0].argmax().item())
        require(isinstance(ref["valid_mass"], (float,int)) and math.isclose(mass,ref["valid_mass"],rel_tol=RTOL,abs_tol=ATOL),
                "CPU unconditional option mass "+ident)
    else:
        equal(ref["valid_mass"], None, "CPU matching-head mass "+ident)
    equal(unrestricted, ref["unrestricted_token"], "CPU unrestricted argmax "+ident)
    return {"id": ident, "argmax": chosen, "unrestricted_token": unrestricted, "valid_mass": mass,
            "saved_four_probabilities": saved, "cpu_four_probabilities": p,
            "maximum_absolute_probability_error": max(abs(x-y) for x,y in zip(p,saved))}


def proposed_gate(stage, panels, cfg):
    if stage == "transfer":
        return None
    panel, metric, denom = ("lookup", "lookup_correct", "lookup_total") if stage == "lookup" else ("active", "pair_correct", "pairs")
    num, count = panels[panel][metric], panels[panel][denom]
    required = cfg[stage+"_required"]
    return {"panel": panel, "metric": metric, "correct": num, "total": count, "required": required, "passed": num >= required}


def audit_evaluation(root, cfg, seal, stage, train, tok):
    inputs_file = root/"Data"/f"{stage}_inputs.jsonl"
    public = index(rows(inputs_file), "invalid public IDs")
    training_stage = "lookup" if stage == "lookup" else "event"
    stage_folder = root/"Experiments"/stage
    tags = {f"{arm}-s{seed}" for arm in cfg["arms"] for seed in cfg["seeds"]}
    equal({x.name for x in stage_folder.iterdir() if x.is_dir()}, tags, stage+" blind run set")
    receipts = {}
    for arm in cfg["arms"]:
        for seed in cfg["seeds"]:
            tag = f"{arm}-s{seed}"
            folder = stage_folder/tag
            receipt = read(folder/"receipt.json")
            training = train[f"{training_stage}-{tag}"]
            fields(receipt, {"stage": stage, "training_stage": training_stage, "arm": arm, "seed": seed,
                             "inputs_sha256": seal["files"][f"Data/{stage}_inputs.jsonl"], "count": len(public),
                             "weights_sha256": training["weights_sha256"], "seal_sha256": seal["sha256"],
                             "weights_file": training["tag"]+".pt", "tokenizer_sha256": seal["files"]["Data/tokenizer.json"],
                             "predictor_sha256": seal["files"]["src/predict.py"],
                             "blind_sha256": digest(folder/"blind.jsonl.gz")}, stage+"/"+tag+"/committed")
            receipts[tag] = receipt
    key = index(rows(root/"Data"/f"{stage}_key.jsonl"), "invalid sealed key IDs")
    # Sample by opaque ID before using the correctness or confidence of any run.
    sample = min(public, key=lambda i: hashlib.sha256(("round3-cpu-replay/"+stage+"/"+i).encode()).digest())
    args = encode_cpu(public[sample]["prompt"], tok, cfg["context"])
    scores, passing = {}, []
    for arm in cfg["arms"]:
        seed_passes = []
        for seed in cfg["seeds"]:
            tag = f"{arm}-s{seed}"
            folder = stage_folder/tag
            receipt = receipts[tag]
            equal(receipt["digit_token_ids"], args[-1].tolist(), stage+"/"+tag+" four digit IDs")
            blind = index(rows(folder/"blind.jsonl.gz"), "invalid prediction IDs")
            n = cfg["lookup_count"] if stage == "lookup" else cfg["event_count"]
            panels = independent_scores(stage, public, key, blind, n)
            summary = read(folder/"summary.json")
            fields(summary, {"stage": stage, "arm": arm, "seed": seed, "inputs_sha256": receipt["inputs_sha256"],
                             "weights_sha256": receipt["weights_sha256"], "blind_sha256": receipt["blind_sha256"],
                             "key_sha256": seal["files"][f"Data/{stage}_key.jsonl"],
                             "scorer_sha256": seal["files"]["src/score_round.py"]}, stage+"/"+tag+" score provenance")
            for artifact, expect in summary["artifact_sha256"].items():
                file = (folder/artifact).resolve()
                require(file.is_relative_to(folder.resolve()), "invalid scoring artifact path")
                equal(digest(file), expect, "score artifact "+str(file))
            equal(set(summary["panels"]), set(panels), stage+"/"+tag+" scored panels")
            for panel, expected in panels.items():
                fields(summary["panels"][panel], expected, f"{stage}/{tag}/{panel}")
            gate = proposed_gate(stage, panels, cfg)
            if gate is None:
                equal(summary["primary"], None, stage+"/"+tag+" descriptive-only transfer")
            else:
                fields(summary["primary"], gate, stage+"/"+tag+" gate")
                seed_passes.append(gate["passed"])
            state = load_state(root/"Models"/receipt["weights_file"])
            model = seeded_model(cfg, arm, seed)
            model.load_state_dict(state["model"], strict=True)
            replay = cpu_replay(model, args, arm, blind, sample)
            scores[tag] = {"panels": panels, "primary": gate, "cpu_replay": replay,
                           "committed_blind_sha256": receipt["blind_sha256"],
                           "scoring_summary_sha256": digest(folder/"summary.json")}
        if seed_passes and all(seed_passes):
            passing.append(arm)
    decision_file = root/"Experiments"/(stage+"-decision.json")
    decision = read(decision_file)
    fields(decision, {"passing_arms": passing, "status": "scored", "stage": stage,
                      "summary_sha256": {tag: v["scoring_summary_sha256"] for tag,v in scores.items()},
                      "primary_by_run": {tag: v["primary"] for tag,v in scores.items()}},
           stage+" independently reconstructed arm gate")
    return {"passing_arms": passing, "decision_sha256": digest(decision_file), "checkpoint_runs": scores,
            "public_ids": len(public), "deterministic_cpu_sample": sample}, decision


def skipped(root, stage):
    folder = root/"Experiments"/stage
    require(not list(folder.glob("*/blind.jsonl.gz")) and not list(folder.glob("*/summary.json")),
            "untriggered stage has score or prediction products: "+stage)
    path = root/"Experiments"/(stage+"-decision.json")
    if path.exists():
        fields(read(path), {"stage": stage, "status": "skipped_by_gate", "passing_arms": [], "joint_eligible_arms": []},
               stage+" skipped gate")
    return {"status": "skipped_by_gate", "passing_arms": [], "checkpoint_runs": {},
            "decision_sha256": digest(path) if path.exists() else None}


def verify(root=ROOT):
    from project import save_json

    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    seal = frozen_sources(root)
    cfg = read(root/"configs/round3.json")
    equal(tuple(cfg["arms"]), ARMS, "four registered arms")
    equal(cfg["seeds"], [17,41,73], "three registered seeds")
    tok = Tokenizer.from_file(str(root/"Data/tokenizer.json"))
    training, scoring, init_by_seed, budgets, decision_hashes = {}, {}, {}, {}, {}
    for stage in ("lookup", "event"):
        if stage == "event" and not scoring["lookup"]["passing_arms"]:
            scoring[stage] = skipped(root, stage)
            continue
        refs = training_references(cfg, stage, rows(root/"Data"/(stage+"_train.jsonl")), tok)
        for seed in cfg["seeds"]:
            group = {}
            for arm in cfg["arms"]:
                short = f"{arm}-s{seed}"
                parent = None if stage == "lookup" else training["lookup-"+short]
                run = audit_training(root, cfg, seal, stage, arm, seed, refs[seed], parent)
                training[run["tag"]] = group[arm] = run
            paired = {tuple(rec[k] for k in ("steps", "examples", "prompt_tokens", "schedule_sha256"))
                      for rec in group.values()}
            equal(len(paired), 1, f"{stage}-s{seed} paired budgets")
            budgets[f"{stage}-s{seed}"] = dict(zip(("steps", "examples", "prompt_tokens", "schedule_sha256"), paired.pop()))
            if stage == "lookup":
                backbones = {rec["initial_backbone_sha256"] for rec in group.values()}
                equal(len(backbones), 1, f"seed {seed} common random backbone")
                equal(group["vocab"]["initial_sha256"], group["digits"]["initial_sha256"], f"seed {seed} tied output initialization")
                equal(group["content"]["initial_sha256"], group["position"]["initial_sha256"], f"seed {seed} matched readout initialization")
                init_by_seed[str(seed)] = {"backbone_sha256": backbones.pop(), "vocab_and_digits_sha256": group["vocab"]["initial_sha256"],
                                           "content_and_position_sha256": group["content"]["initial_sha256"]}
            print(f"{stage} seed {seed}: training and optimizer records checked.", flush=True)
        report, decision = audit_evaluation(root, cfg, seal, stage, training, tok)
        if stage == "event":
            joint = [a for a in ARMS if a in scoring["lookup"]["passing_arms"] and a in report["passing_arms"]]
            equal(decision["joint_eligible_arms"], joint, "event/lookup gate intersection")
        scoring[stage] = {"status": "scored", **report}
        decision_hashes[stage] = report["decision_sha256"]
    joint = [a for a in ARMS if a in scoring["lookup"]["passing_arms"] and a in scoring["event"]["passing_arms"]]
    if joint:
        report, decision = audit_evaluation(root, cfg, seal, "transfer", training, tok)
        equal(decision["joint_eligible_arms"], joint, "transfer eligibility")
        fields(decision["training"], {"source_stage": "event", "new_models": 0}, "transfer has no separate training")
        scoring["transfer"] = {"status": "scored", **report}
    else:
        scoring["transfer"] = skipped(root, "transfer")
    model_files = {p.stem for p in (root/"Models").glob("*.pt")}
    run_dirs = {p.name for p in (root/"Experiments/runs").iterdir() if p.is_dir()}
    require(model_files == run_dirs == set(training), "unexpected/missing run folder or trained model")
    require(len({g["backbone_sha256"] for g in init_by_seed.values()}) == len(cfg["seeds"]), "seed initializations not distinct")
    for stage, record in scoring.items():
        if record["decision_sha256"]:
            decision_hashes[stage] = record["decision_sha256"]
    previous = {"round1": root.parents[2]/"UMI-Project", "round2": root.parents[1]/"round2/UMI-Project"}
    parents = {name: parent_package(path, PARENT_HASHES[name]) for name,path in previous.items()}
    equal(digest(previous["round2"]/"src/architecture/network.py"), seal["files"]["src/backbone.py"], "upstream GPT source")
    equal(digest(previous["round2"]/"Data/tokenizer.json"), seal["files"]["Data/tokenizer.json"], "upstream tokenizer")
    replayed = [run["cpu_replay"] for stage in scoring.values() for run in stage["checkpoint_runs"].values()]
    result = {"schema": "umi-round3-independent-verification-v1", "verified": True,
              "verifier_sha256": digest(Path(__file__)), "seal": seal, "parents": parents,
              "initialization_by_lookup_seed": init_by_seed, "paired_budgets": budgets, "training": training,
              "scoring": scoring, "decision_sha256": decision_hashes, "joint_eligible_arms": joint,
              "trained_checkpoints": len(training), "cpu_replays": len(replayed),
              "four_probabilities_compared": 4*len(replayed), "all_replayed_argmax_equal": True,
              "max_absolute_probability_error": max(r["maximum_absolute_probability_error"] for r in replayed),
              "cpu_replay_rule": "Per stage, first SHA-256(round3-cpu-replay/stage/opaque_id); all arms/seeds use the same prompt.",
              "cpu_fp32_probability_tolerance": {"abs": ATOL, "rel": RTOL}, "verification_wall_s": time.perf_counter()-started}
    save_json(root/"Reports/verification.json", result)
    print(json.dumps({k:result[k] for k in ("verified", "trained_checkpoints", "cpu_replays", "joint_eligible_arms",
                                           "max_absolute_probability_error", "verification_wall_s")}, ensure_ascii=False))
    return result


def self_test():
    from types import SimpleNamespace
    from project import Schedule

    class TinyTokenizer:
        def __init__(self):
            words = ["<eos>", "<pad>", "Cast", ":", "0", "1", "2", "3", "Ada", "Ben", "Cy", "Don", ",",
                     ".", "Number", "of", "?", "-", "cast", "="]
            self.vocab = {v:i for i,v in enumerate(words)}
            self.words = words

        def encode(self, value, add_special_tokens=False):
            assert not add_special_tokens
            matches = list(re.finditer(r"[A-Za-z]+|[0-9]|[^\w\s]", value))
            return SimpleNamespace(ids=[self.vocab[m[0]] for m in matches], offsets=[m.span() for m in matches])

        def decode(self, ids):
            return self.words[ids[0]]

        def token_to_id(self, name):
            return self.vocab[name]

        def encode_batch(self, texts, add_special_tokens=False):
            return [self.encode(t, add_special_tokens) for t in texts]

    tok = TinyTokenizer()
    prompt = "Cast: 2 Cy, 0 Ada, 3 Don, 1 Ben.\nNumber of Ada? 0-3 cast="
    small = {"vocab_size": 32, "width": 8, "context": 64, "heads": 2, "layers": 1, "match_dim": 4, "ff_gpt": 12,
             "event_batch": {"actor": 2, "patient": 2, "lookup": 1}, "event_steps": 6, "seeds": [31]}
    train = [{"id":str(i), "prompt":prompt, "task":TASKS[i%3]} for i in range(9)]
    reference = training_references(small,"event",train,tok)[31]
    published = Schedule({t:[i for i,r in enumerate(train) if r["task"] == t] for t in TASKS}, small["event_batch"],31)
    for step, expected in enumerate(reference["step_hashes"]):
        equal(hashlib.sha256(published.at(step).astype("<i8").tobytes()).hexdigest(),expected,"synthetic epoch order")
    args = encode_cpu(prompt,tok,64)
    equal(args[0][0,args[2][0]].tolist(), [8,9,10,11], "independent cast permutation")
    for arm in ARMS:
        model = seeded_model(small,arm,127)
        with torch.inference_mode():
            out, full = model(*args,return_aux=True)
            chosen = full[:,args[-1]] if arm=="vocab" else out
            blob = {"probs": chosen.double().softmax(1)[0].tolist(), "valid_mass": None,
                    "unrestricted_token": None}
            if full is not None:
                blob.update(valid_mass=full.double().softmax(1)[0,args[-1]].sum().item(),
                            unrestricted_token=int(full.argmax(-1).item()))
        cpu_replay(model,args,arm,{"synthetic":blob},"synthetic")
    params = list(model.parameters())
    groups = [[p for p in params if p.ndim >= 2], [p for p in params if p.ndim < 2]]
    state, optimizer_groups = {}, []
    for group in groups:
        group_ids = []
        for p in group:
            token = len(state)
            state[token] = {"step": torch.tensor(3.), "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}
            group_ids.append(token)
        optimizer_groups.append({"params": group_ids})
    synthetic_optimizer = {"state": state, "param_groups": optimizer_groups}
    equal(optimizer_steps(synthetic_optimizer,model,3),len(params),"complete optimizer population")
    state[0]["step"] = torch.tensor(6.)
    try:
        optimizer_steps(synthetic_optimizer,model,3)
    except ValueError as error:
        require("final parameter step" in str(error),"unexpected optimizer error")
    else:
        raise AssertionError("unreset optimizer was accepted")
    pub, key, estimates = {}, {}, {}
    for m, digits in enumerate(({"actor":0,"patient":1,"lookup":2}, {"actor":1,"patient":0,"lookup":2})):
        for task,d in digits.items():
            ident = str(m)+task
            pub[ident] = {"id":ident,"prompt":"synthetic"}
            key[ident] = {"id":ident,"member":m,"task":task,"answer":str(d),"panel":"active","case_id":"pair"}
            scores = [.1]*4
            scores[d] = .7
            estimates[ident] = {"probs":scores}
    equal(independent_scores("event",pub,key,estimates,1)["active"]["pair_correct"],1,"four roles correct")
    estimates["0lookup"]["probs"] = [.25]*4
    result = independent_scores("event",pub,key,estimates,1)["active"]
    fields(result,{"pair_correct":1,"lookup_correct":1},"independent lookup")
    estimates["1actor"]["probs"] = [.25]*4
    result = independent_scores("event",pub,key,estimates,1)["active"]
    fields(result,{"pair_correct":0,"world_both_correct":1,"same_person_errors":1},"four role fields")
    print("Passed synthetic schedule, optimizer reset, case gates, lookup separation, CPU encoding and four readout replays.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--self-test", action="store_true", help="use synthetic fixtures only")
    if cli.parse_args().self_test:
        self_test()
    else:
        verify()
