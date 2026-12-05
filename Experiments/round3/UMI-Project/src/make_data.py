"""Generate and independently audit round-three lookup, binding and conditional transfer data."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path
import random
import re


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parents[2]
SEED = 33500749
DIGITS = ("0", "1", "2", "3")
TASKS = ("actor", "patient", "lookup")
PAST = {"help": "helped", "call": "called", "follow": "followed"}
SYNTAXES = ("active", "passive", "focus")
PANELS = tuple(f"{names}_{syntax}" for names in ("old", "new") for syntax in SYNTAXES)
DERANGEMENTS = tuple(p for p in permutations(range(4)) if all(i != x for i, x in enumerate(p)))
PUBLIC_SPLITS = ("lookup", "event", "transfer")
TRAINING_SPLITS = ("lookup_train", "lookup_val", "event_train", "event_val")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rng_for(tag):
    return random.Random(sha256(f"{SEED}/{tag}".encode()).digest())


def opaque_id(rng):
    return f"{rng.getrandbits(128):032x}"


def shuffled(items, rng):
    values = list(items)
    rng.shuffle(values)
    return values


def signature(names):
    return tuple(sorted(names))


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def hex_digest(blob):
    return sha256(blob).hexdigest()


def data_bytes(rows):
    return "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows).encode()


def historical_data(first, second, names):
    """Use immutable controlled data only, including past blind inputs. Never read predictions."""
    history = {}
    raw_hashes = {}
    paths = {
        "r1_train": (first / "control/train.jsonl",), "r1_val": (first / "control/validation.jsonl",),
        "r1_panel": (first / "panel/inputs.jsonl",), "r2_train": (second / "train.jsonl",),
        "r2_val": (second / "validation.jsonl",),
        "r2_gate": (second / "gate_inputs.jsonl", second / "gate_key.jsonl"),
        "r2_transfer": (second / "transfer_inputs.jsonl", second / "transfer_key.jsonl"),
    }
    for label, files in paths.items():
        sets, prompts = set(), set()
        key = {r['id']: r['cast'] for r in read_jsonl(files[1])} if len(files) == 2 else {}
        for row in read_jsonl(files[0]):
            if "prompt" in row:
                text = row["prompt"]
            else:
                text, separator, answer = row["text"].rstrip("\r\n").rpartition("=")
                require(separator and answer == str(row["label"]), "Historical answer boundary changed")
                text += separator
            prompts.add(text)
            if label in ("r1_train", "r1_val", "r1_panel"):
                roster = re.findall(r"\b\d ([A-Z][a-z]+)\b", text.split("\n", 1)[0])
            else:
                roster = row["cast"] if "cast" in row else key[row["id"]]
            if len(set(roster)) == 4 and set(roster) <= set(names):
                sets.add(signature(roster))
        history[label] = (sets, prompts)
        raw_hashes[label] = {p.name: hex_digest(p.read_bytes()) for p in files}
    return history, raw_hashes


def split_casts(names, history):
    roster = shuffled(sorted(names), rng_for("round-three-name-split"))
    familiar, new = sorted(roster[:20]), sorted(roster[20:])
    transfer_old = shuffled(familiar, rng_for("old-transfer-subset"))[:12]
    name_map = dict(zip(sorted(transfer_old), shuffled(new, rng_for("new-name-bijection"))))
    historical_sets = set.union(*(sets for sets, _ in history.values()))
    def eligible(pool):
        return [cast for cast in combinations(sorted(pool), 4) if cast not in historical_sets]
    transfer_candidates = [c for c in eligible(transfer_old) if signature(name_map[n] for n in c) not in historical_sets]
    transfer = shuffled(transfer_candidates, rng_for("transfer-four-person-sets"))[:100]
    available = [cast for cast in eligible(familiar) if cast not in set(transfer)]
    available = shuffled(available, rng_for("all-other-four-person-sets"))
    require(len(transfer) == 100 and len(available) >= 1520, "Too few historical-disjoint four-person sets")
    splits = {"transfer": transfer, "lookup": available[:200], "event": available[200:300],
              "lookup_val": available[300:364], "event_val": available[364:428],
              "train": available[428:1452]}
    return familiar, new, name_map, splits


def layouts(count, tag):
    """Latin 4x4 blocks make code and display position orthogonal for every semantic slot."""
    require(count % 4 == 0, "Balanced layouts require a multiple of four")
    rng = rng_for("layout/" + tag)
    lookup_roles = []
    while len(lookup_roles) < (count + 15) // 16:
        lookup_roles.extend(shuffled(range(4), rng))
    gold = []
    for block, start in enumerate(range(0, count, 16)):
        num_axis, pos_axis = shuffled(range(4), rng), shuffled(range(4), rng)
        num_offsets, pos_offsets = [0, *shuffled((1, 2, 3), rng)], [0, *shuffled((1, 2, 3), rng)]
        move_codes, move_slots = rng.choice(DERANGEMENTS), rng.choice(DERANGEMENTS)
        shifts = shuffled(range(4), rng)[:min(count - start, 16) // 4]
        for shift in shifts:
            for i in range(4):
                numbers = [num_axis[(i + z) % 4] for z in num_offsets]
                positions = [pos_axis[(i + shift + z) % 4] for z in pos_offsets]
                gold.append((numbers, positions, lookup_roles[block], move_codes, move_slots))
    return shuffled(gold, rng)


def assign_cast(names, numbers, positions):
    by_number, display = [None] * 4, [None] * 4
    for name, number, pos in zip(names, numbers, positions):
        by_number[number] = name
        display[pos] = str(number)
    return by_number, display


def sentence(syntax, actor, verb, patient):
    if syntax == "active":
        return f"{actor} {PAST[verb]} {patient}."
    if syntax == "passive":
        return f"{patient} was {PAST[verb]} by {actor}."
    if syntax == "focus":
        return f"It was {patient} that {actor} {PAST[verb]}."
    return None


def question(cast, display, task, lookup, actor=None, patient=None, verb=None, syntax="lookup"):
    story = sentence(syntax, actor, verb, patient)
    cast_line = ", ".join(f"{d} {cast[int(d)]}" for d in display)
    ask = {"actor": "First actor?", "patient": "First patient?", "lookup": f"Number of {lookup}?"}[task]
    target = {"actor": actor, "patient": patient, "lookup": lookup}[task]
    prompt = f"Cast: {cast_line}.\n" + (f"Story: {story}\n" if story else "") + ask + " 0-3 cast="
    return {"prompt": prompt, "answer": str(cast.index(target)), "task": task, "cast": cast,
            "display_order": display, "target_name": target, "lookup_name": lookup, "actor": actor,
            "patient": patient, "story": story, "verb": verb, "syntax": syntax}


def rotated_pool(pool, size, rng):
    selected = []
    while len(selected) < size:
        selected.extend(shuffled(pool, rng))
    return selected[:size]


def training_rows(pool, name, counts):
    rng, ids = rng_for("content/" + name), rng_for("rows/" + name)
    only_lookup = name.startswith("lookup_")
    rows, used_prompts = [], set()
    for task, count in counts.items():
        cases = rotated_pool(pool, count, rng)
        verbs = rotated_pool(sorted(PAST), count, rng)
        for case, verb, layout in zip(cases, verbs, layouts(count, name + "/" + task)):
            numbers, positions, lookup_role, _, _ = layout
            for _ in range(80):
                roles = shuffled(case, rng)
                cast, display = assign_cast(roles, numbers, positions)
                row = (question(cast, display, task, roles[0]) if only_lookup else
                       question(cast, display, task, roles[lookup_role], roles[0], roles[1], verb, "active"))
                if row["prompt"] not in used_prompts:
                    break
            else:
                raise ValueError("Could not obtain a unique training prompt")
            used_prompts.add(row["prompt"])
            rows.append({"id": opaque_id(ids), **{k: row[k] for k in ("prompt", "answer", "task")}})
    return shuffled(rows, rng_for("order/" + name))


def lookup_cases(cases):
    rng, case_ids, row_ids = (rng_for("lookup/" + k) for k in ("names", "cases", "rows"))
    rows = []
    for case, layout in zip(cases, layouts(len(cases), "lookup-blind")):
        code, pos, _, moved_code, moved_pos = layout
        roles = shuffled(case, rng)
        case_id = opaque_id(case_ids)
        variants = (("lookup", code, pos), ("permuted", code, [moved_pos[p] for p in pos]),
                    ("remapped", [moved_code[n] for n in code], pos))
        for panel, nums, slots in variants:
            cast, display = assign_cast(roles, nums, slots)
            item = question(cast, display, "lookup", roles[0])
            rows.append({"id": opaque_id(row_ids), "panel": panel, "case_id": case_id, "member": 0, **item})
    return rows


def event_cases(cases, name_map=None):
    label = "transfer" if name_map else "event"
    rng, case_ids, row_ids = (rng_for(label + "/" + k) for k in ("names", "cases", "rows"))
    rows = []
    verbs = shuffled(rotated_pool(sorted(PAST), len(cases), rng), rng)
    for case, verb, layout in zip(cases, verbs, layouts(len(cases), label + "-blind")):
        code, pos, lookup_role, _, _ = layout
        names, case_id = shuffled(case, rng), opaque_id(case_ids)
        for panel in PANELS if name_map else ("active",):
            syntax = panel.split("_")[-1]
            roles = [name_map[n] for n in names] if panel.startswith("new_") else names
            cast, display = assign_cast(roles, code, pos)
            for member in (0, 1):
                for task in TASKS:
                    item = question(cast, display, task, roles[lookup_role], roles[member], roles[1-member], verb, syntax)
                    rows.append({"id": opaque_id(row_ids), "panel": panel, "case_id": case_id, "member": member, **item})
    return rows


def build(splits, name_map):
    supervised = {
        "lookup_train": training_rows(splits["train"], "lookup_train", {"lookup": 4096}),
        "lookup_val": training_rows(splits["lookup_val"], "lookup_val", {"lookup": 128}),
        "event_train": training_rows(splits["train"], "event_train", {"actor": 1536, "patient": 1536, "lookup": 1024}),
        "event_val": training_rows(splits["event_val"], "event_val", {t: 64 for t in TASKS}),
    }
    blind = {"lookup": lookup_cases(splits["lookup"]), "event": event_cases(splits["event"]),
             "transfer": event_cases(splits["transfer"], name_map)}
    return supervised, blind


# The oracle works from the public characters. It never receives a planned mapping or target.
NAME = r"[A-Z][a-z]+"
PAST_WORD = r"(helped|called|followed)"
STORY_GRAMMAR = (
    ("active", re.compile(fr"({NAME}) {PAST_WORD} ({NAME})\."), (1, 2, 3)),
    ("passive", re.compile(fr"({NAME}) was {PAST_WORD} by ({NAME})\."), (3, 2, 1)),
    ("focus", re.compile(fr"It was ({NAME}) that ({NAME}) {PAST_WORD}\."), (2, 3, 1)),
)


def parse_public(prompt):
    lines = prompt.split("\n")
    require(len(lines) in (2, 3) and lines[0].startswith("Cast: ") and lines[0].endswith("."), "Bad public cast line")
    cast, display = [None] * 4, []
    for entry in lines[0][6:-1].split(", "):
        match = re.fullmatch(fr"([0-3]) ({NAME})", entry)
        require(match is not None, "Invalid code/name table entry")
        number, person = match.groups()
        require(cast[int(number)] is None and person not in cast, "Duplicate code/name")
        cast[int(number)] = person
        display.append(number)
    require(len(display) == 4 and set(display) == set(DIGITS), "Incomplete cast table")
    actor = patient = verb = story = lookup = None
    syntax = "lookup"
    if len(lines) == 3:
        require(lines[1].startswith("Story: "), "Invalid story boundary")
        story = lines[1][7:]
        for syntax, grammar, indices in STORY_GRAMMAR:
            match = grammar.fullmatch(story)
            if match:
                actor, past, patient = match.group(*indices)
                break
        else:
            raise ValueError("Unrecognized public English story")
        require(actor in cast and patient in cast and actor != patient, "Invalid story participants")
        verb = {"helped": "help", "called": "call", "followed": "follow"}[past]
    ask = lines[-1]
    if ask in ("First actor? 0-3 cast=", "First patient? 0-3 cast="):
        task, target = ("actor", actor) if "actor" in ask else ("patient", patient)
        require(target is not None, "Missing event for role question")
    else:
        match = re.fullmatch(fr"Number of ({NAME})\? 0-3 cast=", ask)
        require(match is not None and match.group(1) in cast, "Invalid lookup target")
        task, target = "lookup", match.group(1)
        lookup = target
    return {"cast": cast, "display_order": display, "target_name": target, "answer": str(cast.index(target)),
            "task": task, "actor": actor, "patient": patient, "verb": verb, "story": story,
            "lookup_name": lookup, "syntax": syntax}


def check_balance(rows):
    counts = [[0] * 4 for _ in DIGITS]
    shown = Counter()
    for row in rows:
        code = row["answer"]
        position = row["display_order"].index(code)
        counts[int(code)][position] += 1
        shown[tuple(row["display_order"])] += 1
    labels = [sum(row) for row in counts]
    positions = [sum(row[j] for row in counts) for j in range(4)]
    flattened = [n for line in counts for n in line]
    require(len(set(labels + positions)) == 1 and max(flattened)-min(flattened) <= 1,
            "Code and display position are not jointly balanced")
    return {"n": len(rows), "answer_digit_counts_0_to_3": labels, "target_display_position_counts_0_to_3": positions,
            "answer_digit_by_display_position": counts, "distinct_display_orders": len(shown),
            "ascending_display_order_count": shown[DIGITS]}


def audit_lookup(rows):
    grouped = defaultdict(dict)
    for row in rows:
        require(row["member"] == 0 and row["panel"] not in grouped[row["case_id"]], "Duplicate lookup case")
        grouped[row["case_id"]][row["panel"]] = row
    require(len(grouped) == 200, "Expected 200 lookup cases")
    for variants in grouped.values():
        require(set(variants) == {"lookup", "permuted", "remapped"}, "Incomplete lookup counterfactual")
        orig, perm, remap = (variants[k] for k in ("lookup", "permuted", "remapped"))
        def shown(x):
            return [x["cast"][int(d)] for d in x["display_order"]]
        require(orig["target_name"] == perm["target_name"] == remap["target_name"], "Lookup referent drifted")
        require(orig["cast"] == perm["cast"] and orig["answer"] == perm["answer"] and
                all(a != b for a, b in zip(shown(orig), shown(perm))), "Invalid order-only intervention")
        require(shown(orig) == shown(remap) and orig["answer"] != remap["answer"] and
                all(a != b for a, b in zip(orig["cast"], remap["cast"])), "Invalid code-only intervention")
    return {"matched_cases": len(grouped), "order_only_deranges_all_four_positions": 200,
            "code_only_deranges_all_four_codes": 200, "code_remap_changes_gold": 200}


def same_fields(a, b, fields):
    return all(a[k] == b[k] for k in fields)


def audit_events(rows, name_map=None):
    by_case = defaultdict(dict)
    for row in rows:
        slot = (row["panel"], row["member"], row["task"])
        require(slot not in by_case[row["case_id"]], "Duplicate case/member/task")
        by_case[row["case_id"]][slot] = row
    require(len(by_case) == 100, "Expected 100 event cases")
    panels = PANELS if name_map else ("active",)
    fields = ("cast", "display_order", "actor", "patient", "lookup_name", "verb", "story")
    words = re.compile(r"[A-Za-z]+|[^\w\s]")
    for case in by_case.values():
        require(len(case) == len(panels)*6, "Incomplete event case")
        for panel in panels:
            pair = [case[panel, m, "actor"] for m in (0, 1)]
            left, right = pair
            require(same_fields(left, right, ("cast", "display_order", "lookup_name", "verb")) and
                    (left["actor"], left["patient"]) == (right["patient"], right["actor"]) and
                    Counter(words.findall(left["story"])) == Counter(words.findall(right["story"])),
                    "Swap changed items outside the roles")
            for member, ref in enumerate(pair):
                for task in TASKS:
                    r = case[panel, member, task]
                    require(same_fields(r, ref, fields), "Cast or story changed across the three questions")
                    if task != "lookup":
                        require(r["answer"] != case[panel, 1-member, task]["answer"], "Role code did not flip")
                    if name_map:
                        old = case["old_active", member, task]
                        change = (lambda n: name_map[n]) if panel.startswith("new_") else (lambda n: n)
                        require([change(n) for n in old["cast"]] == r["cast"] and
                                all(change(old[k]) == r[k] for k in ("actor", "patient", "lookup_name", "target_name"))
                                and same_fields(old, r, ("display_order", "answer", "verb")),
                                "Transfer changed meaning, code or display order")
    return {"matched_cases": len(by_case), "panels": list(panels), "same_word_bag_swaps_per_panel": 100,
            "roles_change_code_in_both_directions_per_panel": 100,
            "lookup_target_distractor_cases_per_panel": {
                panel: sum(case[panel, 0, "lookup"]["target_name"] not in
                           (case[panel, 0, "lookup"]["actor"], case[panel, 0, "lookup"]["patient"]) for case in by_case.values())
                for panel in panels}}


def audit_tokens(data, tokenizer_path, names):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_path))
    ids_of = lambda s: tok.encode(s, add_special_tokens=False).ids
    name_codes = {n: ids_of(" " + n) for n in names}
    digit_codes = {d: ids_of(d) for d in DIGITS}
    require({len(s) for s in (*name_codes.values(), *digit_codes.values())} == {1} and
            len({v[0] for v in name_codes.values()}) == len(names) and len({v[0] for v in digit_codes.values()}) == 4,
            "Prior vocabulary has changed")
    pattern = re.compile(r"\b(?:" + "|".join(sorted(names)) + r")\b")
    out, transfer_lens = {}, {}
    for split, rows in data.items():
        sizes, names_checked = [], 0
        for start in range(0, len(rows), 256):
            batch = rows[start:start+256]
            texts = [r["prompt"] for r in batch]
            shorts = tok.encode_batch(texts, add_special_tokens=False)
            long = tok.encode_batch([s + d for s in texts for d in DIGITS], add_special_tokens=False)
            for j, (r, enc) in enumerate(zip(batch, shorts)):
                text, ids, offsets = texts[j], enc.ids, enc.offsets
                for index, d in enumerate(DIGITS):
                    require(long[j*4+index].ids == ids + digit_codes[d], "Appended answer merged with prompt")
                for name in pattern.finditer(text):
                    start_, end = name.span()
                    require(start_ > 0 and text[start_-1] == " " and text[start_-2] != " ", "Wrong name prefix")
                    pieces = [i for i,(a,b) in zip(ids, offsets) if a < end and b > start_]
                    require(pieces == name_codes[name.group()], "Name token changed inside prompt")
                    names_checked += 1
                sizes.append(len(ids))
                if split == "transfer":
                    transfer_lens[r["case_id"], r["member"], r["task"], r["panel"]] = len(ids)
        require(max(sizes) + 1 <= 128, "Prompt and target exceed context")
        out[split] = {"rows": len(rows), "min_prompt_tokens": min(sizes), "max_prompt_tokens": max(sizes),
                      "all_four_appended_digits_checked": 4 * len(rows), "single_token_name_occurrences_checked": names_checked}
    for (case, member, task, panel), length in transfer_lens.items():
        if panel.startswith("old_"):
            require(length == transfer_lens[case, member, task, "new_" + panel[4:]], "New/old prompt lengths differ")
    return {"tokenizer_sha256": hex_digest(tokenizer_path.read_bytes()),
            "token_id_of_digit": {d: ids[0] for d, ids in digit_codes.items()},
            "token_id_after_one_space": {n: ids[0] for n, ids in name_codes.items()}, "by_split": out,
            "old_new_whole_prompt_BPE_lengths_equal": len(transfer_lens)//2}


def audit(supervised, blind, history, familiar, new, name_map, tokenizer):
    all_rows = {**supervised, **blind}
    independent, ids, prompts = {}, set(), set()
    source_sets, source_name_counts = {}, {}
    balances = {}
    for split, rows in all_rows.items():
        decoded, groups, names_in_split = [], defaultdict(list), Counter()
        for row in rows:
            require(row["id"] not in ids and row["prompt"] not in prompts, "Reused row id or public prompt")
            ids.add(row["id"])
            prompts.add(row["prompt"])
            result = parse_public(row["prompt"])
            require(same_fields(result, row, ("task", "answer")), "Raw public oracle disagrees with gold")
            if split in TRAINING_SPLITS:
                require(set(row) == {"id", "prompt", "task", "answer"} and
                        result["syntax"] == ("lookup" if split.startswith("lookup_") else "active"),
                        "Training exposed extra fields or a held-out construction")
            else:
                require(same_fields(result, row, [k for k in result if k != "lookup_name" or result["task"] == "lookup"]),
                        "Blind key metadata disagrees with its public prompt")
            decoded.append({**row, **result})
            groups[row["panel"] + "/member" + str(row["member"]) + "/" + row["task"]
                   if split in PUBLIC_SPLITS else row["task"]].append(result)
            names_in_split.update(result["cast"])
        independent[split] = decoded
        balances[split] = {label: check_balance(group) for label, group in sorted(groups.items())}
        source_sets[split] = {signature(r["cast"]) for r in decoded}
        source_name_counts[split] = dict(sorted(names_in_split.items()))
    require(set(familiar).isdisjoint(new) and len(name_map) == len(set(name_map.values())) == len(new) == 12,
            "Name split/bijection is invalid")
    for group in (*TRAINING_SPLITS, "lookup", "event"):
        require(set(source_name_counts[group]) == set(familiar), "Unseen-name leakage or familiar roster not covered")
    exposure = {}
    for split in ("lookup_train", "event_train"):
        fields = defaultdict(lambda: defaultdict(set))
        for row in independent[split]:
            name, code = row["target_name"], row["answer"]
            fields[name]["code"].add(code)
            fields[name]["display"].add(row["display_order"].index(code))
        require(set(fields) == set(familiar) and all(len(values) == 4 for q in fields.values() for values in q.values()),
                "A familiar training name lacks target number/position coverage")
        exposure[split] = {"target_names_observed_across_all_codes_and_all_display_positions": len(fields)}
    held_old = {signature(r["cast"]) for r in blind["transfer"] if r["panel"] == "old_active"}
    held_new = {signature(r["cast"]) for r in blind["transfer"] if r["panel"] == "new_active"}
    require(set.union(*(set(c) for c in held_old)) == set(name_map) and
            set.union(*(set(c) for c in held_new)) == set(new), "Transfer name inventory changed")
    order = ("lookup_train", "event_train", "lookup_val", "event_val", "lookup", "event", "transfer_old", "transfer_new")
    casts = {**source_sets, "transfer_old": held_old, "transfer_new": held_new}
    overlaps = {}
    for a, b in combinations(order, 2):
        overlap = len(casts[a] & casts[b])
        require(not overlap or (a, b) == ("lookup_train", "event_train"), "Cross-split four-person leakage")
        overlaps[f"{a}__{b}"] = overlap
    require([len(casts[k]) for k in ("lookup", "event", "transfer_old", "transfer_new")] == [200, 100, 100, 100],
            "Wrong numbers of distinct evaluation tables")
    cross_history = {}
    for old, (old_casts, old_texts) in history.items():
        row = {new_name: len(casts[new_name] & old_casts) for new_name in order}
        prompt_intersection = len(prompts & old_texts)
        require(not any(row.values()) and prompt_intersection == 0, "Overlaps an earlier controlled cast or raw input")
        cross_history[old] = {"historical_eligible_single_name_cast_sets": len(old_casts),
                              "historical_unique_full_prompts": len(old_texts), "exact_reused_R3_prompts": prompt_intersection,
                              "overlapping_unordered_four_person_sets_by_R3_split": row}
    ids_per_family = {k: {r["case_id"] for r in blind[k]} for k in PUBLIC_SPLITS}
    require(all(not (ids_per_family[a] & ids_per_family[b]) for a,b in combinations(PUBLIC_SPLITS, 2)) and
            not (ids & set.union(*ids_per_family.values())), "Case/row identity collision")
    counterfactuals = {"lookup": audit_lookup(blind["lookup"]), "event": audit_events(blind["event"]),
                       "transfer": audit_events(blind["transfer"], name_map)}
    token_checks = audit_tokens(all_rows, tokenizer, sorted(familiar + new))
    return {"unique_public_prompts_and_ids": len(ids), "independent_public_oracle_correct": len(ids),
            "name_cast_exposures_by_dataset": source_name_counts, "familiar_target_coverage": exposure,
            "joint_label_and_display_balance": balances, "unique_cast_sets": {k: len(casts[k]) for k in order},
            "R3_unordered_cast_intersections": overlaps, "historical_disjointness": cross_history,
            "matched_interventions": counterfactuals, "BPE_validation": token_checks}


def serialize(supervised, blind):
    files = dict(supervised)
    for split, rows in blind.items():
        public = [{"id": r["id"], "prompt": r["prompt"]} for r in rows]
        key = [{k:v for k,v in r.items() if k != "prompt"} for r in rows]
        public = shuffled(public, rng_for("public-order/" + split))
        key = shuffled(key, rng_for("key-order/" + split))
        public_ids = [r["id"] for r in public]
        key_by_id = {r["id"]: r for r in key}
        require(set(public_ids) == set(key_by_id) and public_ids != [r["id"] for r in key], "Broken blind join")
        for item in public:
            require(set(item) == {"id", "prompt"} and parse_public(item["prompt"])["answer"] == key_by_id[item["id"]]["answer"],
                    "Shuffled sealed public/key join is invalid")
        files[split + "_inputs"], files[split + "_key"] = public, key
    return files


def self_test():
    table = "Cast: 2 Rosa, 0 Ada, 3 Finn, 1 Lea.\n"
    original = parse_public(table + "Number of Ada? 0-3 cast=")
    require((original["answer"], original["display_order"].index(original["answer"])) == ("0", 1), "Lookup fixture")
    for prose in ("Ada helped Finn.", "Finn was helped by Ada.", "It was Finn that Ada helped."):
        for task, answer in (("actor", "0"), ("patient", "3")):
            item = parse_public(table + f"Story: {prose}\nFirst {task}? 0-3 cast=")
            require(item["answer"] == answer, "Public grammar fixture")
    for bad in (table + "Number of Noah? 0-3 cast=", table.replace("3 Finn", "2 Finn") + "Number of Ada? 0-3 cast="):
        try:
            parse_public(bad)
        except ValueError:
            continue
        raise ValueError("Accepted an ill-defined lookup")


def materialize(root, first, second, verify):
    self_test()
    out = root / "Data"
    historical_manifest = second / "manifest.json"
    roster = json.loads(historical_manifest.read_bytes())["single_name_roster"]
    require(len(roster) == len(set(roster)) == 32 and
            (out / "tokenizer.json").read_bytes() == (second / "tokenizer.json").read_bytes(),
            "Need exactly the frozen R2 tokenizer and its 32 single-name inventory")
    history, prior_hashes = historical_data(first, second, roster)
    familiar, new, name_map, splits = split_casts(roster, history)
    supervised, blind = build(splits, name_map)
    checks = audit(supervised, blind, history, familiar, new, name_map, out / "tokenizer.json")
    files = serialize(supervised, blind)
    blobs = {k + ".jsonl": data_bytes(rows) for k, rows in files.items()}
    manifest = {"schema": "round3-four-person-v1", "seed": SEED,
                "names_known_to_existing_tokenizer": sorted(roster), "training_names": familiar,
                "round3_held_out_names": new, "old_to_new_name": name_map,
                "training_supervision": {s: dict(sorted(Counter(r["task"] for r in supervised[s]).items())) for s in TRAINING_SPLITS},
                "files": {f: {"rows": len(files[Path(f).stem]), "bytes": len(b), "sha256": hex_digest(b)} for f,b in blobs.items()},
                "historical_source_sha256": prior_hashes, "round2_manifest_sha256": hex_digest(historical_manifest.read_bytes()),
                "generator_sha256": hex_digest(Path(__file__).read_bytes()), "audits": checks}
    blobs["manifest.json"] = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode()
    for filename, contents in blobs.items():
        path = out / filename
        if path.exists() and path.read_bytes() == contents:
            continue
        require(not verify, "Regeneration differs from frozen bytes in " + filename)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(contents)
        tmp.replace(path)
    print(json.dumps({"verified_only": verify, "rows": {name: len(rows) for name, rows in files.items()},
                      "manifest_sha256": hex_digest(blobs["manifest.json"]), "raw_oracle_rows": checks["independent_public_oracle_correct"],
                      "unique_set_counts": checks["unique_cast_sets"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Regenerate in memory and compare every output byte; never write.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--round1", type=Path, default=BASE / "UMI-Project/Data")
    parser.add_argument("--round2", type=Path, default=BASE / "Experiments/round2/UMI-Project/Data")
    args = parser.parse_args()
    materialize(args.root, args.round1, args.round2, args.verify)
