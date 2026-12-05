"""Build and audit round two's single-event, four-candidate role-binding data."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import random
import re


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_PRIOR = PROJECT.parents[2] / "UMI-Project"
SEED = 247806151
DIGITS = ("0", "1", "2", "3")
TASKS = ("actor", "patient", "lookup")
VERBS = {"help": "helped", "call": "called", "follow": "followed"}
FIRSTS = "Ada Bea Cora Dean Eli Finn Gia Hugo".split()
LASTS = "Ida Iris Jay Kai Lea Liam Liv Max".split()
OLD = [f"{f} {s}" for i, f in enumerate(FIRSTS) for j, s in enumerate(LASTS) if i // 4 == j // 4]
NEW = {n: n.split()[0] + " " + LASTS[(LASTS.index(n.split()[1]) + 4) % 8] for n in OLD}
MIRROR = {n: FIRSTS[(FIRSTS.index(n.split()[0]) + 4) % 8] + " " + NEW[n].split()[1] for n in OLD}
TRANSFER = {f"{name}_{syntax}": (name, syntax) for name in ("old", "new")
            for syntax in ("active", "passive", "focus")}
WORD = re.compile(r"[A-Za-z]+|[^\w\s]")
NAME = r"[A-Z][a-z]+(?: [A-Z][a-z]+)?"
PAST = r"(?:helped|called|followed)"
TWO_WORD = re.compile(r"\b(?:" + "|".join(FIRSTS) + r") (?:" + "|".join(LASTS) + r")\b")


def canon(a, b):
    return tuple(sorted((a, b)))


def rng_for(tag):
    seed = hashlib.sha256(f"{SEED}/{tag}".encode("ascii")).digest()
    return random.Random(seed)


def hexid(rng):
    return f"{rng.getrandbits(128):032x}"


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def write_bytes(path, content):
    if path.is_file() and path.read_bytes() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(content)
    temp.replace(path)


def jsonl(rows):
    return "".join(dumps(row) + "\n" for row in rows).encode("utf-8")


def load_json(path):
    return json.loads(path.read_bytes())


def hash_bytes(blob):
    return hashlib.sha256(blob).hexdigest()


def story_for(syntax, actor, verb, patient):
    past = VERBS[verb]
    if syntax == "active":
        return f"{actor} {past} {patient}."
    if syntax == "passive":
        return f"{patient} was {past} by {actor}."
    if syntax == "focus":
        return f"It was {patient} that {actor} {past}."
    raise ValueError(syntax)


def prompt_for(cast, story, task, lookup):
    legend = ", ".join(f"{i} {name}" for i, name in enumerate(cast))
    asks = {"actor": "First actor?", "patient": "First patient?", "lookup": f"Number of {lookup}?"}
    return f"Cast: {legend}.\nStory: {story}\n{asks[task]} 0-3 cast="


def make_row(cast, story, actor, patient, verb, task, lookup, ids):
    target = {"actor": actor, "patient": patient, "lookup": lookup}[task]
    return {"id": hexid(ids), "prompt": prompt_for(cast, story, task, lookup),
            "answer": str(cast.index(target)), "task": task, "cast": list(cast), "target_name": target,
            "actor": actor, "patient": patient, "story": story, "verb": verb, "lookup_name": lookup}


def rectangle(pair, rng):
    (a, x), (b, y) = [n.split() for n in pair]
    block = FIRSTS.index(a) // 4
    firsts = [a, b] if a != b else [a, rng.choice([n for n in FIRSTS[4*block:4*block+4] if n != a])]
    lasts = [x, y] if x != y else [x, rng.choice([n for n in LASTS[4*block:4*block+4] if n != x])]
    return [f"{first} {last}" for first, last in product(firsts, lasts)]


def cast_for(pair, roster, positions, rng):
    raw = (rectangle(pair, rng) if roster == "compound"
           else [*pair, *rng.sample([n for n in roster if n not in pair], 2)])
    extras = [n for n in raw if n not in pair]
    rng.shuffle(extras)
    cast = [None] * 4
    for pos, name in zip(positions, pair):
        cast[pos] = name
    for i in range(4):
        if cast[i] is None:
            cast[i] = extras.pop()
    return cast


def assign_splits(singles):
    rng = rng_for("pair-splits")
    simple = sorted(canon(a, b) for a, b in combinations(singles, 2))
    rng.shuffle(simple)
    # In each 4x4 compound-name block every eligible pair can be displayed in a
    # four-name rectangle. A block-swapped twin balances every surname exposure.
    left = [n for n in OLD if n.split()[0] in FIRSTS[:4]]
    low = sorted(canon(a, b) for a, b in combinations(left, 2))
    rng.shuffle(low)
    def expand(pairs):
        return [p for pair in pairs for p in (pair, canon(*(MIRROR[n] for n in pair)))]
    return {"single": {"held": simple[:100], "validation": simple[100:132], "train": simple[132:]},
            "compound": {"held": expand(low[:50]), "validation": expand(low[50:66]), "train": expand(low[66:])}}


def slots_per_member(n, rng):
    """For each member, each event position occurs equally often in the n base pairs."""
    assert n % 4 == 0
    pairs = [(i, (i + 1 + k % 3) % 4) for k in range(n // 4) for i in range(4)]
    rng.shuffle(pairs)
    return pairs


def training(splits, singles):
    rng, ids = rng_for("training"), rng_for("train-ids")
    output, used = [], set()
    for family, roster in (("single", singles), ("compound", "compound")):
        pairs = splits[family]["train"]
        for task, repeat in (("actor", 360), ("patient", 360), ("lookup", 240)):
            wanted = [k for _ in range(repeat) for k in range(4)]
            rng.shuffle(wanted)
            # Give every training pair exposure before drawing the same pair again.
            deck = []
            while len(deck) < len(wanted):
                block = list(pairs)
                rng.shuffle(block)
                deck.extend(block)
            for pair, target_slot in zip(deck, wanted):
                for _ in range(1000):
                    actor, patient = rng.sample(pair, 2)
                    if task == "actor":
                        positions = [target_slot, rng.choice([i for i in range(4) if i != target_slot])]
                    elif task == "patient":
                        positions = [rng.choice([i for i in range(4) if i != target_slot]), target_slot]
                    else:
                        positions = rng.sample(range(4), 2)
                    cast = cast_for((actor, patient), roster, positions, rng)
                    lookup = cast[target_slot] if task == "lookup" else rng.choice(cast)
                    verb = rng.choice(list(VERBS))
                    story = story_for("active", actor, verb, patient)
                    row = make_row(cast, story, actor, patient, verb, task, lookup, ids)
                    if row["prompt"] in used:
                        continue
                    row["name_family"] = family
                    assert row["answer"] == str(target_slot)
                    output.append(row)
                    used.add(row["prompt"])
                    break
                else:
                    raise RuntimeError("Exhausted unique training prompts")
    rng.shuffle(output)
    return output


def ordinary_plans(pairs, roster, tag):
    rng = rng_for(tag)
    n = len(pairs)
    positions = slots_per_member(n, rng)
    lookups = list(range(4)) * (n // 4)
    rng.shuffle(lookups)
    plans = []
    for pair, seats, lookup in zip(pairs, positions, lookups):
        a, b = rng.sample(pair, 2)
        cast = cast_for((a, b), roster, seats, rng)
        plans.append((cast, a, b, rng.choice(list(VERBS)), cast[lookup]))
    return plans


def compound_transfer_plans(splits):
    rng = rng_for("transfer-layout")
    base = splits["compound"]["held"][::2]
    # Fifty pairs plus their surname-swapped twins. Across both swap members
    # each seat gets exactly 50 actor and 50 patient targets, including repeats.
    seats = [p for _ in range(8) for p in combinations(range(4), 2)] + [(0, 1), (2, 3)]
    rng.shuffle(seats)
    plans = []
    surname_matchings = defaultdict(list)
    for i, (names, slots) in enumerate(zip(base, seats)):
        a, b = rng.sample(names, 2)
        cast = cast_for((a, b), "compound", rng.sample(slots, 2), rng)
        by_last = defaultdict(list)
        for j, n in enumerate(cast):
            by_last[n.split()[1]].append(j)
        match = tuple(sorted(tuple(g) for g in by_last.values()))
        surname_matchings[match].append(i)
        plans.append((cast, a, b, rng.choice(list(VERBS))))
    # 48 twin pairs assign identical lookup positions. For the remaining two
    # pairs, choose distinct same-surname positions, keeping 25 targets per seat.
    matching, candidates = next((k, v) for k, v in sorted(surname_matchings.items()) if len(v) >= 2)
    special = dict(zip(rng.sample(candidates, 2), matching))
    others = list(range(4)) * 12
    rng.shuffle(others)
    result = []
    for i, (cast, a, b, verb) in enumerate(plans):
        if i in special:
            lo, twin = special[i]
        else:
            lo = twin = others.pop()
        result.append((cast, a, b, verb, cast[lo]))
        # Reverse which member comes first in the twin. Every cast position now
        # has exactly 25 targets even when a fixed member is examined alone.
        result.append(([MIRROR[n] for n in cast], MIRROR[b], MIRROR[a], verb, MIRROR[cast[twin]]))
    return result


def expand_panel(plans, variants, tag):
    ids, order = rng_for(tag + "-ids"), rng_for(tag + "-order")
    result = []
    for index, (original_cast, a, b, verb, old_lookup) in enumerate(plans):
        base_id = hexid(ids)
        block_id = (hashlib.sha256(f"compound-twins/{index//2}".encode()).hexdigest()[:32]
                    if tag == "transfer" else base_id)
        for panel, name_condition, syntax in variants:
            mapper = NEW.__getitem__ if name_condition == "new" else str
            cast = [mapper(n) for n in original_cast]
            pair_id = hexid(ids)
            for member, (actor, patient) in enumerate(((mapper(a), mapper(b)), (mapper(b), mapper(a)))):
                story = story_for(syntax, actor, verb, patient)
                for task in TASKS:
                    row = make_row(cast, story, actor, patient, verb, task, mapper(old_lookup), ids)
                    row.update(panel=panel, pair_id=pair_id, base_pair_id=base_id, sampling_block_id=block_id,
                               member=member, syntax=syntax)
                    result.append(row)
    order.shuffle(result)
    return result


def build(singles):
    splits = assign_splits(singles)
    train = training(splits, singles)
    val = []
    for family, roster in (("single", singles), ("compound", "compound")):
        tag = "validation_" + family
        plans = ordinary_plans(splits[family]["validation"], roster, tag)
        for row in expand_panel(plans, [(tag, "old", "active")], tag):
            row["name_family"] = family
            val.append(row)
    rng_for("validation-file-order").shuffle(val)
    gate = expand_panel(ordinary_plans(splits["single"]["held"], singles, "gate-layout"),
                        [("gate", "old", "active")], "gate")
    transfer = expand_panel(compound_transfer_plans(splits),
                            [(p, name, syntax) for p, (name, syntax) in TRANSFER.items()], "transfer")
    outputs = {"train.jsonl": train, "validation.jsonl": val}
    for tag, samples in (("gate", gate), ("transfer", transfer)):
        public = [{"id": r["id"], "prompt": r["prompt"]} for r in samples]
        keys = [{k: v for k, v in r.items() if k != "prompt"} for r in samples]
        rng_for(tag + "-public-order").shuffle(public)
        rng_for(tag + "-key-order").shuffle(keys)
        outputs[tag + "_inputs.jsonl"] = public
        outputs[tag + "_key.jsonl"] = keys
    return outputs, splits


def raw_oracle(prompt):
    """Read the numbered roster, English sentence and question directly from the prompt."""
    legend, text, ask = prompt.splitlines()
    options = re.fullmatch(r"Cast: (.*)\.", legend).group(1).split(", ")
    cast = [option.split(" ", 1)[1] for option in options]
    assert [option.split(" ", 1)[0] for option in options] == list(DIGITS)
    text = text.removeprefix("Story: ")
    focus = re.fullmatch(rf"It was ({NAME}) that ({NAME}) ({PAST})\.", text)
    passive = re.fullmatch(rf"({NAME}) was ({PAST}) by ({NAME})\.", text)
    active = re.fullmatch(rf"({NAME}) ({PAST}) ({NAME})\.", text)
    if focus:
        patient, actor, verb = focus.groups()
    elif passive:
        patient, verb, actor = passive.groups()
    elif active:
        actor, verb, patient = active.groups()
    else:
        raise ValueError(f"Unrecognized raw sentence: {text}")
    if ask == "First actor? 0-3 cast=":
        task, target = "actor", actor
    elif ask == "First patient? 0-3 cast=":
        task, target = "patient", patient
    else:
        task = "lookup"
        target = re.fullmatch(rf"Number of ({NAME})\? 0-3 cast=", ask).group(1)
    return cast, actor, patient, {v:k for k, v in VERBS.items()}[verb], task, target, str(cast.index(target))


def bundles(outputs, tag):
    public = outputs[tag + "_inputs.jsonl"]
    keys = outputs[tag + "_key.jsonl"]
    assert all(set(row) == {"id", "prompt"} for row in public)
    lookup = {row["id"]: row["prompt"] for row in public}
    assert len(keys) == len(lookup) == len(public) and set(lookup) == {row["id"] for row in keys}
    assert [r["id"] for r in keys] != [r["id"] for r in public]
    return [dict(r, prompt=lookup[r["id"]]) for r in keys]


def audit_panels(gate, transfer):
    result = {}
    chunks = defaultdict(list)
    for r in gate + transfer:
        chunks[r["panel"]].append(r)
    assert set(chunks) == {"gate", *TRANSFER}
    for name, rows in chunks.items():
        pairs = defaultdict(list)
        for r in rows:
            pairs[r["pair_id"]].append(r)
        assert len(pairs) == 100 and len(rows) == 600
        assert len({canon(r["actor"], r["patient"]) for r in rows}) == 100
        for entries in pairs.values():
            by = {(r["member"], r["task"]): r for r in entries}
            assert set(by) == set(product((0, 1), TASKS)) and len(entries) == 6
            assert len({tuple(r["cast"]) for r in entries}) == len({r["verb"] for r in entries}) == 1
            a, b = by[0, "actor"], by[1, "actor"]
            assert a["actor"] == b["patient"] and b["actor"] == a["patient"]
            assert a["story"] != b["story"] and Counter(WORD.findall(a["story"])) == Counter(WORD.findall(b["story"]))
            for role in ("actor", "patient"):
                assert by[0, role]["answer"] != by[1, role]["answer"]
                assert by[0, role]["answer"] == by[1, "patient" if role == "actor" else "actor"]["answer"]
                assert by[0, role]["prompt"].splitlines()[-1] == by[1, role]["prompt"].splitlines()[-1]
            assert by[0, "lookup"]["target_name"] == by[1, "lookup"]["target_name"]
            assert by[0, "lookup"]["answer"] == by[1, "lookup"]["answer"]
        label_counts = {task: dict(sorted(Counter(r["answer"] for r in rows if r["task"] == task).items()))
                        for task in TASKS}
        assert all(set(hist.values()) == {50} and len(hist) == 4 for hist in label_counts.values())
        for task, member in product(TASKS, (0, 1)):
            counts = Counter(r["answer"] for r in rows if r["task"] == task and r["member"] == member)
            assert counts == Counter({c: 25 for c in DIGITS})
        n_distractor = sum(r["target_name"] not in (r["actor"], r["patient"]) for r in rows if r["task"] == "lookup")
        assert 0 < n_distractor < 200
        result[name] = {"pairs": len(pairs), "queries": len(rows), "numeric_labels_per_task": label_counts,
                        "lookup_distractor_targets_out_of_200": n_distractor}
    bybase = defaultdict(dict)
    for r in transfer:
        bybase[r["base_pair_id"], r["member"], r["task"]][r["panel"]] = r
    assert len(bybase) == 600
    assert {r["base_pair_id"] for r in gate}.isdisjoint({r["base_pair_id"] for r in transfer})
    assert len({r["pair_id"] for r in gate + transfer}) == 700
    for presentations in bybase.values():
        assert set(presentations) == set(TRANSFER)
        first = presentations["old_active"]
        for name, row in presentations.items():
            map_name = NEW.__getitem__ if name.startswith("new_") else str
            assert row["actor"] == map_name(first["actor"]) and row["patient"] == map_name(first["patient"])
            assert row["cast"] == [map_name(n) for n in first["cast"]]
            assert row["target_name"] == map_name(first["target_name"]) and row["answer"] == first["answer"]
            assert row["verb"] == first["verb"]
    def component_counts(rows):
        hist = defaultdict(Counter)
        for r in rows:
            for field, n in [("actor", r["actor"]), ("patient", r["patient"]), ("target", r["target_name"]),
                             *((f"cast{i}", n) for i, n in enumerate(r["cast"]))]:
                for j, word in enumerate(n.split()):
                    hist[r["task"], field, j][word] += 1
        return hist
    for syntax in ("active", "passive", "focus"):
        assert component_counts(chunks["old_" + syntax]) == component_counts(chunks["new_" + syntax])
    return result


def audit_tokens(training, validation, gate, transfer, token_path, singles):
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(str(token_path))
    suffixes = {digit: t.encode(digit, add_special_tokens=False).ids for digit in DIGITS}
    assert len(set(tuple(c) for c in suffixes.values())) == 4 and all(len(c) == 1 for c in suffixes.values())
    full_codes = {n: t.encode(" " + n, add_special_tokens=False).ids for n in [*OLD, *NEW.values()]}
    assert {len(c) for c in full_codes.values()} == {2}
    single_codes = {n: t.encode(" " + n, add_special_tokens=False).ids for n in singles}
    assert {len(c) for c in single_codes.values()} == {1}
    single_pattern = re.compile(r"\b(?:" + "|".join(singles) + r")\b")
    result, panel_lengths = {}, {}
    for slab, rows in [("train", training), ("validation", validation), ("gate", gate), ("transfer", transfer)]:
        texts = [r["prompt"] for r in rows]
        lengths, occurrences, single_occurrences = [], 0, 0
        for i in range(0, len(texts), 256):
            batch = texts[i:i+256]
            encoded = t.encode_batch(batch, add_special_tokens=False)
            suffix_batch = t.encode_batch([p + digit for p in batch for digit in DIGITS], add_special_tokens=False)
            for j, (prompt, item) in enumerate(zip(batch, encoded)):
                ids, offsets = item.ids, item.offsets
                lengths.append(len(ids))
                assert prompt.endswith("=")
                for k, digit in enumerate(DIGITS):
                    assert suffix_batch[4*j + k].ids == ids + suffixes[digit]
                is_compound = " " in rows[i+j]["cast"][0]
                pattern, codes = (TWO_WORD, full_codes) if is_compound else (single_pattern, single_codes)
                for match in pattern.finditer(prompt):
                    touched = [tid for tid, (a, b) in zip(ids, offsets) if a < match.end() and b > match.start()]
                    assert touched == codes[match.group()], (match.group(), prompt)
                    occurrences += int(is_compound)
                    single_occurrences += int(not is_compound)
                if slab == "transfer":
                    row = rows[i+j]
                    panel_lengths[row["base_pair_id"], row["member"], row["task"], row["panel"]] = len(ids)
        assert max(lengths) + 1 <= 128
        result[slab] = {"min_prompt_tokens": min(lengths), "max_prompt_tokens": max(lengths),
                        "single_append_checks": 4 * len(rows), "compound_name_occurrences_checked": occurrences,
                        "one_token_name_occurrences_checked": single_occurrences}
    for (base, member, task, panel), length in panel_lengths.items():
        if panel.startswith("old_"):
            assert panel_lengths[base, member, task, "new_" + panel[4:]] == length
    return {"digits": {c: ids[0] for c, ids in suffixes.items()}, "corpora": result,
            "all_seen_and_recombined_compound_prompt_occurrences_exactly_two_BPE_tokens": True,
            "matched_old_new_whole_prompt_BPE_length_mismatches": 0}


def audit(outputs, splits, singles, prior):
    train, val = outputs["train.jsonl"], outputs["validation.jsonl"]
    gate, transfer = bundles(outputs, "gate"), bundles(outputs, "transfer")
    assert [len(s) for s in (train, val, gate, transfer)] == [7680, 384, 600, 3600]
    full = train + val + gate + transfer
    assert len(full) == len({r["id"] for r in full}) == len({r["prompt"] for r in full})
    observed_tasks = Counter()
    for r in full:
        cast, actor, patient, verb, task, target, answer = raw_oracle(r["prompt"])
        assert (cast, actor, patient, verb, task, target, answer) == tuple(
            r[k] for k in ("cast", "actor", "patient", "verb", "task", "target_name", "answer"))
        assert len(set(cast)) == 4 and actor != patient and {actor, patient} <= set(cast)
        observed_tasks[task] += 1
    single_train = set()
    compound_train = set()
    for fam, roster, seen in (("single", singles, single_train), ("compound", OLD, compound_train)):
        tr = [r for r in train if r["name_family"] == fam]
        vt = [r for r in val if r["name_family"] == fam]
        assert len(tr) == 3840 and len(vt) == 192
        assert {n for r in tr for n in (r["actor"], r["patient"])} == set(roster)
        for row in tr + vt:
            assert row["story"] == story_for("active", row["actor"], row["verb"], row["patient"])
            assert set(row["cast"]) <= set(roster)
            if fam == "compound":
                assert all(count == 2 for count in Counter(n.split()[0] for n in row["cast"]).values())
                assert all(count == 2 for count in Counter(n.split()[1] for n in row["cast"]).values())
        for task in TASKS:
            labels = Counter(r["answer"] for r in tr if r["task"] == task)
            assert len(labels) == 4 and len(set(labels.values())) == 1
        seen.update(canon(r["actor"], r["patient"]) for r in tr)
        vs = {canon(r["actor"], r["patient"]) for r in vt}
        hs = set(splits[fam]["held"])
        assert seen == set(splits[fam]["train"]) and vs == set(splits[fam]["validation"])
        assert not (seen & vs or seen & hs or vs & hs)
    old_test = [r for r in transfer if r["panel"] == "old_active"]
    assert {canon(r["actor"], r["patient"]) for r in old_test} == set(splits["compound"]["held"])
    assert {canon(r["actor"], r["patient"]) for r in gate} == set(splits["single"]["held"])
    held_pattern = re.compile(r"\b(?:" + "|".join(re.escape(n).replace(r"\ ", r"\s+") for n in NEW.values()) +
                              r")\b", re.IGNORECASE)
    training_refs = [r["prompt"] for r in train + val]
    prior_control_file = prior / "Data/control/train.jsonl"
    training_refs.extend(json.loads(line)["text"] for line in prior_control_file.read_bytes().splitlines())
    chapters = [json.loads(line) for line in (prior / "Data/books/chapters.jsonl").read_bytes().splitlines()]
    natural = [r for r in chapters if r["split"] == "train"]
    assert all(not held_pattern.search(text) for text in training_refs)
    assert all(not held_pattern.search(r["text"]) for r in natural)
    per_panel = audit_panels(gate, transfer)
    tokens = audit_tokens(train, val, gate, transfer, prior / "Data/tokens/tokenizer.json", singles)
    return {"all_oracle_questions_checked": len(full), "all_oracle_correct": True,
            "unique_ids": len(full), "unique_prompts": len(full), "all_panels": per_panel,
            "train_validation_held_unordered_pair_overlaps": 0,
            "pair_rosters": {family: {g: len(p) for g, p in parts.items()} for family, parts in splits.items()},
            "matching": {"compound_names": 32, "new_full_names": len(NEW), "components_per_full_name": 2,
                         "old_and_new_weighted_component_marginals_equal_by_syntax_task_role_and_cast_position": True,
                         "matched_transfer_pairs": 100, "training_natural_chapters_checked": len(natural),
                         "novel_full_name_matches_controlled_and_prior_natural_training": 0},
            "tokenization": tokens}


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--prior", type=Path, default=DEFAULT_PRIOR)
    arg.add_argument("--out", type=Path, default=PROJECT / "Data")
    arg.add_argument("--verify-only", action="store_true", help="Recreate bytes in memory and compare the frozen release.")
    args = arg.parse_args()
    prior = args.prior.resolve()
    singles = load_json(prior / "Data/control/manifest.json")["seen_name_vocabulary"]
    assert len(singles) == len(set(singles)) == 32
    outputs, splits = build(singles)
    checks = audit(outputs, splits, singles, prior)
    blobs = {n: jsonl(rows) for n, rows in outputs.items()}
    def totals(rows):
        return {"rows": len(rows), "families": dict(sorted(Counter(r["name_family"] for r in rows).items())),
                "tasks": {task: dict(sorted(Counter(r["answer"] for r in rows if r["task"] == task).items()))
                          for task in TASKS}}
    manifest = {"schema": "umi-round2-single-event-v1", "seed": SEED,
                "installed_sources": {s: hash_bytes((prior / s).read_bytes()) for s in
                                      ("Data/tokens/tokenizer.json", "Data/control/manifest.json", "Data/control/train.jsonl",
                                       "Data/books/chapters.jsonl", "Data/data_manifest.json")},
                "single_name_roster": singles, "compound_old_roster": OLD, "old_to_new_full_name": NEW,
                "input_supervision": {"train": totals(outputs["train.jsonl"]), "validation": totals(outputs["validation.jsonl"])},
                "files": {k: {"sha256": hash_bytes(v), "bytes": len(v), "rows": len(outputs[k])}
                          for k, v in blobs.items()}, "audit": checks}
    blobs["manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    for name, content in blobs.items():
        path = args.out / name
        if args.verify_only:
            assert path.read_bytes() == content, f"Frozen checksum mismatch: {name}"
        else:
            write_bytes(path, content)
    print(json.dumps({"rows": {n:len(rs) for n, rs in outputs.items()}, "sha256": hash_bytes(blobs["manifest.json"]),
                      "verified_from_raw": checks["all_oracle_questions_checked"],
                      "tokenization": checks["tokenization"]["corpora"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
