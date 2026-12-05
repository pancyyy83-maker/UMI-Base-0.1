"""Generate controlled English training records and a separately keyed four-quadrant panel."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import secrets


ROOT = Path(__file__).resolve().parents[1]
FAMILIAR = "Ada Bea Bo Cora Cy Dean Eli Eva Finn Gia Hugo Ida Iris Jay Kai Lea Liam Liv Max Maya Milo Nia Noah Nora Omar Pia Remy Rosa Theo Vera Yara Zoe".split()
NOVEL = "Zuvek Qirvo Vezun Xumel Povik Riyzu Kexun Taviz Wubek Nuvyx Fozil Yivuk Lixor Juvem Zevut Qonir Vuxel Xorav Povun Riyko Qaziv Wovek Zimux Fuvor".split()
VERBS = {"help": "helped", "call": "called", "follow": "followed"}
FAMILIES = ("swap", "negation", "active_passive", "object_focus", "relative_clause",
            "nested_clause", "multi_event", "same_bag", "word_shift", "underdetermined")
QUADRANTS = (
    ("familiar_name_familiar_syntax", False, False),
    ("new_name_familiar_syntax", True, False),
    ("familiar_name_new_syntax", False, True),
    ("new_name_new_syntax", True, True),
)
PARTS = ("actor", "predicate", "patient", "polarity")
FIELDS = tuple(f"e{i}.{part}" for i in (1, 2) for part in PARTS)
TRUTH_VALUES = ("yes", "no", "unknown")
NO_EVENT = "none"
TOKEN = re.compile(r"[A-Za-z]+|[0-9]+|[^\w\s]")


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def write_rows(path, rows):
    atomic(path, "".join(encoded(row) + "\n" for row in rows).encode("utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_json(path, value):
    atomic(path, (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def event(actor, verb, patient, positive):
    return dict(actor=actor, predicate=verb, patient=patient,
                polarity="positive" if positive else "negative")


def make_pair(family, rng):
    """Actors here are positions in a randomly ordered cast, not participant IDs."""
    a, b, c, _ = rng.sample(range(4), 4)
    v, other = rng.sample(list(VERBS), 2)
    pos = bool(rng.getrandbits(1))
    if family in ("swap", "active_passive", "object_focus"):
        worlds = [[event(x, v, y, pos), event(y, v, x, not pos)] for x, y in ((a, b), (b, a))]
    elif family in ("negation", "relative_clause", "same_bag"):
        worlds = [[event(a, v, x, pos), event(a, v, y, not pos)] for x, y in ((b, c), (c, b))]
    elif family == "nested_clause":
        worlds = [[event(x, v, b, pos), event(y, v, b, not pos)] for x, y in ((a, c), (c, a))]
    elif family == "multi_event":
        worlds = [[event(x, v, b, pos), event(y, other, b, not pos)] for x, y in ((a, c), (c, a))]
    elif family == "word_shift":
        worlds = [[event(a, x, b, pos), event(a, y, b, not pos)] for x, y in ((v, other), (other, v))]
    elif family == "underdetermined":
        worlds = [[event(x, v, y, pos)] for x, y in ((a, b), (b, a))]
    else:
        raise ValueError(family)
    return worlds, (a, v, b)


def with_names(events, cast):
    return [{**e, "actor": cast[e["actor"]], "patient": cast[e["patient"]]} for e in events]


def query_names(q, cast):
    a, v, b = q
    return {"actor": cast[a], "predicate": v, "patient": cast[b], "polarity": "positive"}


def phrase(e, mode="active"):
    v = e["predicate"]
    positive = e["polarity"] == "positive"
    if mode == "passive":
        return ("was " if positive else "was not ") + VERBS[v] + " by"
    if mode == "get":
        return ("got " if positive else "did not get ") + VERBS[v] + " by"
    if mode == "bare":
        return ("did " if positive else "did not ") + v
    return VERBS[v] if positive else "did not " + v


def direct(e):
    return f"{e['actor']} {phrase(e)} {e['patient']}"


def passive(e, mode="passive"):
    return f"{e['patient']} {phrase(e, mode)} {e['actor']}"


def surface(family, events, held):
    """The first and second target predicates in narrative order define the two event slots."""
    e = events[0]
    a, b = e["actor"], e["patient"]
    if family == "underdetermined":
        if held:
            return f"All the note says is that {direct(e)}. The rest is unknown."
        return f"{direct(e)}. The rest was not recorded."
    f = events[1]
    if family == "swap":
        if held:
            return f"{b}, {a} {phrase(e)}. {f['patient']}, {f['actor']} {phrase(f)}."
        return f"{direct(e)}. {direct(f)}."
    if family == "negation":
        if held:
            return f"Of the two, {b} is the one {a} {phrase(e)}, and {f['patient']} the one {a} {phrase(f)}."
        return f"{a} {phrase(e)} {b} but {phrase(f)} {f['patient']}."
    if family == "active_passive":
        if held:
            return f"{passive(e, 'get')}, although {direct(f)}."
        return f"{direct(e)}. {passive(f)}."
    if family == "object_focus":
        if held:
            return f"The one {a} {phrase(e)} was {b}. The one {f['actor']} {phrase(f)} was {f['patient']}."
        return f"It was {b} that {a} {phrase(e)}. It was {f['patient']} that {f['actor']} {phrase(f)}."
    if family == "relative_clause":
        if held:
            return f"{b}, whom {a} {phrase(e)}, saw that {direct(f)}."
        return f"{a}, who {phrase(e)} {b}, {phrase(f)} {f['patient']}."
    if family == "nested_clause":
        if held:
            return f"{passive(e)}, whom {f['actor']}, who {phrase(f)} {f['patient']}, met."
        return f"{f['actor']}, who met the clerk {a} who {phrase(e)} {b}, {phrase(f)} {f['patient']}."
    if family == "multi_event":
        if held:
            return f"That {direct(e)} was noted before it emerged that {direct(f)}."
        return f"{direct(e)}. Later {direct(f)}."
    if family == "same_bag":
        if held:
            return f"As for {b}, {a} {phrase(e)} them. As for {f['patient']}, {a} {phrase(f)} them."
        return f"{direct(e)}, while {direct(f)}."
    if family == "word_shift":
        v, w = e["predicate"], f["predicate"]
        glossary = (f"Where {w} was dax and {v} mip, now {v} is dax and {w} mip. " if held
                    else f"Dax was {w}; mip was {v}. Now dax means {v} and mip means {w}. ")
        first = "did dax" if e["polarity"] == "positive" else "did not dax"
        second = "did mip" if f["polarity"] == "positive" else "did not mip"
        return glossary + f"{a} {first} {b}. {f['actor']} {second} {f['patient']}."
    raise ValueError(family)


def reference_truth(events, query):
    signature = (query["actor"], query["predicate"], query["patient"])
    evidence = {e["polarity"] for e in events
                if (e["actor"], e["predicate"], e["patient"]) == signature}
    return {frozenset(["positive"]): "yes", frozenset(["negative"]): "no"}.get(frozenset(evidence), "unknown")


def oracle_value(events, query, field):
    """Privileged semantic execution from spelled-out signed events. No answer key is accepted."""
    if field == "answer":
        supported = rejected = False
        for e in events:
            if any(e[k] != query[k] for k in ("actor", "predicate", "patient")):
                continue
            if e["polarity"] == query["polarity"]:
                supported = True
            else:
                rejected = True
        if supported != rejected:
            return "yes" if supported else "no"
        return "unknown"
    slot, attr = field.split(".")
    i = int(slot[1:]) - 1
    return events[i][attr] if i < len(events) else NO_EVENT


def question(cast, query, field):
    if field == "answer":
        return (f"Did {query['actor']} {query['predicate']} {query['patient']}? 0 yes 1 no 2 unknown",
                TRUTH_VALUES)
    slot, part = field.split(".")
    ordinal = "First" if slot == "e1" else "Second"
    if part in ("actor", "patient"):
        return f"{ordinal} {part}? 0-3 cast 4 none", (*cast, NO_EVENT)
    if part == "predicate":
        return f"{ordinal} verb? 0 help 1 call 2 follow 3 none", (*VERBS, NO_EVENT)
    return f"{ordinal} sign? 0 positive 1 negative 2 none", ("positive", "negative", NO_EVENT)


def make_prompt(cast, story, q):
    legend = " ".join(f"{i} {n}" for i, n in enumerate(cast))
    return f"Cast: {legend}.\n{story}\n{q}="


def choose_training_query(events, cast, desired, rng):
    if desired is None:
        return {**events[0], "polarity": "positive"}
    if desired in ("yes", "no"):
        sign = "positive" if desired == "yes" else "negative"
        options = [{**e, "polarity": "positive"} for e in events if e["polarity"] == sign]
    else:
        options = []
        for a in cast:
            for b in cast:
                if a == b:
                    continue
                for v in sorted({e["predicate"] for e in events}):
                    q = dict(actor=a, predicate=v, patient=b, polarity="positive")
                    if reference_truth(events, q) == "unknown":
                        options.append(q)
        options.sort(key=lambda q: (q["actor"], q["predicate"], q["patient"]))
    return rng.choice(options) if options else None


def targets_per_family(size, rng):
    each_answer, each_field = (18, 12) if size == 150 else (3, 2)
    targets = [("answer", value) for value in TRUTH_VALUES for _ in range(each_answer)]
    targets.extend((field, None) for field in FIELDS for _ in range(each_field))
    assert len(targets) == size
    rng.shuffle(targets)
    return targets


def training_block(size, rng, used):
    rows = []
    for family in FAMILIES:
        for field, desired in targets_per_family(size, rng):
            for _ in range(10000):
                cast = rng.sample(FAMILIAR, 4)
                pair, _ = make_pair(family, rng)
                events = with_names(rng.choice(pair), cast)
                story = surface(family, events, False)
                if story.casefold() in used:
                    continue
                q = choose_training_query(events, cast, desired, rng)
                if q is None:
                    continue
                ask, options = question(cast, q, field)
                result = oracle_value(events, q, field)
                if desired:
                    assert result == desired == reference_truth(events, q)
                label = str(options.index(result))
                prompt = make_prompt(cast, story, ask)
                rows.append({"text": prompt + label + "\n", "kind": "answer" if desired else "field",
                             "field": field, "phenomenon": family, "label": label})
                used.add(story.casefold())
                break
            else:
                raise RuntimeError(f"No fresh {family} {field}")
    rng.shuffle(rows)
    return rows


def histogram(rows, field):
    return dict(sorted(Counter(r[field] for r in rows).items()))


def stats(rows):
    return {"records": len(rows), "unique_prompts": len({r["text"][:-2] for r in rows}),
            "supervision": histogram(rows, "kind"), "by_field": histogram(rows, "field"),
            "by_phenomenon": histogram(rows, "phenomenon"), "label_digits": histogram(rows, "label"),
            "truth_classes": {v: sum(r["kind"] == "answer" and r["label"] == str(i) for r in rows)
                              for i, v in enumerate(TRUTH_VALUES)}}


def controls(root):
    folder = root / "Data/control"
    rng = random.Random(631202611)
    used = set()
    half = training_block(150, rng, used)
    extra = training_block(150, rng, used)
    validation = training_block(25, rng, used)
    full = half + extra
    rng.shuffle(full)
    for name, rows in (("train", full), ("train_half", half), ("validation", validation)):
        write_rows(folder / (name + ".jsonl"), rows)
    summary = {n: stats(rs) for n, rs in
               (("train", full), ("train_half", half), ("validation", validation))}
    assert set(r["text"] for r in half) < set(r["text"] for r in full)
    assert len(used) == 3250
    manifest = {"version": "r1-controlled-v1", "generation_seed": 631202611,
                "encoding": "UTF-8 / LF; only text goes to the tokenizer or model",
                "labels_per_record": 1, "splits": summary, "seen_name_vocabulary": FAMILIAR,
                "max_training_characters": max(len(r["text"]) for r in full),
                "train_sha256": hashlib.sha256((folder / "train.jsonl").read_bytes()).hexdigest(),
                "half_sha256": hashlib.sha256((folder / "train_half.jsonl").read_bytes()).hexdigest(),
                "validation_sha256": hashlib.sha256((folder / "validation.jsonl").read_bytes()).hexdigest()}
    write_json(folder / "manifest.json", manifest)
    return used


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bag(text):
    return Counter(TOKEN.findall(text))


def grammar_signature(story):
    names = set(FAMILIAR) | set(NOVEL)
    return tuple("PERSON" if w in names else "VERB" if w in VERBS else
                 "PAST" if w in VERBS.values() else w.lower() for w in TOKEN.findall(story))


def make_panel(root, known_stories):
    folder = root / "Data/panel"
    seal_file = folder / "manifest.json"
    # Scoring-side receipt retains first-release randomness for exact replay.
    secret = (json.loads(seal_file.read_text(encoding="utf-8"))["scoring_seed_hex"]
              if seal_file.is_file() else secrets.token_hex(32))
    seed = bytes.fromhex(secret)
    rng = random.Random(hashlib.sha256(seed + b"worlds").digest())
    ids = random.Random(hashlib.sha256(seed + b"identifiers").digest())
    perm = random.Random(hashlib.sha256(seed + b"file-orders").digest())
    public, key = [], []
    used = set(known_stories)
    generated_stories = set()
    all_ids = set()

    def opaque():
        while True:
            value = f"{ids.getrandbits(128):032x}"
            if value not in all_ids:
                all_ids.add(value)
                return value

    for family in FAMILIES:
        for block in range(8):
            for _ in range(10000):
                pair, abstract_query = make_pair(family, rng)
                if (pair[0][0]["polarity"] == "positive") != (block % 2 == 0):
                    continue
                ordinary = rng.sample(FAMILIAR, 4)
                fresh = rng.sample(NOVEL, 4)
                instances = []
                for quadrant, novel, held in QUADRANTS:
                    cast = fresh if novel else ordinary
                    q = query_names(abstract_query, cast)
                    for member, raw in enumerate(pair):
                        events = with_names(raw, cast)
                        story = surface(family, events, held)
                        instances.append((quadrant, cast, q, member, events, story))
                text_keys = {i[-1].casefold() for i in instances}
                if len(text_keys) == 8 and used.isdisjoint(text_keys):
                    break
            else:
                raise RuntimeError(f"No disjoint paired stories for {family}")
            used.update(text_keys)
            generated_stories.update(text_keys)
            pair_id = opaque()
            base_ids = [opaque(), opaque()]
            for quadrant, cast, q, member, events, story in instances:
                world_id = opaque()
                answer_value = reference_truth(events, q)
                assert oracle_value(events, q, "answer") == answer_value
                entity_set = sorted({e[role] for e in events for role in ("actor", "patient")})
                for field in ("answer", *FIELDS):
                    ask, values = question(cast, q, field)
                    choices = [str(i) for i in range(len(values))]
                    mapping = dict(zip(choices, values))
                    if field == "answer":
                        reference = answer_value
                    else:
                        slot, name = field.split(".")
                        index = int(slot[1:]) - 1
                        reference = events[index][name] if index < len(events) else NO_EVENT
                    label = choices[values.index(reference)]
                    oracle = choices[values.index(oracle_value(events, q, field))]
                    assert label == oracle
                    rid = opaque()
                    public.append({"id": rid, "prompt": make_prompt(cast, story, ask), "choices": choices})
                    key.append({"id": rid, "world_id": world_id, "base_world_id": base_ids[member],
                                "pair_id": pair_id, "pair_member": member, "quadrant": quadrant,
                                "phenomenon": family, "field": field, "label": label, "oracle_label": oracle,
                                "choice_values": mapping, "gold_events": events, "gold_entities": entity_set,
                                "query": q, "answer_value": answer_value, "cast": cast, "text": story})
    perm.shuffle(public)
    perm.shuffle(key)
    checks = verify_panel(public, key, known_stories)
    assert len(generated_stories) == checks["worlds"]
    write_rows(folder / "inputs.jsonl", public)
    write_rows(folder / "key.jsonl", key)
    write_json(seal_file, {"version": "r1-controlled-v1", "scoring_seed_hex": secret,
                           "public_sha256": hash_file(folder / "inputs.jsonl"),
                           "key_sha256": hash_file(folder / "key.jsonl"), **checks})
    return checks


def verify_panel(public, key, training_stories):
    lookup = {r["id"]: r for r in public}
    assert len(lookup) == len(public) == len(key) == 5760
    assert len({r["prompt"] for r in public}) == len(public)
    assert {r["id"] for r in key} == set(lookup)
    assert all(set(r) == {"id", "prompt", "choices"} for r in public)
    qa = {}
    worlds, bases, pairs, family_pairs = defaultdict(set), defaultdict(list), defaultdict(list), Counter()
    familiar_forms, held_forms = set(), set()
    truth_counts, changed_counts = Counter(), Counter()
    for row in key:
        rid, field, world_id = row["id"], row["field"], row["world_id"]
        test = lookup[rid]
        assert test["prompt"].endswith("=") and not test["prompt"].endswith(" =")
        assert test["choices"] == list(row["choice_values"])
        assert test["choices"] == [str(i) for i in range(len(test["choices"]))]
        calculated = oracle_value(row["gold_events"], row["query"], field)
        assert row["choice_values"][row["label"]] == calculated
        assert row["oracle_label"] == row["label"]
        assert field not in worlds[world_id]
        worlds[world_id].add(field)
        if field != "answer":
            continue
        assert row["text"].casefold() not in training_stories
        assert len(set(row["cast"])) == 4 and set(row["gold_entities"]) < set(row["cast"])
        assert len(row["gold_events"]) in (1, 2)
        triple_signs = {(e["actor"], e["predicate"], e["patient"]) for e in row["gold_events"]}
        assert len(triple_signs) == len(row["gold_events"])
        if calculated == "unknown":
            # Both completions of the queried literal preserve every observed signed event.
            for sign, decisive in [("positive", "yes"), ("negative", "no")]:
                completing = [*row["gold_events"], {**row["query"], "polarity": sign}]
                assert oracle_value(completing, row["query"], "answer") == decisive
        qa[world_id] = row
        pairs[row["quadrant"], row["pair_id"]].append(row)
        bases[row["base_world_id"]].append(row)
        truth_counts[calculated] += 1
        form_set = held_forms if row["quadrant"].endswith("_new_syntax") else familiar_forms
        form_set.add(grammar_signature(row["text"]))
    assert all(fields == {"answer", *FIELDS} for fields in worlds.values())
    assert len(worlds) == len(qa) == 640 and len(bases) == 160 and len(pairs) == 320
    assert familiar_forms.isdisjoint(held_forms)
    for (quadrant, _), rows in pairs.items():
        assert len(rows) == 2 and {r["pair_member"] for r in rows} == {0, 1}
        a, b = rows
        assert a["cast"] == b["cast"] and a["query"] == b["query"]
        assert a["phenomenon"] == b["phenomenon"]
        assert a["answer_value"] != b["answer_value"] and bag(a["text"]) == bag(b["text"])
        assert bag(lookup[a["id"]]["prompt"]) == bag(lookup[b["id"]]["prompt"])
        family_pairs[quadrant, a["phenomenon"]] += 1
        changed_counts["/".join(sorted([a["answer_value"], b["answer_value"]]))] += 1
    assert len(family_pairs) == 40 and set(family_pairs.values()) == {8}
    for rows in bases.values():
        assert {r["quadrant"] for r in rows} == {q[0] for q in QUADRANTS}
        assert len({r["answer_value"] for r in rows}) == 1
        def latent(r):
            names = r["cast"]
            def normalized(e):
                return (names.index(e["actor"]), e["predicate"], names.index(e["patient"]), e["polarity"])
            return tuple(map(normalized, r["gold_events"])), normalized(r["query"])
        assert len({latent(r) for r in rows}) == 1
    return {"worlds": len(worlds), "matched_worlds": len(bases), "pairs_per_quadrant": 80,
            "matched_pair_clusters": len({p[1] for p in pairs}), "pairs_per_phenomenon_per_quadrant": 8,
            "field_prompts": len(public), "oracle_correct": len(key),
            "distinct_familiar_forms": len(familiar_forms), "distinct_held_forms": len(held_forms),
            "truth_classes_worlds_all_quadrants": dict(truth_counts),
            "changed_truth_pairs_all_quadrants": dict(changed_counts)}


def audit_disk(root):
    control = root / "Data/control"
    folder = root / "Data/panel"
    full, half, val = (read_rows(control / (n + ".jsonl")) for n in ["train", "train_half", "validation"])
    assert (len(full), len(half), len(val)) == (3000, 1500, 250)
    assert {r["text"] for r in half} < {r["text"] for r in full}
    assert all(r["text"].endswith("=" + r["label"] + "\n") for r in full + val)
    assert all(r["text"].count("\n") == 3 for r in full + val)
    training_stories = [r["text"].splitlines()[1] for r in full + val]
    assert len({s.casefold() for s in training_stories}) == 3250
    nonce = re.compile(r"\b(?:" + "|".join(NOVEL) + r")\b", re.IGNORECASE)
    assert not any(nonce.search(r["text"]) for r in full + val)
    books = [root / f"Data/raw/pg{i}.txt" for i in (11, 12, 55)]
    for book in books:
        assert book.is_file(), f"Expected natural corpus {book}"
        assert not nonce.search(book.read_text(encoding="utf-8-sig")), f"Novel name in {book}"
    public, key = read_rows(folder / "inputs.jsonl"), read_rows(folder / "key.jsonl")
    checks = verify_panel(public, key, {s.casefold() for s in training_stories})
    train_forms = {grammar_signature(s) for s in training_stories}
    held_forms = {grammar_signature(r["text"]) for r in key if r["field"] == "answer"
                  and r["quadrant"].endswith("_new_syntax")}
    assert train_forms.isdisjoint(held_forms)
    for row in key:
        vocab = NOVEL if row["quadrant"].startswith("new_name") else FAMILIAR
        assert set(row["cast"]).issubset(vocab)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["public_sha256"] == hash_file(folder / "inputs.jsonl")
    assert manifest["key_sha256"] == hash_file(folder / "key.jsonl")
    assert all(manifest[k] == v for k, v in checks.items())
    return {**checks, "train_held_signature_overlap": 0, "train_test_exact_story_overlap": 0,
            "books_checked_for_novel_names": [b.name for b in books], "novel_name_matches": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--control-only", action="store_true")
    parser.add_argument("--panel-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        print(encoded(audit_disk(args.root)))
    else:
        if args.panel_only:
            known_stories = {r["text"].splitlines()[1].casefold() for n in ("train", "validation")
                             for r in read_rows(args.root / f"Data/control/{n}.jsonl")}
        else:
            known_stories = controls(args.root)
            print("Controlled training / half / validation: 3000 / 1500 / 250.")
        if not args.control_only:
            make_panel(args.root, known_stories)
            print(encoded(audit_disk(args.root)))
