"""Hand-worked scoring fixtures. These tests do not use any panel or model outputs."""

import copy
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from score_structure import score_panel


FAMILIAR = "familiar_name_familiar_syntax"
NEW_NAMES = "new_name_familiar_syntax"
ROLE = ["Ada", "Bea", "Cy", "Dee", "none"]
VALUES = {
    "answer": ["yes", "no", "unknown"],
    "actor": ROLE,
    "predicate": ["help", "call", "follow", "none"],
    "patient": ROLE,
    "polarity": ["positive", "negative", "none"],
}


def event(actor="Ada", predicate="help", patient="Bea", polarity="positive"):
    return dict(actor=actor, predicate=predicate, patient=patient, polarity=polarity)


def hand_pair(quadrant=FAMILIAR):
    key, predictions = [], []
    for member in (0, 1):
        truth = event(polarity=("positive", "negative")[member])
        world = f"{quadrant}-{member}"
        fields = {"answer": ("yes", "no")[member]}
        for slot in ("e1", "e2"):
            for attr in ("actor", "predicate", "patient", "polarity"):
                fields[f"{slot}.{attr}"] = truth[attr] if slot == "e1" else "none"
        for field, value in fields.items():
            options = {str(i): s for i, s in enumerate(VALUES[field.split(".")[-1]])}
            code = {term: c for c, term in options.items()}[value]
            idx = world + "/" + field
            key.append(dict(id=idx, world_id=world, base_world_id=f"base-{member}",
                            pair_id="same-pair", pair_member=member, quadrant=quadrant,
                            phenomenon="negation", field=field, label=code, oracle_label=code,
                            choice_values=options, gold_events=[truth.copy()], query=event(),
                            cast=ROLE[:4], text="hand-authored fixture"))
            predictions.append(dict(id=idx, choices=list(options),
                                    probs=[float(c == code) for c in options], valid_mass=0.6))
    return key, predictions


def assign(key, predictions, member, field, values):
    for item, pred in zip(key, predictions):
        if item["pair_member"] == member and item["field"] == field:
            if isinstance(values, str):
                values = {values: 1.0}
            pred["probs"] = [values.get(item["choice_values"][c], 0.0) for c in pred["choices"]]
            return
    raise AssertionError((member, field))


class StructureScoresTest(unittest.TestCase):
    def test_entity_set_roles_absence_and_answer_are_distinct(self):
        key, pred = hand_pair()
        assign(key, pred, 0, "e1.actor", "Bea")
        assign(key, pred, 0, "e1.patient", "Ada")
        assign(key, pred, 0, "e2.actor", "Cy")
        assign(key, pred, 1, "e1.patient", "none")
        assign(key, pred, 0, "answer", {"yes": 0.7, "no": 0.2, "unknown": 0.1})
        assign(key, pred, 1, "answer", {"yes": 0.1, "no": 0.1, "unknown": 0.8})
        summary, worlds, failures, confusion = score_panel(key, list(reversed(pred)))
        totals = summary["all"]
        self.assertEqual((3, 1, 1), tuple(totals["entities"][x] for x in ("tp", "fp", "fn")))
        self.assertEqual(0.75, totals["entities"]["micro_f1"])
        self.assertEqual({"correct": 1, "total": 4, "accuracy": 0.25}, totals["roles_known"])
        self.assertEqual(totals["roles_known"], totals["roles_all"])
        self.assertEqual(0, totals["structure"]["correct"])
        self.assertEqual(1, totals["pair_both"]["total"])
        self.assertEqual(0, totals["pair_both"]["correct"])
        answer = totals["answer"]
        self.assertEqual(0.5, answer["accuracy"])
        self.assertAlmostEqual(-math.log(.07) / 2, answer["nll"])
        self.assertAlmostEqual(0.8, answer["brier"])
        self.assertAlmostEqual(0.55, answer["ece"])
        self.assertAlmostEqual(0.75, answer["mean_confidence"])
        self.assertEqual(10, len(answer["reliability"]))
        self.assertEqual(1, answer["reliability"][7]["count"])
        self.assertEqual(1, answer["reliability"][8]["count"])
        self.assertEqual(1, confusion["answer"]["no"]["unknown"])
        self.assertEqual(1, confusion["e2.actor"]["none"]["Cy"])
        self.assertEqual(2, len(worlds))
        self.assertTrue(failures)

    def test_pair_is_counted_once_in_each_quadrant_with_the_same_base_pair(self):
        k1, p1 = hand_pair()
        k2, p2 = hand_pair(NEW_NAMES)
        assign(k2, p2, 0, "answer", "no")
        summary, worlds, _, _ = score_panel(k1 + k2, p1 + p2)
        self.assertEqual({"correct": 1, "total": 2, "accuracy": 0.5}, summary["all"]["pair_both"])
        self.assertEqual(2, summary["all"]["base_worlds"])
        self.assertEqual(0.5, summary["by_phenomenon"]["negation"]["pair_both"]["accuracy"])
        self.assertEqual(0, summary["by_quadrant_phenomenon"][NEW_NAMES]["negation"]["pair_both"]["accuracy"])
        self.assertEqual(1, summary["by_quadrant"][FAMILIAR]["pair_both"]["accuracy"])
        self.assertEqual(2, sum(w["pair_both_correct"] for w in worlds))
        self.assertIsNone(summary["all"]["answer"]["nll"])
        self.assertEqual(1, summary["all"]["answer"]["zero_gold_probability_count"])

    def test_unknown_role_and_absent_slot_are_scored_differently(self):
        key, pred = hand_pair()
        for row, p in zip(key, pred):
            if row["pair_member"] != 0:
                continue
            row["gold_events"][0]["patient"] = "unknown"
            if row["field"] == "e1.patient":
                row["choice_values"]["5"] = "unknown"
                row["label"] = row["oracle_label"] = "5"
                p["choices"].append("5")
                p["probs"] = [0., 0., 0., 0., 1., 0.]
            if row["field"] == "answer":
                row["label"] = row["oracle_label"] = "2"
                p["probs"] = [0., 0., 1.]
        summary, _, _, _ = score_panel(key, pred)
        self.assertEqual({"correct": 3, "total": 3, "accuracy": 1.0}, summary["all"]["roles_known"])
        self.assertEqual({"correct": 3, "total": 4, "accuracy": 0.75}, summary["all"]["roles_all"])
        self.assertEqual(1.0, summary["all"]["entities"]["micro_f1"])
        self.assertEqual(1, summary["all"]["structure"]["correct"])
        # An invented inactive-slot polarity must also break exact structure.
        assign(key, pred, 1, "e2.polarity", "negative")
        self.assertEqual(0, score_panel(key, pred)[0]["all"]["structure"]["correct"])

    def test_semantic_oracle_executes_positive_negative_and_open_world_queries(self):
        key, _ = hand_pair()
        for row in key:
            if row["pair_member"] == 0:
                row["query"]["predicate"] = "follow"
                if row["field"] == "answer":
                    row["label"] = row["oracle_label"] = "2"
        summary, worlds, failures, _ = score_panel(key, None)
        self.assertEqual("semantic_oracle", summary["mode"])
        self.assertEqual(["unknown", "no"], [w["predicted_answer"] for w in worlds])
        self.assertEqual(1.0, summary["all"]["structure"]["accuracy"])
        self.assertEqual(1.0, summary["all"]["pair_both"]["accuracy"])
        self.assertEqual(0.0, summary["all"]["answer"]["brier"])
        self.assertFalse(failures)
        # Independent execution must detect a false stored oracle answer.
        key[0]["oracle_label"] = "0"
        with self.assertRaisesRegex(ValueError, "oracle"):
            score_panel(key, None)

    def test_ties_follow_numeric_label_even_when_candidates_are_permuted(self):
        key, pred = hand_pair()
        pred[0].update(choices=["2", "1", "0"], probs=[.5, .5, 0.])
        _, worlds, _, _ = score_panel(key, pred)
        self.assertEqual("no", worlds[0]["predicted_answer"])

    def test_input_join_coverage_and_distributions_are_strict(self):
        key, pred = hand_pair()
        bad_options = copy.deepcopy(pred)
        bad_options[0]["choices"] = ["0", "0", "2"]
        bad_mass = copy.deepcopy(pred)
        bad_mass[0]["probs"] = [0.9, 0.4, 0.]
        invalid_mass = copy.deepcopy(pred)
        invalid_mass[0]["valid_mass"] = float("nan")
        for setup in [(key, pred[:-1]), (key, pred + [dict(pred[0], id="foreign")]),
                      (key + [key[0]], pred), (key, pred + [pred[0]]),
                      (key[:-1], pred[:-1]), (key, bad_options), (key, bad_mass), (key, invalid_mass),
                      (key[:9], pred[:9])]:
            with self.subTest(keys=len(setup[0]), predictions=len(setup[1])):
                with self.assertRaises(ValueError):
                    score_panel(*setup)

    def test_unknown_quadrants_and_wrong_answer_vocabularies_are_detected(self):
        key, pred = hand_pair()
        for row in key:
            row["quadrant"] = "mistyped_quadrant"
        with self.assertRaisesRegex(ValueError, "quadrant"):
            score_panel(key, pred)
        for row in key:
            row["quadrant"] = FAMILIAR
            if row["field"] == "answer":
                row["choice_values"]["2"] = "unasked"
        with self.assertRaisesRegex(ValueError, "answer"):
            score_panel(key, pred)

    def test_cli_publishes_all_files_and_can_score_a_single_separate_oracle(self):
        key, pred = hand_pair()
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch)
            key_path = folder / "fixture.jsonl"
            key_path.write_text("\n".join(json.dumps(r) for r in key) + "\n", encoding="utf-8")
            pred_path = folder / "blind.jsonl.gz"
            with gzip.open(pred_path, "wt", encoding="utf-8") as stream:
                for row in reversed(pred):
                    stream.write(json.dumps(row) + "\n")
            cli = [sys.executable, "-B", str(Path(__file__).with_name("score_structure.py")),
                   "--key", str(key_path), "--out", str(folder)]
            subprocess.run([*cli, "--pred", str(pred_path)], check=True, capture_output=True)
            first = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual("blind_predictions", first["mode"])
            self.assertEqual(18, first["all"]["item_rows"])
            with gzip.open(folder / "worlds.jsonl.gz", "rt", encoding="utf-8") as stream:
                self.assertEqual(2, len([json.loads(line) for line in stream]))
            self.assertEqual("", (folder / "failures.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(1, json.loads((folder / "confusion.json").read_text())["answer"]["yes"]["yes"])
            subprocess.run([*cli, "--oracle"], check=True, capture_output=True)
            second = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual("semantic_oracle", second["mode"])
            self.assertEqual(1.0, second["all"]["answer"]["mean_valid_mass"])
            self.assertEqual(first["all"]["structure"], second["all"]["structure"])


if __name__ == "__main__":
    unittest.main()
