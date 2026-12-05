"""Round-two evaluator fixtures made from two hand-written stories."""

import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import binding_eval as ev
except ModuleNotFoundError as exc:
    if exc.name != "binding_eval":
        raise
    ev = None


def hand_pair():
    public, key, predictions = [], [], []
    cast = ["Ada", "Ben", "Cy", "Don"]
    choices = ["0", "1", "2", "3"]
    for member, (actor, patient) in enumerate([("Ada", "Ben"), ("Ben", "Ada")]):
        story = f"{actor} helps {patient}."
        for task, target in [("actor", actor), ("patient", patient), ("lookup", "Cy")]:
            item = f"opaque-{member}-{task}"
            legend = ", ".join(f"{i} {n}" for i, n in enumerate(cast))
            question = {"actor": "First actor?", "patient": "First patient?", "lookup": "Number of Cy?"}[task]
            prompt = f"Cast: {legend}.\nStory: {story}\n{question} 0-3 cast="
            label = str(cast.index(target))
            public.append({"id": item, "prompt": prompt})
            key.append(dict(id=item, panel="gate", base_pair_id="base", pair_id="pair",
                            member=member, task=task, answer=label, cast=cast, target_name=target,
                            actor=actor, patient=patient, story=story, verb="help", lookup_name="Cy",
                            sampling_block_id="block"))
            probs = {digit: 0.1 for digit in choices}
            probs[label] = 0.7
            predictions.append(dict(id=item, probs=probs, valid_mass=0.5, unrestricted_id=99))
    return public, key, predictions


class BindingEvaluatorTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(ev, "round-two evaluator has not been implemented")

    def test_four_relations_make_one_pair_and_lookup_is_independent(self):
        public, key, pred = hand_pair()
        # Member 1's actor resolves to the patient instead. Both lookups still pass.
        pred[3]["probs"] = {"0": 0.6, "1": 0.2, "2": 0.1, "3": 0.1}
        summary, worlds, pairs, failures = ev.score_rows(public, key, pred)
        panel = summary["panels"]["gate"]
        self.assertEqual((1, 0), (panel["pairs"], panel["pair_correct"]))
        self.assertEqual((2, 1), (panel["worlds"], panel["world_both_correct"]))
        self.assertEqual((1, 2, 2), (panel["actor_correct"], panel["patient_correct"], panel["lookup_correct"]))
        self.assertEqual(2, panel["lookup_total"])
        self.assertEqual(1, panel["same_person_errors"])
        self.assertAlmostEqual(-(math.log(.7) + math.log(.2)) / 2, panel["tasks"]["actor"]["nll"])
        self.assertEqual(0.5, panel["tasks"]["actor"]["mean_option_mass"])
        self.assertEqual(1, panel["tasks"]["actor"]["confusion"][1][0])
        self.assertEqual(1, panel["by_verb"]["help"]["pairs"])
        self.assertEqual(2, panel["lookup_by_target_role"]["distractor"]["correct"])
        self.assertEqual(1, panel["by_true_role_positions"]["1->0"]["same_person_errors"])
        self.assertEqual(public[0]["prompt"], worlds[0]["decisions"]["actor"]["prompt"])
        self.assertEqual("Ada helps Ben.", worlds[0]["story"])
        self.assertEqual("block", pairs[0]["sampling_block_id"])
        self.assertEqual({"actor": "1", "patient": "0", "lookup": "2"}, pairs[0]["gold_digits"][1])
        self.assertFalse(pairs[0]["pair_correct"])
        self.assertTrue(failures)
        self.assertEqual((summary, worlds, pairs, failures),
                         ev.score_rows(public[::-1], key[::-1], pred[::-1]))

    def test_lookup_error_does_not_change_pair_numerator_and_ties_use_lowest_digit(self):
        public, key, pred = hand_pair()
        pred[2]["probs"] = {"3": .1, "2": .4, "1": .4, "0": .1}
        summary, worlds, pairs, failures = ev.score_rows(public, key, pred)
        panel = summary["panels"]["gate"]
        self.assertEqual(1, panel["pair_correct"])
        self.assertEqual(1, panel["lookup_correct"])
        self.assertEqual(1, panel["tasks"]["lookup"]["tie_count"])
        self.assertEqual("1", worlds[0]["decisions"]["lookup"]["predicted"])
        self.assertTrue(pairs[0]["roles_reverse_with_evidence"])
        self.assertTrue(failures)

    def test_missing_ids_repeated_tasks_invalid_cast_and_non_swapped_pairs_fail_closed(self):
        public, key, pred = hand_pair()
        cases = [(public[:-1], key, pred), (public, key + [key[0]], pred),
                 (public, key, pred[:-1]), (public[:3], key[:3], pred[:3])]
        for mutation in ("duplicate_task", "wrong_cast", "unchanged_pair", "invalid_digit",
                         "public_leak", "mismatched_story", "crossed_public_questions", "invalid_probability"):
            a, b, c = copy.deepcopy((public, key, pred))
            if mutation == "duplicate_task":
                b[1]["task"] = "actor"
            elif mutation == "wrong_cast":
                b[0]["cast"][0] = "Oops"
            elif mutation == "unchanged_pair":
                for k in b[3:]:
                    k.update(actor="Ada", patient="Ben")
                    if k["task"] != "lookup":
                        k.update(target_name=k[k["task"]], answer=str(k["cast"].index(k[k["task"]])))
            elif mutation == "invalid_digit":
                b[0]["answer"] = "4"
            elif mutation == "public_leak":
                a[0]["actor"] = "Ada"
            elif mutation == "mismatched_story":
                b[0]["story"] = "a different statement"
            elif mutation == "crossed_public_questions":
                a[0]["prompt"], a[1]["prompt"] = a[1]["prompt"], a[0]["prompt"]
            else:
                c[0]["probs"]["0"] = 2
            cases.append((a, b, c))
        for index, args in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                ev.score_rows(*args)

    def test_frozen_rows_have_stable_hash_and_key_scoring_is_a_separate_phase(self):
        a, b, c = hand_pair()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "frozen.jsonl.gz"
            ev.write_gzip(output, c)
            h = ev.file_sha256(output)
            ev.write_gzip(output, c)
            self.assertEqual(h, ev.file_sha256(output))
            self.assertEqual(c, ev.load_rows(output))

    def test_transfer_requires_identical_base_evidence_and_sampling_blocks_across_panels(self):
        public, key, pred = [], [], []
        for panel in ev.PANELS["transfer"]:
            a, b, c = hand_pair()
            for u, k, p in zip(a, b, c):
                u["id"] = k["id"] = p["id"] = f"{panel}-{u['id']}"
                k.update(panel=panel, pair_id=panel + "-pair")
            public.extend(a)
            key.extend(b)
            pred.extend(c)
        result = ev.score_rows(public, key, pred, stage="transfer", pairs_per_panel=1)[0]
        self.assertEqual(6, result["pairs"])
        self.assertEqual(1, result["unique_sampling_blocks"])
        for row in key[-6:]:
            row["sampling_block_id"] = "misaligned-twin"
        with self.assertRaisesRegex(ValueError, "across panels"):
            ev.score_rows(public, key, pred, stage="transfer", pairs_per_panel=1)

    def test_mock_model_reads_after_eos_and_final_equals_with_right_padding(self):
        import torch

        class TinyTokenizer:
            def token_to_id(self, name):
                return {"<eos>": 1, "<pad>": 0}[name]

            def encode(self, text, add_special_tokens=False):
                assert not add_special_tokens
                return SimpleNamespace(ids=[4 + int(c) if c in "0123" else 3 if c == "=" else 2 for c in text])

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0., dtype=torch.float64))
                self.cfg = {"context": 256}

            def forward(self, tokens):
                self.seen = tokens.clone()
                self.assertions = (self.training, self.weight.dtype)
                logits = torch.zeros((*tokens.shape, 9), device=tokens.device)
                logits[:, :, 5] = 8 * ((tokens == 3) & (tokens[:, 0:1] == 1)).float()
                return logits

        public = [{"id": "b", "prompt": "aa="}, {"id": "a", "prompt": "a="}]
        tokenizer, model = TinyTokenizer(), TinyModel()
        self.assertTrue(hasattr(ev, "predict_blind"), "blind inference is missing")
        blind, meta = ev.predict_blind(model, tokenizer, public, device="cpu")
        self.assertEqual([[1, 2, 3, 0], [1, 2, 2, 3]], model.seen.tolist())
        self.assertEqual((False, torch.float32), model.assertions)
        self.assertEqual((3, 4), (meta["min_prompt_tokens"], meta["max_prompt_tokens"]))
        self.assertEqual(["a", "b"], [r["id"] for r in blind])
        self.assertTrue(all(r["probs"]["1"] > .99 and r["unrestricted_id"] == 5 for r in blind))
        self.assertAlmostEqual(math.exp(8)/(math.exp(8)+3), blind[0]["probs"]["1"])
        self.assertAlmostEqual((math.exp(8)+3)/(math.exp(8)+8), blind[0]["valid_mass"])
        self.assertAlmostEqual(blind[0]["valid_mass"], sum(blind[0]["raw_option_probs"].values()))

        class MergedDigit(TinyTokenizer):
            def encode(self, text, add_special_tokens=False):
                if text.endswith("=2"):
                    return SimpleNamespace(ids=[2, 8])
                return super().encode(text, add_special_tokens)

        with self.assertRaisesRegex(ValueError, "boundary"):
            ev.predict_blind(model, MergedDigit(), public, device="cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "weights.pt"
            checkpoint.write_bytes(b"synthetic identity for injected fixture model")
            public, key, _ = hand_pair()
            public_path, key_path = root / "public.jsonl", root / "sealed.jsonl"
            public_path.write_text("\n".join(map(json.dumps, public)) + "\n", encoding="utf-8")
            loader = lambda path, device: (model, tokenizer)
            ev.freeze_predictions(checkpoint, public_path, root, loader, device="cpu")
            self.assertFalse(key_path.exists())
            key_path.write_text("\n".join(map(json.dumps, key[::-1])) + "\n", encoding="utf-8")
            summary = ev.score_frozen("gate", checkpoint, public_path, key_path, root, pairs_per_panel=1)
            self.assertEqual(6, summary["raw_item_count"])
            for k, path in [("weights_sha256", checkpoint), ("public_sha256", public_path),
                            ("key_sha256", key_path), ("blind_sha256", root / "blind.jsonl.gz")]:
                self.assertEqual(ev.file_sha256(path), summary[k])
            (root / "blind.jsonl.gz").write_bytes(b"altered blind content")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                ev.score_frozen("gate", checkpoint, public_path, root / "deliberately-absent", root,
                                pairs_per_panel=1)


if __name__ == "__main__":
    unittest.main()
