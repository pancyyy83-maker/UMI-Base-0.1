"""CPU-only fixtures for the four readout arms. No benchmark data or checkpoints."""

from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readouts import MatchModel


CFG = {"vocab_size": 1024, "width": 128, "context": 32, "layers": 1, "heads": 4,
       "ff_gpt": 192, "match_dim": 32}
ARMS = ("vocab", "digits", "content", "position")


def model_for(arm):
    torch.manual_seed(19037)
    return MatchModel(CFG, arm).eval()


def inputs():
    ids = torch.tensor([[1, 11, 12, 13, 14, 20, 11, 25, 13, 31],
                        [1, 14, 12, 11, 13, 20, 14, 31,  0,  0]])
    last = torch.tensor([9, 7])
    cast = torch.tensor([[3, 1, 4, 2], [2, 4, 1, 3]])
    body = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
                         [0, 0, 0, 0, 0, 0, 1, 1, 0, 0]], dtype=torch.bool)
    digits = torch.tensor([45, 42, 47, 40])
    return ids, last, cast, body, digits


class TestReadouts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_common_backbone_and_seed_matched_independent_projection_weights(self):
        models = {a: model_for(a) for a in ARMS}
        reference = models["vocab"].backbone.state_dict()
        for arm, model in models.items():
            gold = model.backbone.state_dict()
            self.assertEqual(set(gold), set(reference))
            self.assertTrue(all(torch.equal(gold[k], reference[k]) for k in gold), arm)
        c, p = models["content"], models["position"]
        self.assertEqual(set(c.state_dict()), set(p.state_dict()))
        self.assertTrue(all(torch.equal(x, p.state_dict()[n]) for n, x in c.state_dict().items()))
        heads = [c.query, c.key, c.candidate, c.value]
        self.assertTrue(all(layer.bias is None and layer.weight.shape == (32, 128) for layer in heads))
        self.assertEqual(len({layer.weight.data_ptr() for layer in heads}), 4)
        self.assertFalse(torch.equal(c.candidate.weight, c.value.weight))
        self.assertEqual(sum(x.numel() for x in c.parameters()) - sum(x.numel() for x in models["digits"].parameters()),
                         4*128*32)

    def test_vocab_logits_digit_columns_auxiliary_mass_and_four_way_loss(self):
        args = inputs()
        ids, last, _, _, digits = args
        vocab, four = model_for("vocab"), model_for("digits")
        l_vocab, v_full = vocab(*args, return_aux=True)
        l_four, d_full = four(*args, return_aux=True)
        self.assertEqual((2, 1024), l_vocab.shape)
        self.assertEqual((2, 4), l_four.shape)
        torch.testing.assert_close(l_vocab, vocab.backbone(ids)[torch.arange(2), last])
        torch.testing.assert_close(l_vocab, v_full)
        torch.testing.assert_close(v_full, d_full)
        torch.testing.assert_close(l_four, d_full.index_select(1, digits))
        self.assertTrue(torch.all(d_full.softmax(-1).index_select(1, digits).sum(-1) < 1))
        targets = torch.tensor([1, 3])
        F.cross_entropy(l_four, targets).backward()
        F.cross_entropy(l_vocab, digits[targets]).backward()
        # Word 900 appears in neither prompt. Only the vocabulary loss supervises its output embedding here.
        self.assertEqual(torch.count_nonzero(four.backbone.token.weight.grad[900]).item(), 0)
        self.assertGreater(torch.count_nonzero(vocab.backbone.token.weight.grad[900]).item(), 0)

    def test_right_padding_and_candidate_column_permutation(self):
        args = inputs()
        ids, last, cast, body, digits = args
        padded = (F.pad(ids, (0, 3), value=999), last, cast, F.pad(body, (0, 3), value=False), digits)
        perm = torch.tensor([2, 0, 3, 1])
        for arm in ARMS:
            model = model_for(arm)
            with self.subTest(arm=arm), torch.no_grad():
                first = model(*args)
                torch.testing.assert_close(first, model(*padded), atol=2e-6, rtol=1e-5)
                if arm in ("content", "position"):
                    permuted, aux = model(ids, last, cast[:, perm], body, digits, return_aux=True)
                    torch.testing.assert_close(permuted, first[:, perm])
                    self.assertIsNone(aux)

    def test_word_content_and_absolute_position_interventions(self):
        ids = torch.tensor([[1, 11, 12, 13, 14, 24, 11, 31]])
        last = torch.tensor([7])
        cast = torch.tensor([[1, 2, 3, 4]])
        body = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 0]], dtype=torch.bool)
        digits = torch.tensor([45, 42, 47, 40])
        with torch.no_grad():
            for arm in ("content", "position"):
                model = model_for(arm)
                for head in (model.query, model.key, model.candidate, model.value):
                    head.weight.zero_()
                model.candidate.weight[0, 0] = model.value.weight[0, 0] = 1
                model.backbone.token.weight[11].zero_()
                model.backbone.token.weight[11, 0] = 1
                model.backbone.token.weight[12].copy_(-model.backbone.token.weight[11])
                model.backbone.position.weight[1].copy_(model.backbone.token.weight[11])
                model.backbone.position.weight[2].copy_(model.backbone.token.weight[12])
                original = model(ids, last, cast, body, digits)
                self.assertGreater(original[0,0].item(), original[0,1].item())
                # Exactly one allowed source position fixes attention, isolating the candidate representation.
                swapped_ids = ids.clone()
                swapped_ids[0, 1:3] = ids[0, [2, 1]]
                word_intervention = model(swapped_ids, last, cast, body, digits)
                pos = model.backbone.position.weight
                pos[[1, 2]] = pos[[2, 1]].clone()
                position_intervention = model(ids, last, cast, body, digits)
                swapped = original[:, [1, 0]]
                torch.testing.assert_close(word_intervention[:, :2], swapped if arm == "content" else original[:, :2])
                torch.testing.assert_close(position_intervention[:, :2], original[:, :2] if arm == "content" else swapped)

    def test_reference_equation_and_finite_cpu_bfloat16_gradients(self):
        args = inputs()
        ids, last, cast, body, _ = args
        body[1, 7] = False  # One legal source token on the shorter example.
        row = torch.arange(len(ids))
        for arm in ("content", "position"):
            model = model_for(arm)
            scale = CFG["match_dim"] ** -.5
            with self.subTest(arm=arm), torch.no_grad():
                z = model.backbone.token(ids)
                positions = model.backbone.position(torch.arange(ids.shape[1]))
                h = z + positions
                for block in model.backbone.blocks:
                    h = block(h)
                h = model.backbone.final_norm(h)
                reference = []
                for b in row:
                    h_body = h[b, body[b]]
                    attention = (model.key(h_body) @ model.query(h[b, last[b]]) * scale).log_softmax(0)
                    source = F.layer_norm(z[b, body[b]], (CFG["width"],))
                    candidates = z[b, cast[b]] if arm == "content" else positions[cast[b]]
                    candidates = F.layer_norm(candidates, (CFG["width"],))
                    match = model.candidate(candidates) @ model.value(source).T * scale
                    reference.append(torch.logsumexp(match + attention, dim=1))
                torch.testing.assert_close(model(*args), torch.stack(reference), atol=2e-6, rtol=2e-5)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits = model(*args)
                self.assertEqual(logits.dtype, torch.float32)
                loss = F.cross_entropy(logits, torch.tensor([0, 1]))
            loss.backward()
            for name, weight in model.named_parameters():
                self.assertIsNotNone(weight.grad, name)
                self.assertTrue(torch.isfinite(weight.grad).all().item(), name)
            for layer in (model.query, model.key, model.candidate, model.value):
                self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
            with self.assertRaisesRegex(ValueError, "body"):
                model(ids, last, cast, torch.zeros_like(body), args[-1])


if __name__ == "__main__":
    unittest.main()
