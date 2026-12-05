"""Four registered readouts on the same causal GPT backbone."""

from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backbone import LanguageModel


class MatchModel(nn.Module):
    """Score the next vocabulary token, four digit tokens, or four printed cast entries."""

    def __init__(self, cfg, arm):
        super().__init__()
        if arm not in ("vocab", "digits", "content", "position"):
            raise ValueError(f"Unknown readout arm: {arm}")
        self.arm = arm
        # Every arm consumes exactly the same initial random draws for the GPT.
        self.backbone = LanguageModel(cfg)
        if arm in ("content", "position"):
            width, dimension = cfg["width"], cfg["match_dim"]
            if dimension <= 0:
                raise ValueError("match_dim must be positive")
            self.scale = dimension ** -0.5
            self.query = nn.Linear(width, dimension, bias=False)
            self.key = nn.Linear(width, dimension, bias=False)
            self.candidate = nn.Linear(width, dimension, bias=False)
            self.value = nn.Linear(width, dimension, bias=False)

    def forward(self, ids, last, cast_pos, body_mask, digit_ids, return_aux=False):
        """Use digit-ordered cast positions and a whole-body mask supplied by the public-text parser.

        Vocabulary logits have shape [B,V]. All other task logits have shape [B,4].
        With return_aux=True the second result is the native vocabulary logits for
        vocab/digits, and None for the two matching arms.
        """
        batch, length = ids.shape
        if length < 1 or length > self.backbone.cfg["context"]:
            raise ValueError("prompt length outside backbone context")
        if last.shape != (batch,) or cast_pos.shape != (batch, 4) or body_mask.shape != ids.shape:
            raise ValueError("last, cast positions or body mask have incompatible shapes")
        if body_mask.dtype != torch.bool or digit_ids.shape != (4,):
            raise ValueError("expected a Boolean body mask and four digit token IDs")
        positions = self.backbone.position(torch.arange(length, device=ids.device))
        words = self.backbone.token(ids)
        hidden = words + positions
        for block in self.backbone.blocks:
            hidden = block(hidden)
        hidden = self.backbone.final_norm(hidden)
        rows = torch.arange(batch, device=ids.device)
        final = hidden[rows, last]

        if self.arm in ("vocab", "digits"):
            full = F.linear(final, self.backbone.token.weight)
            task = full if self.arm == "vocab" else full.index_select(1, digit_ids)
            return (task, full) if return_aux else task

        if not body_mask.any(dim=1).all():
            raise ValueError("each prompt must have at least one body token")
        # The position arm changes only the candidate source. Both arms compare
        # against original word embeddings at eligible body positions.
        candidates = words[rows[:, None], cast_pos] if self.arm == "content" else positions[cast_pos]
        with torch.autocast(device_type=ids.device.type, enabled=False):
            z_candidates = F.layer_norm(candidates.float(), (words.size(-1),))
            z_words = F.layer_norm(words.float(), (words.size(-1),))
            q = F.linear(final.float(), self.query.weight.float())
            k = F.linear(hidden.float(), self.key.weight.float())
            u = F.linear(z_candidates, self.candidate.weight.float())
            v = F.linear(z_words, self.value.weight.float())
            attention = torch.bmm(q.unsqueeze(1), k.transpose(1, 2)).squeeze(1) * self.scale
            similarity = torch.bmm(u, v.transpose(1, 2)) * self.scale
            # Subtract the log attention normalizer after summing over eligible
            # positions. Mask both reductions directly, avoiding log(softmax(·)).
            minimum = torch.finfo(attention.dtype).min
            log_normalizer = attention.masked_fill(~body_mask, minimum).logsumexp(dim=1, keepdim=True)
            combined = (attention[:, None, :] + similarity).masked_fill(~body_mask[:, None, :], minimum)
            task = combined.logsumexp(dim=2) - log_normalizer
        return (task, None) if return_aux else task
