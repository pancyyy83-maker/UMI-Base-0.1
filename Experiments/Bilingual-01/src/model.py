"""Architecture registry shared by pretraining, supervised training and inference."""
import torch
from network import LanguageModel

ARCHITECTURES = {"gpt": LanguageModel}


def geometry(width=512, layers=8, context=256):
    return dict(architecture="gpt", vocab_size=12288, width=width, heads=width // 64,
                ff_gpt=4 * width, layers=layers, context=context)


def build_model(cfg):
    return ARCHITECTURES[cfg["architecture"]](cfg)


def optimizer_for(model, lr, weight_decay):
    groups = []
    for decay in (True, False):
        params = [p for p in model.parameters() if (p.ndim >= 2) == decay]
        groups.append(dict(params=params, weight_decay=weight_decay if decay else 0.0))
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=True)
