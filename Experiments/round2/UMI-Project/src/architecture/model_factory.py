"""Keep the baseline definition independent of candidate-model implementations."""
from network import LanguageModel as GPT


def LanguageModel(cfg, kind='gpt'):
    if kind=='gpt':
        return GPT(cfg)
    if kind in ('candidate','ablation'):
        from candidate import RoutedLanguageModel
        return RoutedLanguageModel(cfg,kind)
    raise ValueError(f'Unknown model: {kind}')
