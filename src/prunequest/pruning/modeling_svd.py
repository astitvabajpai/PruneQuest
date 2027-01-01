"""Self-contained HF checkpoint implementation. Shipped with factorized exports."""

from torch import nn


class FactorizedLinear(nn.Module):
    """An input projection followed by an output projection with the original bias."""

    def __init__(self, source: nn.Linear, rank: int):
        super().__init__()
        self.in_features = source.in_features
        self.out_features = source.out_features
        if type(rank) is not int or not 0 < rank <= min(self.in_features, self.out_features):
            raise ValueError(f"Invalid factorization rank {rank}")
        options = dict(device=source.weight.device, dtype=source.weight.dtype)
        self.reduce = nn.Linear(self.in_features, rank, bias=False, **options)
        self.expand = nn.Linear(rank, self.out_features, bias=source.bias is not None, **options)
        self.train(source.training)

    def forward(self, x):
        return self.expand(self.reduce(x))


class _WithFactors:
    def __init__(self, config):
        super().__init__(config)
        for path, rank in config.prunequest_svd.items():
            parent, name = path.rsplit(".", 1)
            module = self.get_submodule(parent)
            source = getattr(module, name)
            if type(source) is not nn.Linear:
                raise ValueError(f"Expected a dense linear projection at {path}")
            setattr(module, name, FactorizedLinear(source, rank))


def model_class(model_type):
    from transformers import LlamaForCausalLM, MistralForCausalLM, Qwen2ForCausalLM

    parent = {"llama": LlamaForCausalLM, "mistral": MistralForCausalLM, "qwen2": Qwen2ForCausalLM}[model_type]
    return type("SVD" + parent.__name__, (_WithFactors, parent), {"__module__": __name__})


def __getattr__(name):
    for family, prefix in (("llama", "Llama"), ("qwen2", "Qwen2"), ("mistral", "Mistral")):
        if name == f"SVD{prefix}ForCausalLM":
            return model_class(family)
    raise AttributeError(name)
