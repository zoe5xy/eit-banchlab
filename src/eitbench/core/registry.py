from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec

from .algorithm_specs import describe
from .config import CONFIG_MODELS


_SOLVERS = {
    "backprojection": ("classical", "backprojection"),
    "tsvd": ("classical", "tsvd"),
    "tikhonov": ("classical", "tikhonov"),
    "gauss_newton": ("classical", "gauss_newton"),
    "landweber": ("classical", "landweber"),
    "greit": ("simulation_training", "greit"),
    "mlp_direct": ("learning", "direct"),
    "mlp_postprocess": ("learning", "postprocess"),
    "neural_prior": ("learning", "neural_prior"),
    "dbar": ("dbar", "dbar"),
    "deep_dbar": ("deep_dbar", "deep_dbar"),
}


@dataclass(frozen=True)
class AlgorithmEntry:
    name: str = "lbfgsb_tv"

    def describe(self, variant=None):
        return describe(variant, algorithm=self.name)


def list_algorithms():
    return list(CONFIG_MODELS)


def get_algorithm_entry(name):
    if name not in CONFIG_MODELS:
        raise KeyError(name)
    return AlgorithmEntry(name)


def get_algorithm(name):
    get_algorithm_entry(name)
    if name == "deep_dbar" and find_spec("torch") is None:
        raise ValueError("Deep D-bar needs PyTorch. Install eit-benchlab[deep].")
    if name == "lbfgsb_tv":
        from ..algorithms.lbfgsb_tv import LBFGSBTV

        return LBFGSBTV()
    from ..algorithms.fem_reconstruction import FEMReconstruction

    module, method = _SOLVERS[name]
    return FEMReconstruction(
        getattr(import_module(f"..algorithms.{module}", __package__), method)
    )
