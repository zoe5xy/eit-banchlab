from pathlib import Path
from typing import Literal
import yaml
from pydantic import BaseModel, ConfigDict, Field, create_model

from ..algorithms import parameters as p
from .run_controls import RunControls


class Deployment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    device: Literal["cpu"] = "cpu"


class RunConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_controls: RunControls = Field(default_factory=RunControls)
    deployment: Deployment = Field(default_factory=Deployment)


class AlgorithmConfig(RunConfiguration):
    name: Literal["lbfgsb_tv"] = "lbfgsb_tv"
    parameters: p.Parameters = Field(default_factory=p.Parameters)


_METHOD_CONFIGS = {
    "backprojection": (p.BackprojectionParameters, 1),
    "tsvd": (p.TSVDParameters, 1),
    "tikhonov": (p.QuadraticParameters, 1),
    "gauss_newton": (p.GaussNewtonParameters, 12),
    "landweber": (p.LandweberParameters, 30),
    "greit": (p.GREITParameters, 1),
    "mlp_direct": (p.MLPParameters, 100),
    "mlp_postprocess": (p.PostprocessingParameters, 100),
    "neural_prior": (p.NeuralPriorParameters, 60),
    "dbar": (p.DBarParameters, 1),
    "deep_dbar": (p.DeepDBarParameters, 20),
}
CONFIG_MODELS = {"lbfgsb_tv": AlgorithmConfig}
for _name, (_parameters, _iterations) in _METHOD_CONFIGS.items():
    CONFIG_MODELS[_name] = create_model(
        "".join(part.title() for part in _name.split("_")) + "Config",
        __base__=RunConfiguration,
        name=(Literal[_name], _name),
        parameters=(_parameters, Field(default_factory=_parameters)),
        run_controls=(
            RunControls,
            Field(
                default_factory=lambda count=_iterations: RunControls(
                    max_iterations=count
                )
            ),
        ),
    )


def prepare_config(config=None, *, host_caps=None, algorithm=None):
    if isinstance(config, (str, Path)):
        config = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    if isinstance(config, RunConfiguration):
        # Revalidate nested models too: callers may have mutated a typed config.
        config = config.model_dump()
    if config is None:
        config = {}
    name = config.get("name", "lbfgsb_tv") if isinstance(config, dict) else "lbfgsb_tv"
    if algorithm is not None:
        name = algorithm
    if not isinstance(name, str) or name not in CONFIG_MODELS:
        raise ValueError(f"unknown algorithm: {name!r}")
    model = CONFIG_MODELS[name]
    if isinstance(config, dict) and isinstance(config.get("run_controls"), dict):
        defaults = model().run_controls.model_dump()
        config = {**config, "run_controls": defaults | config["run_controls"]}
    resolved = model.model_validate(config)
    return resolved.model_copy(
        update={"run_controls": resolved.run_controls.capped(host_caps)}
    )
