from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class FEMParameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    variant: Literal["cem", "continuum"] = "cem"
    mode: Literal["difference", "absolute"] = "difference"
    lower: Annotated[float, Field(gt=0, le=1)] = 0.05
    upper: Annotated[float, Field(ge=1)] = 5.0
    calibration_max_iterations: Annotated[int, Field(strict=True, gt=0)] = 400

    @model_validator(mode="after")
    def bounds(self):
        if self.lower >= self.upper:
            raise ValueError("lower must be less than upper")
        return self


class Parameters(FEMParameters):
    alpha: Annotated[float, Field(ge=0)] = 0.03
    tv_epsilon: Annotated[float, Field(gt=0)] = 0.1
    ftol: Annotated[float, Field(gt=0)] = 1e-8
    gtol: Annotated[float, Field(gt=0)] = 1e-6


class BackprojectionParameters(FEMParameters):
    gain: Annotated[float, Field(gt=0)] = 1.0


class TSVDParameters(FEMParameters):
    rank: Annotated[int, Field(strict=True, gt=0)] = 32
    rcond: Annotated[float, Field(gt=0, lt=1)] = 1e-6


class QuadraticParameters(FEMParameters):
    alpha: Annotated[float, Field(gt=0)] = 0.02
    prior: Literal["identity", "noser", "laplace"] = "noser"


class GaussNewtonParameters(QuadraticParameters):
    ftol: Annotated[float, Field(gt=0, lt=1)] = 1e-6
    gtol: Annotated[float, Field(gt=0)] = 1e-7


class LandweberParameters(FEMParameters):
    relaxation: Annotated[float, Field(gt=0, lt=2)] = 1.0
    gtol: Annotated[float, Field(gt=0)] = 1e-7


class SimulationTrainingParameters(FEMParameters):
    training_samples: Annotated[int, Field(strict=True, ge=2, le=2048)] = 128
    seed: Annotated[int, Field(strict=True, ge=0)] = 2024
    relative_noise: Annotated[float, Field(ge=0, le=1)] = 0.01


class GREITParameters(SimulationTrainingParameters):
    alpha: Annotated[float, Field(gt=0)] = 0.02
    target_radius_fraction: Annotated[float, Field(gt=0, le=0.3)] = 0.055


class MLPParameters(SimulationTrainingParameters):
    hidden_units: Annotated[int, Field(strict=True, ge=2, le=512)] = 48
    learning_rate: Annotated[float, Field(gt=0, le=1)] = 0.01
    weight_decay: Annotated[float, Field(ge=0)] = 1e-4


class PostprocessingParameters(MLPParameters):
    tikhonov_alpha: Annotated[float, Field(gt=0)] = 0.02
    check_data_consistency: Annotated[bool, Field(strict=True)] = True


class NeuralPriorParameters(Parameters):
    seed: Annotated[int, Field(strict=True, ge=0)] = 2024
    hidden_units: Annotated[int, Field(strict=True, ge=2, le=256)] = 32
    fourier_features: Annotated[int, Field(strict=True, ge=2, le=128)] = 12
    alpha: Annotated[float, Field(ge=0)] = 0.003


class DBarParameters(FEMParameters):
    scattering_radius: Annotated[float, Field(gt=0, le=5)] = 2.8
    spectral_half_grid: Annotated[int, Field(strict=True, ge=2, le=12)] = 5
    scattering_cap: Annotated[float, Field(gt=0, le=30)] = 8.0
    boundary_map_rcond: Annotated[float, Field(gt=0, lt=1)] = 1e-5


class DeepDBarParameters(DBarParameters):
    training_samples: Annotated[int, Field(strict=True, ge=2, le=256)] = 24
    relative_noise: Annotated[float, Field(ge=0, le=1)] = 0.01
    image_size: Annotated[int, Field(strict=True, ge=12, le=64, multiple_of=4)] = 24
    channels: Annotated[int, Field(strict=True, ge=2, le=32)] = 8
    learning_rate: Annotated[float, Field(gt=0, le=1)] = 0.004
    seed: Annotated[int, Field(strict=True, ge=0, le=2**63 - 1)] = 2024
