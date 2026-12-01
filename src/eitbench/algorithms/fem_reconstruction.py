"""Shared calibrated FEM workflow for the additional reconstruction methods."""

from dataclasses import dataclass

import numpy as np

from ..core.run_controls import BudgetExhausted, WorkLedger
from ..core.schema import ReconstructionResult
from ..operators.forward import ForwardModel
from .calibration import calibrate


@dataclass
class Point:
    relative: np.ndarray
    prediction: np.ndarray
    state: np.ndarray
    factorization: object
    residual: np.ndarray

    @property
    def loss(self):
        return 0.5 * float(self.residual @ self.residual)


class Inversion:
    def __init__(self, case, config, ledger, calibration):
        self.parameters, self.controls = config.parameters, config.run_controls
        self.ledger = ledger
        self.metadata = {"voltage_normalization_source": "reference"}
        self.history = []
        self.report = {}
        data = case.data
        self.mask = data["measurement_mask"]
        reference = data["reference_voltages_V"]
        self.scale = np.linalg.norm(reference[self.mask])
        if self.scale < 1e-12:
            self.scale = np.linalg.norm(reference)
            self.metadata["voltage_normalization_source"] = "full_reference"
        if not np.isfinite(self.scale) or self.scale < 1e-12:
            raise ValueError("reference voltages have no usable norm")
        self.background = calibration["background"]
        self.forward = ForwardModel(
            case.mesh,
            data["currents_A"],
            data["measurement_matrix"],
            float(data["thickness_m"]),
            self.parameters.variant,
            calibration["contact"],
            ledger,
        )
        relative = np.ones(self.forward.n)
        self.baseline, state, factorization = self.forward.solve(
            relative * self.background
        )
        self.target = data["voltages_V"]
        if self.parameters.mode == "difference":
            self.target = self.baseline + (self.target - reference)
        self.initial = self.point(relative, self.baseline, state, factorization)
        self.accepted = None

    def point(self, relative, prediction, state, factorization):
        residual = (self.target - prediction)[self.mask] / self.scale
        point = Point(relative, prediction, state, factorization, residual)
        if not np.isfinite(point.loss):
            raise FloatingPointError("nonfinite voltage loss")
        return point

    def trial(self, relative):
        self.ledger.check()
        if not np.isfinite(relative).all():
            raise FloatingPointError("nonfinite relative conductivity estimate")
        relative = np.clip(relative, self.parameters.lower, self.parameters.upper)
        return self.point(relative, *self.forward.solve(relative * self.background))

    def jacobian(self, point):
        return (self.background / self.scale) * self.forward.conductivity_jacobian(
            point.state, point.factorization, self.mask
        )

    def accept(self, point, objective=None):
        self.accepted = point
        self.history.append(
            dict(
                iteration=len(self.history),
                objective=point.loss if objective is None else float(objective),
                data_loss=point.loss,
            )
        )


class FEMReconstruction:
    def __init__(self, solve):
        self.solve = solve

    def run(self, case, config):
        ledger = WorkLedger(config.run_controls)
        calibration, cal_info = calibrate(case, config.parameters, ledger)
        if calibration is None or cal_info["status"] in {
            "resource_exhausted",
            "numerical_error",
        }:
            return ReconstructionResult(
                None,
                None,
                None,
                None,
                cal_info["status"],
                cal_info["stopping_reason"],
                calibration=cal_info,
                work=ledger.snapshot(),
                metadata={"stopped_phase": "calibration"},
            )
        inverse = None
        try:
            inverse = Inversion(case, config, ledger, calibration.payload)
            if config.run_controls.max_iterations == 0:
                inverse.accept(inverse.initial)
                status, reason = "max_iterations", "max_iterations"
            else:
                status, reason = self.solve(inverse)
        except BudgetExhausted as exc:
            status, reason = "resource_exhausted", str(exc)
        except (
            ValueError,
            ArithmeticError,
            RuntimeError,
            np.linalg.LinAlgError,
        ) as exc:
            status, reason = "numerical_error", str(exc)
        if inverse is None:
            return ReconstructionResult(
                None,
                None,
                None,
                None,
                status,
                reason,
                calibration=cal_info,
                work=ledger.snapshot(),
                metadata={"stopped_phase": "baseline"},
            )
        accepted = inverse.accepted
        history = inverse.history
        info = dict(
            status=status,
            success=status == "converged",
            stopping_reason=reason,
            iterations=max(0, len(history) - 1),
            history=history,
            initial_objective=history[0]["objective"] if history else None,
            final_objective=history[-1]["objective"] if history else None,
        )
        info.update(inverse.report)
        return ReconstructionResult(
            inverse.background * accepted.relative if accepted else None,
            accepted.prediction if accepted else None,
            inverse.baseline,
            accepted.state[: inverse.forward.n] if accepted else None,
            status,
            reason,
            cal_info,
            info,
            ledger.snapshot(),
            metadata={"stopped_phase": "reconstruction", **inverse.metadata},
        )
