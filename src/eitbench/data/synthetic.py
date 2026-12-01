"""Deterministic two-inclusion benchmark with independent forward and inverse grids."""

import numpy as np

from ..core.io import MESH_FIELDS
from ..core.schema import EITCase
from ..operators.fem import disk_mesh
from ..operators.forward import ForwardModel


def disk_case(*, seed=7, electrodes=12, inverse_rings=3, forward_rings=7):
    if forward_rings <= inverse_rings:
        raise ValueError("forward mesh must be finer than reconstruction mesh")
    coarse = disk_mesh(electrodes=electrodes, rings=inverse_rings)
    fine = disk_mesh(electrodes=electrodes, rings=forward_rings)
    identity = np.eye(electrodes)
    currents = 1e-3 * (identity - np.roll(identity, 1, axis=0))
    measurement = (currents / 1e-3).T
    mask = np.abs(measurement) @ np.abs(currents) == 0
    thickness, background, contact = 0.1, 0.02, 2e-5
    rng = np.random.default_rng(seed)
    centers = np.array([[0.035, 0.039], [-0.048, -0.021]])
    centers += rng.uniform(-0.009, 0.009, centers.shape)

    def conductivity(nodes):
        low = np.linalg.norm(nodes - centers[0], axis=1) < 0.041
        high = np.linalg.norm((nodes - centers[1]) / [0.030, 0.042], axis=1) < 1
        return background * (1 - 0.46 * low + 0.36 * high)

    forward = ForwardModel(fine, currents, measurement, thickness, "cem", contact)
    reference, _, _ = forward.solve(np.full(len(fine.nodes), background))
    observed, _, _ = forward.solve(conductivity(fine.nodes))
    delta_rms = np.linalg.norm((observed - reference)[mask]) / np.sqrt(mask.sum())
    observed += 0.002 * delta_rms * rng.standard_normal(observed.shape)
    return EITCase(
        coarse,
        {
            **{name: getattr(coarse, name) for name in MESH_FIELDS},
            "currents_A": currents,
            "measurement_matrix": measurement,
            "measurement_mask": mask,
            "voltages_V": observed,
            "reference_voltages_V": reference,
            "thickness_m": thickness,
            "contact_impedance_ohm_m2": contact,
            "background_conductivity_S_m": background,
            "conductivity_truth_S_m": conductivity(coarse.nodes),
            "data_kind": "synthetic",
            "case_id": f"independent_disk_{seed}_{electrodes}_{inverse_rings}_{forward_rings}",
        },
    )
