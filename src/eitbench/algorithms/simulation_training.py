"""Protocol-specific FEM training pairs generated without target measurements."""

import numpy as np
from scipy.linalg import solve

from .classical import finish_estimate


def training_pairs(inverse, *, greit=False):
    p = inverse.parameters
    rng = np.random.default_rng(p.seed)
    mesh = inverse.forward.mesh
    nodes = mesh.nodes
    diameter = float(np.linalg.norm(np.ptp(nodes, axis=0)))
    interior = np.setdiff1d(np.arange(len(nodes)), mesh.boundary_edges.ravel())
    centers = nodes[interior] if interior.size else nodes[mesh.triangles].mean(axis=1)
    voltages, goals = [], []
    for sample in range(p.training_samples):
        inverse.ledger.check()
        contrast = np.zeros(len(nodes))
        desired = np.zeros(len(nodes))
        count = 1 if greit else 1 + sample % 2
        for _ in range(count):
            center = centers[rng.integers(len(centers))]
            radius = diameter * rng.uniform(0.045, 0.070 if greit else 0.14)
            amplitude = rng.choice([-1, 1]) * rng.uniform(0.2, 0.7)
            distance = np.linalg.norm(nodes - center, axis=1)
            contrast += amplitude * (distance <= radius)
            if greit:
                desired += amplitude * (distance <= diameter * p.target_radius_fraction)
        relative = np.clip(1 + contrast, p.lower, p.upper)
        prediction, _, _ = inverse.forward.solve(relative * inverse.background)
        delta = (prediction - inverse.baseline)[inverse.mask] / inverse.scale
        rms = np.linalg.norm(delta) / np.sqrt(len(delta))
        delta += p.relative_noise * rms * rng.standard_normal(len(delta))
        voltages.append(delta)
        goals.append(desired if greit else relative - 1)
    inverse.metadata.update(
        training_source="synthetic FEM only",
        training_samples=p.training_samples,
        seed=p.seed,
    )
    return np.array(voltages), np.array(goals)


def greit(inverse):
    """Fit a GREIT-style nodal linear matrix to specified circular target responses."""
    x, desired = training_pairs(inverse, greit=True)
    inverse.ledger.check()
    # The dual system is equivalent to R = Y X^T (X X^T + lambda I)^-1
    # with samples stored as rows here and white observation noise.
    gram = x @ x.T
    ridge = inverse.parameters.alpha * max(float(gram.diagonal().mean()), 1e-15)
    gram.flat[:: len(gram) + 1] += ridge
    coefficients = solve(gram, x @ inverse.initial.residual, assume_a="pos")
    return finish_estimate(inverse, coefficients @ desired, "greit_matrix_complete")
