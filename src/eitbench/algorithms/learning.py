"""Supervised voltage/image baselines and a per-case nonlinear neural prior."""

import numpy as np
from scipy.linalg import cho_solve
from scipy.special import expit, logit

from ..models import mlp
from ..solvers.lbfgsb import optimize
from .classical import finish_estimate, tikhonov_factor
from .simulation_training import training_pairs


def supervised(inverse, *, postprocess):
    p = inverse.parameters
    x, desired = training_pairs(inverse)
    query = inverse.initial.residual
    initial = np.zeros_like(inverse.initial.relative)
    if postprocess:
        jacobian = inverse.jacobian(inverse.initial)
        factor = tikhonov_factor(
            inverse.forward.mesh, jacobian, p.tikhonov_alpha, "noser"
        )
        x = cho_solve(factor, jacobian.T @ x.T, check_finite=False).T
        query = cho_solve(factor, jacobian.T @ query, check_finite=False)
        x = np.clip(x, p.lower - 1, p.upper - 1)
        query = np.clip(query, p.lower - 1, p.upper - 1)
        desired = desired - x
        initial = query
    scale = max(float(np.sqrt(np.mean(x**2))), 1e-12)
    x = x / scale
    rng = np.random.default_rng(p.seed)
    weights = mlp.weights(rng, x.shape[1], p.hidden_units, desired.shape[1])
    moments = [np.zeros_like(w) for w in weights]
    variances = [np.zeros_like(w) for w in weights]
    initial_loss = None
    for epoch in range(1, inverse.controls.max_iterations + 1):
        inverse.ledger.check()
        predicted, hidden = mlp.predict(x, weights)
        error = predicted - desired
        if initial_loss is None:
            initial_loss = float(np.mean(error**2))
        derivatives = mlp.gradients(x, weights, hidden, 2 * error / error.size)
        for weight, grad, moment, variance in zip(
            weights, derivatives, moments, variances
        ):
            grad = grad + p.weight_decay * weight
            moment *= 0.9
            moment += 0.1 * grad
            variance *= 0.999
            variance += 0.001 * grad**2
            m_hat = moment / (1 - 0.9**epoch)
            v_hat = variance / (1 - 0.999**epoch)
            weight -= p.learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
    inverse.ledger.check()
    fitted, _ = mlp.predict(x, weights)
    final_loss = float(np.mean((fitted - desired) ** 2))
    if not np.isfinite(final_loss):
        raise FloatingPointError("nonfinite supervised training loss")
    inverse.report.update(
        training_epochs=epoch,
        training_initial_mse=initial_loss,
        training_final_mse=final_loss,
    )
    correction, _ = mlp.predict(query / scale, weights)
    if postprocess:
        if p.check_data_consistency:
            return accept_correction(inverse, initial, correction)
        inverse.report["correction_weight"] = 1.0
    return finish_estimate(
        inverse, initial + correction, "supervised_reconstruction_complete"
    )


def accept_correction(inverse, initial, correction):
    baseline = inverse.trial(1 + initial)
    inverse.accept(inverse.initial)
    inverse.accept(baseline)
    inverse.report["correction_weight"] = 0.0
    # Limit synthetic-to-measured domain shift with the actual nonlinear residual.
    for weight in (1.0, 0.5, 0.25, 0.125, 0.0625):
        trial = inverse.trial(1 + initial + weight * correction)
        if trial.loss + 1e-14 * max(1.0, baseline.loss) < baseline.loss:
            inverse.accept(trial)
            inverse.report["correction_weight"] = weight
            return "completed", "supervised_correction_accepted"
    return "completed", "retained_tikhonov_estimate"


def direct(inverse):
    return supervised(inverse, postprocess=False)


def postprocess(inverse):
    return supervised(inverse, postprocess=True)


def neural_prior(inverse):
    p = inverse.parameters
    nodes = inverse.forward.mesh.nodes
    coordinates = (nodes - nodes.mean(axis=0)) / np.ptp(nodes, axis=0).max()
    rng = np.random.default_rng(p.seed)
    phase = (2 * np.pi) * coordinates @ rng.normal(size=(2, p.fourier_features))
    features = np.column_stack((coordinates, np.cos(phase), np.sin(phase)))
    first, second = mlp.weights(
        rng, features.shape[1], p.hidden_units, 1, zero_output=True
    )
    initial = np.concatenate((first.ravel(), second.ravel()))
    width = p.upper - p.lower
    bias = logit(np.clip((1 - p.lower) / width, 1e-8, 1 - 1e-8))

    def objective(vector):
        weights = (
            vector[: first.size].reshape(first.shape),
            vector[first.size :].reshape(second.shape),
        )
        field, hidden = mlp.predict(features, weights)
        logistic = expit(field[:, 0] + bias)
        point = inverse.trial(p.lower + width * logistic)
        voltage_gradient = np.zeros_like(point.prediction)
        voltage_gradient[inverse.mask] = -point.residual / inverse.scale
        gradient, _ = inverse.forward.adjoint_gradient(
            point.state, point.factorization, voltage_gradient
        )
        tv, tv_gradient = inverse.forward.mesh.tv(point.relative, p.tv_epsilon)
        nodal = (
            (inverse.background * gradient + p.alpha * tv_gradient)
            * width
            * logistic
            * (1 - logistic)
        )
        derivatives = mlp.gradients(features, weights, hidden, nodal[:, None])
        return (
            point.loss + p.alpha * tv,
            np.concatenate([g.ravel() for g in derivatives]),
            {"point": point},
        )

    record, info = optimize(
        objective,
        initial,
        [(-8, 8)] * len(initial),
        inverse.ledger,
        maxiter=inverse.controls.max_iterations,
        ftol=p.ftol,
        gtol=p.gtol,
    )
    if record is not None:
        inverse.accepted = record.payload["point"]
    inverse.report.update(info)
    inverse.metadata.update(
        training_source="single-case nonlinear voltage loss", seed=p.seed
    )
    return info["status"], info["stopping_reason"]
