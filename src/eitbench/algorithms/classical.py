"""Linearized and iterative model-based EIT reconstruction methods."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, svd


def finish_estimate(inverse, change, reason):
    point = inverse.trial(1 + change)
    inverse.accept(inverse.initial)
    inverse.accept(point)
    return "completed", reason


def backprojection(inverse):
    jacobian = inverse.jacobian(inverse.initial)
    energy = float(np.sum(jacobian**2))
    scale = inverse.parameters.gain / energy if energy > 0 else 0.0
    change = scale * (jacobian.T @ inverse.initial.residual)
    return finish_estimate(inverse, change, "backprojection_complete")


def tsvd(inverse):
    jacobian = inverse.jacobian(inverse.initial)
    left, singular, right = svd(jacobian, full_matrices=False, check_finite=False)
    p = inverse.parameters
    rank = min(p.rank, int(np.count_nonzero(singular > p.rcond * singular[0])))
    change = right[:rank].T @ (
        (left[:, :rank].T @ inverse.initial.residual) / singular[:rank]
    )
    inverse.metadata["retained_rank"] = rank
    return finish_estimate(inverse, change, "truncated_svd_complete")


def quadratic_penalty(mesh, gram, alpha, prior):
    diagonal = gram.diagonal()
    scale = max(float(diagonal.max()), np.finfo(float).tiny)
    floor = scale * 1e-6
    if prior == "noser":
        return np.diag(alpha * np.maximum(diagonal, floor))
    if prior == "identity":
        return (alpha * scale) * np.eye(len(diagonal))
    stiffness = mesh.stiffness(np.ones(len(diagonal)), 1.0)
    laplace = (stiffness.T @ stiffness).toarray()
    laplace *= scale / laplace.diagonal().max()
    laplace.flat[:: len(diagonal) + 1] += floor
    return alpha * laplace


def tikhonov_factor(mesh, jacobian, alpha, prior):
    gram = jacobian.T @ jacobian
    return cho_factor(
        gram + quadratic_penalty(mesh, gram, alpha, prior), check_finite=False
    )


def tikhonov(inverse):
    jacobian = inverse.jacobian(inverse.initial)
    p = inverse.parameters
    factor = tikhonov_factor(inverse.forward.mesh, jacobian, p.alpha, p.prior)
    change = cho_solve(
        factor, jacobian.T @ inverse.initial.residual, check_finite=False
    )
    return finish_estimate(inverse, change, "tikhonov_complete")


def gauss_newton(inverse):
    p = inverse.parameters
    jacobian = inverse.jacobian(inverse.initial)
    gram = jacobian.T @ jacobian
    penalty = quadratic_penalty(inverse.forward.mesh, gram, p.alpha, p.prior)

    def objective(point):
        change = point.relative - 1
        return point.loss + 0.5 * float(change @ (penalty @ change))

    def direction(point, matrix, normal):
        gradient = matrix.T @ point.residual - penalty @ (point.relative - 1)
        hessian = normal + penalty
        active = ((point.relative <= p.lower) & (gradient < 0)) | (
            (point.relative >= p.upper) & (gradient > 0)
        )
        free = ~active
        update = np.zeros_like(gradient)
        if free.any():
            factor = cho_factor(hessian[np.ix_(free, free)], check_finite=False)
            update[free] = cho_solve(factor, gradient[free], check_finite=False)
        projected = np.where(free, gradient, 0)
        curvature = float(projected @ (hessian @ projected))
        fallback = (
            (float(projected @ projected) / curvature) * projected
            if curvature > 0
            else None
        )
        return gradient, update, fallback

    return iterate(inverse, jacobian, gram, objective, direction, p.ftol)


def landweber(inverse):
    def direction(point, matrix, _normal):
        gradient = matrix.T @ point.residual
        projected = matrix @ gradient
        curvature = float(projected @ projected)
        step = (
            inverse.parameters.relaxation * float(gradient @ gradient) / curvature
            if curvature > 0
            else 0.0
        )
        return gradient, step * gradient, None

    return iterate(
        inverse,
        inverse.jacobian(inverse.initial),
        None,
        lambda point: point.loss,
        direction,
        0.0,
    )


def iterate(inverse, matrix, normal, objective, direction, ftol):
    point = inverse.initial
    value = objective(point)
    inverse.accept(point, value)
    p = inverse.parameters
    for iteration in range(inverse.controls.max_iterations):
        if iteration:
            matrix = inverse.jacobian(point)
            if normal is not None:
                normal = matrix.T @ matrix
        gradient, update, fallback = direction(point, matrix, normal)
        projected = (
            np.clip(point.relative + gradient, p.lower, p.upper) - point.relative
        )
        if np.linalg.norm(projected, ord=np.inf) <= p.gtol:
            return "converged", "projected_gradient_tolerance"
        trial = descending_trial(inverse, point, value, objective, update)
        if trial is None and fallback is not None:
            trial = descending_trial(inverse, point, value, objective, fallback)
        if trial is None:
            return "stalled", "no_descent_step"
        point, new_value = trial
        improvement = value - new_value
        value = new_value
        inverse.accept(point, value)
        if improvement <= ftol * max(value, np.finfo(float).eps):
            return "converged", "objective_tolerance"
    return "max_iterations", "max_iterations"


def descending_trial(inverse, point, value, objective, update):
    p = inverse.parameters
    for reduction in range(12):
        relative = np.clip(point.relative + (0.5**reduction) * update, p.lower, p.upper)
        if np.array_equal(relative, point.relative):
            break
        trial = inverse.trial(relative)
        trial_value = objective(trial)
        if trial_value < value:
            return trial, trial_value
    return None
