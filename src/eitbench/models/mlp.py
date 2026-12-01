"""Small tanh network with analytic derivatives and zero output at zero input."""

import numpy as np


def weights(rng, n_inputs, n_hidden, n_outputs, *, zero_output=False):
    first = rng.standard_normal((n_inputs, n_hidden)) / np.sqrt(n_inputs)
    second = (
        np.zeros((n_hidden, n_outputs))
        if zero_output
        else rng.standard_normal((n_hidden, n_outputs)) * (0.1 / np.sqrt(n_hidden))
    )
    return first, second


def predict(x, parameters):
    hidden = np.tanh(x @ parameters[0])
    return hidden @ parameters[1], hidden


def gradients(x, parameters, hidden, output_gradient):
    return (
        x.T @ ((output_gradient @ parameters[1].T) * (1 - hidden**2)),
        hidden.T @ output_gradient,
    )
