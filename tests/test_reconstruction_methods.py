import json

import numpy as np
import pytest

import eitbench as eit
from eitbench.core.run_controls import BudgetExhausted, RunControls, WorkLedger
from eitbench.data.synthetic import disk_case
from eitbench.operators.forward import ForwardModel


METHODS = {
    "backprojection",
    "tsvd",
    "tikhonov",
    "gauss_newton",
    "landweber",
    "greit",
    "mlp_direct",
    "mlp_postprocess",
    "neural_prior",
}


@pytest.fixture(scope="module")
def synthetic():
    return disk_case(seed=8, electrodes=8, inverse_rings=2, forward_rings=5)


@pytest.mark.parametrize("model", ["cem", "continuum"])
def test_masked_jacobian_matches_forward_and_adjoint(synthetic, model):
    data = synthetic.data
    rng = np.random.default_rng(19)
    ledger = WorkLedger(RunControls(max_adjoint_calls=2))
    forward = ForwardModel(
        synthetic.mesh,
        data["currents_A"],
        data["measurement_matrix"],
        float(data["thickness_m"]),
        model,
        data["contact_impedance_ohm_m2"],
        ledger,
    )
    sigma, mask = data["conductivity_truth_S_m"], data["measurement_mask"]
    direction = rng.standard_normal(sigma.shape)
    _, state, lu = forward.solve(sigma)
    jac = forward.conductivity_jacobian(state, lu, mask)
    h = 2e-6
    finite = (
        forward.solve(sigma + h * direction)[0]
        - forward.solve(sigma - h * direction)[0]
    ) / (2 * h)
    np.testing.assert_allclose(jac @ direction, finite[mask], rtol=2e-6, atol=2e-8)
    voltage_gradient = np.zeros(mask.shape)
    voltage_gradient[mask] = rng.standard_normal(mask.sum())
    adjoint, _ = forward.adjoint_gradient(state, lu, voltage_gradient)
    np.testing.assert_allclose(
        jac.T @ voltage_gradient[mask], adjoint, rtol=1e-10, atol=1e-11
    )
    with pytest.raises(BudgetExhausted, match="adjoint_calls_budget"):
        forward.conductivity_jacobian(state, lu, mask)


@pytest.mark.parametrize("method", sorted(METHODS))
def test_registered_methods_save_matching_results(synthetic, tmp_path, method):
    assert set(eit.list_algorithms()) == {"lbfgsb_tv", "dbar", "deep_dbar", *METHODS}
    parameters = {"calibration_max_iterations": 15}
    if method in {"greit", "mlp_direct", "mlp_postprocess"}:
        parameters["training_samples"] = 24
    out = tmp_path / method
    result = eit.run(
        method,
        case=synthetic,
        out=out,
        config={
            "parameters": parameters,
            "run_controls": {"max_iterations": 12},
        },
    )
    assert result.status in {"completed", "converged", "max_iterations"}
    assert result.conductivity_S_m.shape == (len(synthetic.mesh.nodes),)
    assert np.all(np.isfinite(result.conductivity_S_m) & (result.conductivity_S_m > 0))
    record = json.loads((out / "run.json").read_bytes())
    assert record["algorithm"] == record["configuration"]["name"] == method
    assert eit.describe(method)["algorithm_id"] == method
    metrics = eit.evaluate(out)
    assert metrics["conductivity_ground_truth_available"]
    np.testing.assert_allclose(
        metrics["conductivity_rmse_S_m"],
        np.sqrt(
            np.mean(
                (result.conductivity_S_m - synthetic.data["conductivity_truth_S_m"])
                ** 2
            )
        ),
    )
    if method in {"gauss_newton", "landweber", "neural_prior"}:
        assert (
            result.optimization["final_objective"]
            < result.optimization["initial_objective"]
        )
    if method.startswith("mlp_"):
        assert (
            result.optimization["training_final_mse"]
            < result.optimization["training_initial_mse"]
        )
        assert result.optimization["training_epochs"] == 12
    if method == "mlp_postprocess":
        assert 0 <= result.optimization["correction_weight"] <= 1
        assert (
            result.optimization["history"][-1]["data_loss"]
            <= result.optimization["history"][1]["data_loss"]
        )


def test_supervised_fit_is_deterministic_and_ignores_case_truth(synthetic):
    settings = {
        "parameters": {"training_samples": 8, "calibration_max_iterations": 5},
        "run_controls": {"max_iterations": 5},
    }
    initial = eit.run("mlp_direct", case=synthetic, config=settings)
    changed = synthetic.validated_copy()
    changed.data["conductivity_truth_S_m"] *= 5
    retrained = eit.run("mlp_direct", case=changed, config=settings)
    np.testing.assert_array_equal(retrained.conductivity_S_m, initial.conductivity_S_m)
    assert (
        retrained.optimization["training_final_mse"]
        == initial.optimization["training_final_mse"]
    )


def test_training_is_charged_and_no_partial_prediction_is_saved(synthetic):
    parameters = {"training_samples": 10, "calibration_max_iterations": 1}
    complete = eit.run(
        "mlp_direct",
        case=synthetic,
        config={"parameters": parameters, "run_controls": {"max_iterations": 2}},
    )
    limit = complete.work["forward_calls"] - 5
    stopped = eit.run(
        "mlp_direct",
        case=synthetic,
        config={
            "parameters": parameters,
            "run_controls": {"max_forward_calls": limit},
        },
    )
    assert stopped.status == "resource_exhausted"
    assert stopped.stopping_reason == "forward_calls_budget"
    assert stopped.work["forward_calls"] == limit
    assert stopped.conductivity_S_m is None


def test_config_mismatch_is_rejected_before_output(synthetic, tmp_path):
    out = tmp_path / "should-not-exist"
    with pytest.raises(ValueError):
        eit.run("tikhonov", case=synthetic, out=out, config={"name": "tsvd"})
    assert not out.exists()


@pytest.mark.parametrize("prior", ["identity", "laplace"])
def test_named_suite_config_supports_absolute_continuum(synthetic, tmp_path, prior):
    result = eit.suite(
        [synthetic],
        out=tmp_path / prior,
        config={
            "name": "tikhonov",
            "parameters": {"prior": prior, "variant": "continuum", "mode": "absolute"},
        },
    )
    assert result[0]["status"] == "completed"
    record = json.loads((tmp_path / prior / "000" / "run.json").read_bytes())
    assert record["algorithm"] == "tikhonov"
    assert record["configuration"]["parameters"]["prior"] == prior


def test_full_learned_correction_changes_the_initial_estimate(synthetic):
    initial = eit.run("tikhonov", case=synthetic)
    result = eit.run(
        "mlp_postprocess",
        case=synthetic,
        config={
            "parameters": {"check_data_consistency": False, "training_samples": 24},
            "run_controls": {"max_iterations": 12},
        },
    )
    assert result.status == "completed"
    assert result.optimization["correction_weight"] == 1
    assert not np.allclose(result.conductivity_S_m, initial.conductivity_S_m)


@pytest.mark.parametrize("suffix", [".npz", ".h5"])
def test_independent_disk_truth_round_trips(synthetic, tmp_path, suffix):
    path = eit.save_case(synthetic, tmp_path / ("test" + suffix))
    actual = eit.load_case(path)
    np.testing.assert_array_equal(
        actual.data["conductivity_truth_S_m"], synthetic.data["conductivity_truth_S_m"]
    )
