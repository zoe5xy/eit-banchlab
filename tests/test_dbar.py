import json

import numpy as np
import pytest

import eitbench as eit
from eitbench.algorithms.dbar import DBar
from eitbench.data.synthetic import disk_case


def test_fft_cauchy_operator_matches_direct_quadrature():
    from scipy.fft import fft2

    algorithm = DBar.__new__(DBar)
    axis = 0.4 * np.arange(-2, 3)
    algorithm.k = axis[None, :] + 1j * axis[:, None]
    offsets = 0.4 * np.r_[np.arange(5), np.arange(-4, 0)]
    offsets = offsets[None, :] + 1j * offsets[:, None]
    scale = (0.4 / (2 * np.pi)) ** 2
    green = np.divide(1, offsets, out=np.zeros_like(offsets), where=offsets != 0)
    algorithm.kernel = fft2(green) * scale
    rng = np.random.default_rng(13)
    data = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    k = algorithm.k.ravel()
    difference = k[:, None] - k
    kernel = np.divide(
        1, difference, out=np.zeros_like(difference), where=difference != 0
    )
    np.testing.assert_allclose(
        algorithm.convolve(data).ravel(), scale * (kernel @ data.ravel()), atol=1e-12
    )


def test_dbar_uniform_difference_returns_calibrated_background():
    case = disk_case(electrodes=8, inverse_rings=2, forward_rings=4)
    case.data["voltages_V"] = case.data["reference_voltages_V"].copy()
    result = eit.run(
        "dbar", case=case, config={"parameters": {"calibration_max_iterations": 10}}
    )
    assert result.stopping_reason == "dbar_complete"
    np.testing.assert_allclose(
        result.conductivity_S_m, result.calibration["background_conductivity_S_m"]
    )
    assert result.metadata["boundary_map_rank"] > 0


def test_dbar_correlates_with_independent_mesh_truth():
    case = disk_case()
    result = eit.run("dbar", case=case)
    truth = case.data["conductivity_truth_S_m"]
    assert result.status == "completed"
    assert np.corrcoef(result.conductivity_S_m, truth)[0, 1] > 0.4


def test_deep_dbar_trains_on_dbar_and_changes_reconstruction(tmp_path):
    pytest.importorskip("torch")
    case = disk_case(electrodes=8, inverse_rings=2, forward_rings=4)
    common = {"calibration_max_iterations": 8, "spectral_half_grid": 3}
    classical = eit.run("dbar", case=case, config={"parameters": common})
    deep = eit.run(
        "deep_dbar",
        case=case,
        out=tmp_path / "deep",
        config={
            "parameters": {
                **common,
                "training_samples": 6,
                "image_size": 12,
                "channels": 4,
            },
            "run_controls": {"max_iterations": 4},
        },
    )
    assert deep.stopping_reason == "deep_dbar_complete"
    assert (
        deep.optimization["training_final_mse"]
        < deep.optimization["training_initial_mse"]
    )
    assert deep.work["forward_calls"] >= classical.work["forward_calls"] + 6
    assert not np.allclose(deep.conductivity_S_m, classical.conductivity_S_m)
    record = json.loads((tmp_path / "deep" / "run.json").read_bytes())
    assert record["algorithm"] == "deep_dbar"
    assert record["metadata"]["training_input"].startswith("t-exp D-bar")
