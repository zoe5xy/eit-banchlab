from pathlib import Path
import h5py
import numpy as np


def measurement_metrics(
    conductivity, predicted, baseline, observed, reference, mask, *, truth=None
):
    difference = observed - reference
    residual = (predicted - baseline - difference)[mask]
    dn, an = np.linalg.norm(difference[mask]), np.linalg.norm(observed[mask])
    metrics = dict(
        conductivity_ground_truth_available=False,
        image_metrics_reason="Experimental photos are not quantitative conductivity truth.",
        n_measurements=int(mask.sum()),
        difference_voltage_relative_error=(
            float(np.linalg.norm(residual) / dn) if dn > 0 else None
        ),
        absolute_voltage_relative_error=(
            float(np.linalg.norm((predicted - observed)[mask]) / an) if an > 0 else None
        ),
        difference_voltage_rmse_V=float(np.sqrt(np.mean(residual**2))),
        conductivity_min_S_m=float(conductivity.min()),
        conductivity_max_S_m=float(conductivity.max()),
    )
    if truth is not None:
        error = conductivity - truth
        metrics.update(
            conductivity_ground_truth_available=True,
            image_metrics_reason="Compared with supplied quantitative nodal conductivity.",
            conductivity_rmse_S_m=float(np.sqrt(np.mean(error**2))),
            conductivity_relative_l2_error=float(
                np.linalg.norm(error) / np.linalg.norm(truth)
            ),
        )
    return metrics


def evaluate(run_dir):
    path = Path(run_dir)
    with h5py.File(path / "result.h5", "r") as h:
        return measurement_metrics(
            *(
                h[key][()]
                for key in (
                    "conductivity_S_m",
                    "predicted_voltages_V",
                    "baseline_voltages_V",
                    "observed_voltages_V",
                    "reference_voltages_V",
                    "measurement_mask",
                )
            ),
            truth=h["conductivity_truth_S_m"][()]
            if "conductivity_truth_S_m" in h
            else None,
        )
