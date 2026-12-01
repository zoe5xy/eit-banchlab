# EIT Benchlab

[English](README.md) | [简体中文](README.zh-CN.md)

A standalone CPU benchmark for two-dimensional electrical impedance tomography (EIT), with water-tank measurements, a synthetic forward example, and reproducible conductivity reconstruction.

The library provides **twelve CPU reconstruction methods** on the same P1 finite-element and voltage-data interfaces.

| Family | Registered methods |
| --- | --- |
| Linear estimates | `backprojection`, `tsvd`, `tikhonov`, `greit` |
| Nonlinear model-based | `lbfgsb_tv`, `gauss_newton`, `landweber` |
| Direct nonlinear | `dbar` |
| Learning-based | `mlp_direct`, `mlp_postprocess`, `neural_prior`, `deep_dbar` |

The two supervised MLPs generate their training pairs from the calibrated FEM model and acquisition protocol. The neural prior fits a coordinate network to a single case using the nonlinear forward model and discrete adjoint. Deep D-bar trains a compact residual U-Net on CPU with PyTorch and uses it to refine a D-bar reconstruction. [Implementation and review cross-reference](docs/RECONSTRUCTION_METHODS.md)

| Setting | Choices | Meaning |
| --- | --- | --- |
| Boundary model, `parameters.variant` | `cem`, `continuum` | Complete electrode model or prescribed boundary flux with electrode-region average observations |
| Inversion mode, `parameters.mode` | `difference`, `absolute` | Nonlinear difference-data or absolute-data objective |

The named presets for the new methods use CEM and difference data. The four original `lbfgsb_tv` presets cover both boundary models and data modes, with `alpha=0.0003` in the two absolute presets. The continuum approximation prescribes electrode-region flux and averages potential over each electrode region. [Algorithm presets](configs/algorithms)

The review catalog covers classical regularization, shape reconstruction, population-based search, sparse Bayesian learning, and neural reconstruction. It lists the original sections, input requirements, and how each family fits the benchmark. [Reconstruction methods from the review (Chinese)](docs/RECONSTRUCTION_METHODS.md)

## Experimental data

The package includes ten fixed phantom cases and one shared homogeneous reference from the **2D electrical impedance tomography dataset**, version 1.0.0, Hauptmann et al. (2017), [DOI: 10.5281/zenodo.1203914](https://doi.org/10.5281/zenodo.1203914). The data and photographs are distributed under CC BY 4.0. The ten cases form this benchmark's fixed subset, not an official train/test split.

Each case has 609 mesh nodes, 1056 triangles, 16 electrodes, 79 current patterns, and 16 voltage channels. Its mask retains 966 values, including reciprocal redundancy. Coordinates and thickness use **m**, conductivity **S/m**, current **A**, voltage **V**, and physical contact impedance **Ω·m²**. Voltages are signed arrays of shape `[channel, current pattern]`; conductivity is represented at mesh nodes.

The original `CurrentPattern` values are multiplied by `10^-3`, preserving the stored `sqrt(2)` amplitude; `MeasPattern` is transposed and `Uel` is retained as signed volts. The report states a 2 mA amplitude whereas the MAT files store `sqrt(2)`; an RMS interpretation is inferred, so absolute conductivity depends on this current-scale convention. The benchmark calibrates its background from the homogeneous reference and supports interpreting changes relative to it.

Photographs are for visual comparison and are not quantitative conductivity truth. The benchmark reports voltage residuals and conductivity ranges, without PSNR/SSIM against photographs. See [data format](docs/DATA_FORMAT.md), [data manifest](data/manifest.json), and [third-party notices](THIRD_PARTY_NOTICES.md).

| Experiment | Data | Reproduction preset |
| --- | --- | --- |
| Single reconstruction and preview | [KIT4 phantom 1_1](data/example.npz) | [CEM difference](configs/algorithms/lbfgsb_tv_cem.yaml) |
| Fixed ten-case benchmark | [Ten tank cases](data/manifest.json) | [KIT4 benchmark manifest](configs/benchmarks/kit4.yaml) |

## Synthetic forward simulation

The forward example uses the selected case's mesh, electrode placement, and measurement protocol. It adds a circular low-conductivity inclusion to a homogeneous background, then computes synthetic voltages and nodal potentials. The NPZ stores the conductivity truth, voltages, potentials, and mesh. Run it from the repository root after installation. [Installation](#command-line) · [Forward example source](examples/forward_demo.py)

```bash
python examples/forward_demo.py --case data/example.npz --model cem --out artifacts/forward.npz
```

This command writes a forward snapshot. An inversion via `eit run --case` requires a case with reference measurements and the full acquisition metadata. [Case format](docs/DATA_FORMAT.md)

## Code and reproduction

### Command line

Use a Python environment compatible with [pyproject.toml](pyproject.toml). Run these commands from the repository root.

```bash
python -m pip install -e '.[dev,viz]'

eit list
eit describe lbfgsb_tv
eit inspect --case data/example.npz

eit run lbfgsb_tv \
  --case data/example.npz \
  --config configs/algorithms/lbfgsb_tv_cem.yaml \
  --out artifacts/phantom-1-1-cem --preview
```

The bundled `data/example.npz` is byte-identical to `data/phantom_1_1.npz`. It is a real water-tank measurement, and the example runs offline after Python dependencies have been installed. Always select a new or empty output directory.

The `--preview` flag writes a PNG and also works with suites and benchmarks.

Run a classical and a supervised method on the same input with their respective presets.

```bash
eit run tikhonov --case data/example.npz --config configs/algorithms/tikhonov.yaml --out artifacts/kit4-tikhonov --preview
eit run mlp_direct --case data/example.npz --config configs/algorithms/mlp_direct.yaml --out artifacts/kit4-mlp --preview
```

Run D-bar and Deep D-bar. The second method uses the optional `deep` dependencies.

```bash
python -m pip install -e '.[deep,viz]'
eit run dbar --case data/example.npz --config configs/algorithms/dbar.yaml --out artifacts/kit4-dbar --preview
eit run deep_dbar --case data/example.npz --config configs/algorithms/deep_dbar.yaml --out artifacts/kit4-deep-dbar --preview
```

Compare the available methods on the generated independent-mesh test case or the bundled experimental case. This produces per-method run files and a shared `comparison.json` that lists methods skipped because an optional dependency is missing.

```bash
python examples/compare_reconstructions.py --out artifacts/comparison-synthetic --preview
python examples/compare_reconstructions.py --case data/example.npz --out artifacts/comparison-kit4 --preview
```

Use the other boundary model by selecting its configuration:

```bash
eit run lbfgsb_tv \
  --case data/example.npz \
  --config configs/algorithms/lbfgsb_tv_continuum.yaml \
  --out artifacts/example-continuum
```

Run the ten fixed experimental cases as a suite:

```bash
eit suite \
  --cases data/phantom_*.npz \
  --config configs/algorithms/lbfgsb_tv_cem.yaml \
  --out artifacts/ten-cem
```

The shell expands the wildcard in this command. A suite runs cases sequentially with a separate calibration and budget for each case. It saves each case in a numbered subdirectory and writes `summary.json`.

In PowerShell or another shell that needs explicit file arguments, use the fixed benchmark manifest. Its case and configuration paths resolve relative to the manifest.

```bash
eit bench --suite configs/benchmarks/kit4.yaml --out artifacts/kit4
```

### Python interface

```python
from eitbench import describe, list_algorithms, load_case, run

print(list_algorithms())
print(describe("lbfgsb_tv"))
case = load_case("data/example.npz")
result = run(
    "lbfgsb_tv",
    case=case,
    config="configs/algorithms/lbfgsb_tv_cem.yaml",
    out="artifacts/python-example",
)
print(result.status, result.stopping_reason)
conductivity = result.conductivity_S_m  # [N], S/m; None if no iterate was produced
```

To use absolute inversion, select `configs/algorithms/lbfgsb_tv_cem_absolute.yaml` or `lbfgsb_tv_continuum_absolute.yaml`. Its data normalization differs from difference inversion, so its TV coefficient should be selected separately; `alpha: 0.0003` is the original material's demonstration setting, not a generally optimal value. Both modes use the supplied reference measurement to calibrate the background first.

### Source layout and verification

```text
configs/algorithms/   CEM and continuum presets
configs/benchmarks/   fixed experimental benchmark manifest
src/eitbench/
  core/              case schema, I/O, configuration, registry, and budgets
  operators/         P1 FEM, boundary models, and discrete adjoints
  models/            conductivity mapping and small neural-network primitives
  solvers/           bounded optimizer and TV utilities
  algorithms/        calibration, classical methods, and learned reconstruction
  benchmark/         single runs, suites, and artifacts
  evaluation/        voltage-domain metrics and optional conductivity-truth metrics
data/                offline cases, source MAT files, photos, and manifest
docs/                equations, data contract, provenance, and validation
tests/               physical, derivative, interface, and independence checks
```

The forward example is `python examples/forward_demo.py`. The original inverse example is `python examples/eit_demo.py`. [Multi-method comparison](examples/compare_reconstructions.py)

```bash
python -m pytest -q
python scripts/verify_sources.py
```

See [algorithm equations](docs/ALGORITHM.md), [provenance](docs/PROVENANCE.md), and [validation record](docs/VALIDATION.md) for scope and evidence. The material's reported historical metrics are not new validation results for this package.

## Sample results and run records

The validation record compares reconstructions on a synthetic disk and KIT4 phantom 1_1, with conductivity error reported for the synthetic case. [Ten-method comparison](docs/VALIDATION.md#ten-method-comparison) · [D-bar and Deep D-bar results](docs/VALIDATION.md#d-bar-comparison)

The single-case command above produced this KIT4 phantom 1_1 image with the CEM difference preset. After reference calibration, the target inversion took 363 iterations and stopped at `objective_tolerance`. The relative difference-voltage residual across retained channels was **2.56%**. The color scale is relative to the background, with blue marking lower conductivity. [Phantom photograph](data/photos/fantom_1_1.jpg)

<img src="docs/results/kit4-phantom-1-1-cem.png" alt="KIT4 phantom 1_1 difference reconstruction showing a low-conductivity region at the top" width="300">

Run the smoke benchmark to check local setup and artifact generation using three target iterations on the same case.

```bash
eit bench --suite configs/benchmarks/smoke.yaml --out artifacts/smoke --preview
```


An ordinary run saves:

| Artifact | Contents |
| --- | --- |
| `result.h5` | Mesh-node conductivity, potentials, predicted/background/observed/reference voltages, mesh, measurement mask, display image, and domain mask |
| `run.json` | Resolved configuration, calibration and optimizer status, objective history, work counts, versions, input/code hashes, and stop reason |
| `metrics.json` | Difference/absolute voltage errors, voltage RMSE, conductivity range, and optimizer success |
| `index.json` | Links to the run's saved artifacts |
| `preview.png` | Optional conductivity preview, enabled by `--preview` |

The input record hashes the actual admitted arrays (values, dtype, and shape), including cases created or edited in Python; the source-file hash is recorded separately at artifact-save time. The primary result is positive node conductivity in S/m. The interpolated 128 × 128 image is for display; its first row is at the top and values outside the mesh are zero. Use `domain_mask` for image analysis.

`run_controls` supports target iteration, elapsed-time, forward-call, and adjoint-call limits. Forward/adjoint counts and elapsed time cover calibration, baseline prediction, and target reconstruction together; one call solves all current-pattern right-hand sides. `calibration_max_iterations` controls the separate reference-calibration iteration limit. Time limits are checked between work units. An interrupted run retains only a completely evaluated optimizer-accepted iterate. If calibration stops before a reconstruction is available, the run records its status without `result.h5`.

For unchanged or tiny difference data, objective normalization falls back to the reference-voltage norm on the retained channels; the run records which normalization it used.

`max_iterations` and `resource_exhausted` are stop states, not claims of convergence. A small voltage residual alone does not establish an accurate conductivity image. The model is limited to known 2D geometry and positive, real, scalar, isotropic conductivity; it does not recover 3D structure, complex admittivity, or unknown boundary shape.

The CLI exits with 1 for input/configuration admission failures, 2 for recorded numerical errors, and 0 for completed execution including iteration/budget stops. Inspect `status` and `stopping_reason` in `run.json`; exit code 0 alone does not mean convergence. Admission failures are rejected before creating an output directory.

## Citation and provenance

The method catalog follows Christos Dimas, Vassilis Alimisis, Nikolaos Uzunoglu, and Paul P. Sotiriadis, *Advances in Electrical Impedance Tomography Inverse Problem Solution Methods: From Traditional Regularization to Deep Learning*, IEEE Access 12, 47797–47829, 2024. [Review DOI](https://doi.org/10.1109/ACCESS.2024.3382939)

[LICENSE](LICENSE) retains the MIT copyright and permission notice accompanying the reused benchmark framework code. The supplied EIT submission contained no separate software license file; this library records that fact without attributing a new license declaration to the submission. Dataset authorization is separate, as described in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). [SOURCE.json](SOURCE.json) records source identities and adaptations; [CITATION.cff](CITATION.cff) provides the experimental dataset citation.

To share the project, send this whole folder or publish it as its own repository. Install its Python dependencies on the receiving computer; sibling USCT, FTTT, and framework repositories are not needed.
