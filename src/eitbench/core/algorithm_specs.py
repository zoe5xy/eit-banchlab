from .config import CONFIG_MODELS


_METHODS = {
    "dbar": (
        "direct_nonlinear",
        "Truncated t-exp D-bar reconstruction",
        "spectral cutoff",
    ),
    "deep_dbar": (
        "supervised_postprocessing",
        "D-bar followed by a synthetic-trained residual U-Net",
        "spectral cutoff and synthetic training",
    ),
    "backprojection": ("linearized", "Normalized sensitivity backprojection", "none"),
    "tsvd": ("linearized", "Truncated singular-value decomposition", "spectral cutoff"),
    "tikhonov": ("linearized", "Single-step Tikhonov", "quadratic prior"),
    "gauss_newton": (
        "nonlinear_variational",
        "Projected damped Gauss-Newton",
        "quadratic prior",
    ),
    "landweber": (
        "nonlinear_variational",
        "Projected nonlinear Landweber",
        "early stopping",
    ),
    "greit": (
        "linearized",
        "GREIT-style simulation-trained nodal reconstruction matrix",
        "noise ridge",
    ),
    "mlp_direct": (
        "supervised_direct",
        "Voltage-to-nodal-conductivity MLP",
        "synthetic training and weight decay",
    ),
    "mlp_postprocess": (
        "supervised_postprocessing",
        "NOSER-Tikhonov plus residual MLP",
        "synthetic training and weight decay",
    ),
    "neural_prior": (
        "physics_constrained_learning",
        "Shallow coordinate-network prior optimized with a FEM adjoint",
        "network parameterization and smoothed TV",
    ),
}


def describe(variant=None, *, algorithm="lbfgsb_tv"):
    if variant not in (None, "cem", "continuum"):
        raise ValueError("variant must be cem or continuum")
    model = CONFIG_MODELS[algorithm]
    defaults = model().model_dump()
    if variant:
        defaults["parameters"]["variant"] = variant
    spec = dict(
        algorithm_id=algorithm,
        description="EIT P1 FEM / discrete adjoint / L-BFGS-B + smoothed TV",
        modality="eit",
        family="nonlinear_variational",
        solver="L-BFGS-B",
        regularizer="smoothed_isotropic_fem_tv",
        mathematical_model="div(sigma grad u)=0; positive isotropic real conductivity; 2D P1 FEM",
        variants=["cem", "continuum"],
        modes=["difference", "absolute"],
        variant_models={
            "cem": "complete electrode model with physical contact impedance (ohm m^2)",
            "continuum": "insulated gaps, electrode piecewise sheet flux and average observation; boundary mean gauge",
        },
        unknown={"quantity": "conductivity", "units": "S/m", "domain": "mesh_nodes"},
        required_observation_domains=["boundary_voltage"],
        supported_geometries=["triangular_mesh_2d"],
        required_observations=[
            "currents_A",
            "measurement_matrix",
            "voltages_V",
            "reference_voltages_V",
            "measurement_mask",
        ],
        allowed_parameters=list(defaults["parameters"]),
        default_parameters=defaults["parameters"],
        default_run_controls=defaults["run_controls"],
        config_schema=model.model_json_schema(),
        budget_capabilities=[
            "max_iterations",
            "max_elapsed_s",
            "max_forward_calls",
            "max_adjoint_calls",
        ],
        stopping_conditions=[
            "projected_gradient_tolerance",
            "objective_tolerance",
            "max_iterations",
            "resource_exhausted",
            "numerical_error",
        ],
        budget_scope="calibration + baseline + reconstruction; one batched-RHS solve per forward/adjoint call; caches uncharged",
        parameter_source="supplied EIT submission defaults; no per-target tuning",
        runtime_requirements=["numpy", "scipy", "h5py", "pydantic", "PyYAML"],
        deterministic_status=True,
        limitations=[
            "CPU only",
            "nonconvex objective; local optimizer convergence is not reconstruction accuracy",
            "reference measurement required in both modes for calibration",
            "real photos are not quantitative conductivity truth",
            "time caps are cooperative between work units",
        ],
    )
    if algorithm != "lbfgsb_tv":
        family, solver, prior = _METHODS[algorithm]
        spec.update(
            description=solver,
            family=family,
            solver=solver,
            regularizer=prior,
            parameter_source="review-derived baseline defaults; no per-target ground truth used",
            budget_scope="calibration, baseline, any synthetic training, and target reconstruction; batched FEM solves",
            stopping_conditions=[
                "completed",
                "converged",
                "stalled",
                "max_iterations",
                "resource_exhausted",
                "numerical_error",
            ],
        )
        spec["limitations"][1] = (
            "linearized and learned estimates require validation at the target contrast and measurement protocol"
        )
    if algorithm in {"dbar", "deep_dbar"}:
        spec["limitations"].append(
            "Uses an electrode approximation to the continuum DN map and assumes near-boundary homogeneity"
        )
    if algorithm == "deep_dbar":
        spec["runtime_requirements"].append("torch (install the deep extra)")
        spec["limitations"].append(
            "Protocol-specific synthetic training with a compact local U-Net"
        )
    return spec
