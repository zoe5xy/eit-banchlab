"""Run the registered EIT baselines on one shared measured or synthetic case."""

import argparse
from importlib.util import find_spec
import json
from pathlib import Path

from eitbench import list_algorithms, load_case, run, save_case
from eitbench.data.synthetic import disk_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", type=Path, help="default: generate an independent-mesh disk case"
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--algorithms", nargs="+", choices=list_algorithms())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    unavailable = ["deep_dbar"] if find_spec("torch") is None else []
    if args.algorithms is None:
        args.algorithms = [
            name for name in list_algorithms() if name not in unavailable
        ]
    elif any(name in unavailable for name in args.algorithms):
        parser.error("Deep D-bar needs PyTorch. Install eit-benchlab[deep].")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("output must be an empty directory")
    if len(set(args.algorithms)) != len(args.algorithms):
        parser.error("each algorithm may be selected only once")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if args.case is None:
        case_path = save_case(disk_case(seed=args.seed), args.out / "case.npz")
    else:
        case_path = args.case
    case = load_case(case_path)
    config_dir = Path(__file__).resolve().parents[1] / "configs" / "algorithms"
    rows = []
    for name in args.algorithms:
        config = config_dir / (
            "lbfgsb_tv_cem.yaml" if name == "lbfgsb_tv" else f"{name}.yaml"
        )
        directory = args.out / name
        result = run(
            name, case=case, config=config, out=directory, preview=args.preview
        )
        metrics = json.loads((directory / "metrics.json").read_bytes())
        rows.append(
            {
                "algorithm": name,
                "status": result.status,
                "stopping_reason": result.stopping_reason,
                **result.work,
                **metrics,
            }
        )
    report = json.dumps(
        {
            "case_id": case.case_id,
            "results": rows,
            "unavailable_algorithms": unavailable,
        },
        indent=2,
        allow_nan=False,
    )
    (args.out / "comparison.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    return 2 if any(row["status"] == "numerical_error" for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
