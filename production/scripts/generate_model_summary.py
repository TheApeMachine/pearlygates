"""Generate a LaTeX cross-model replication table from run directories."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def read_first_csv(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows[0] if rows else {}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def finite_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if math.isfinite(number) else float("nan")


def fmt(value: Any, digits: int = 3) -> str:
    number = finite_float(value)
    if math.isnan(number):
        return "--"
    return f"{number:.{digits}f}"


def escape_tex(value: str) -> str:
    return (
        str(value)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def model_label(run_dir: Path, run_json: dict[str, Any]) -> str:
    model = ((run_json.get("config") or {}).get("model") or {}).get("name")
    return str(model or run_dir.name)


def summarize_run(run_dir: Path) -> dict[str, Any] | None:
    run_json_path = run_dir / "run.json"
    if not run_json_path.exists():
        return None
    try:
        run_json = json.loads(run_json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        run_json = {}

    subspace = read_first_csv(run_dir / "frontier_subspace.csv")
    shared = read_first_csv(run_dir / "frontier_shared_local.csv")
    profiles = read_csv_rows(run_dir / "frontier_layer_profiles.csv")
    cross_domain = read_csv_rows(run_dir / "frontier_cross_domain_summary.csv")
    benchmarks = read_csv_rows(run_dir / "benchmarks.csv")

    canonical_profile = next((row for row in profiles if row.get("label") == "canonical"), {})
    eligible_cross_domain = [
        row for row in cross_domain if finite_float(row.get("mean_random_nt_gap")) == finite_float(row.get("mean_random_nt_gap"))
    ]
    best_transfer = max(
        (finite_float(row.get("mean_random_nt_gap")) for row in eligible_cross_domain),
        default=float("nan"),
    )
    valid_specs = sum(1 for row in benchmarks if not row.get("skipped_reason"))

    return {
        "model": model_label(run_dir, run_json),
        "valid_specs": valid_specs if benchmarks else float("nan"),
        "subspace_nt": subspace.get("subspace_nt", ""),
        "random_nt": subspace.get("random_nt_mean", ""),
        "transfer_nt": subspace.get("transfer_nt", ""),
        "shared_energy": shared.get("shared_energy_fraction", ""),
        "entropy": canonical_profile.get("normalized_entropy", ""),
        "best_cross_domain_gap": best_transfer,
    }


def write_table(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\caption{Cross-model replication summary. Each row is generated from an independent run directory under \\texttt{runs/models}.}",
        "\\label{tab:model-replication}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Model & Valid & Subspace nt & Random nt & Transfer nt & Shared energy & Entropy & Best heldout gap \\\\",
        "\\midrule",
    ]
    if rows:
        for row in rows:
            lines.append(
                " & ".join(
                    [
                        escape_tex(row["model"]),
                        fmt(row["valid_specs"], 0),
                        fmt(row["subspace_nt"]),
                        fmt(row["random_nt"]),
                        fmt(row["transfer_nt"]),
                        fmt(row["shared_energy"]),
                        fmt(row["entropy"]),
                        fmt(row["best_cross_domain_gap"]),
                    ]
                )
                + " \\\\"
            )
    else:
        lines.append("\\multicolumn{8}{c}{No completed model replication runs found.} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_run_dir", nargs="?", type=Path, default=Path("runs/models"))
    parser.add_argument("--out-dir", type=Path, default=Path("paper/tables"))
    args = parser.parse_args()

    rows = []
    if args.model_run_dir.exists():
        for run_dir in sorted(path for path in args.model_run_dir.iterdir() if path.is_dir()):
            row = summarize_run(run_dir)
            if row is not None:
                rows.append(row)
    write_table(rows, args.out_dir / "tab_model_replication.tex")
    print(f"Wrote model replication table to {args.out_dir / 'tab_model_replication.tex'}")


if __name__ == "__main__":
    main()
