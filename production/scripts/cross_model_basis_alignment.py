"""Compute matched-surface basis-coordinate alignment across model runs."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import torch

from pearlygates.basis_alignment import cca_rank_for_n, permutation_cca_summary
from pearlygates.config import RunConfig
from pearlygates.frontier import collect_residual_deltas, contrast_basis_rows
from pearlygates.modeling import load_hooked_transformer
from pearlygates.patching import validate_single_tokens
from pearlygates.specs import AUTO_STRESS_PAIRS, BENCHMARK_SUITE, PROMPT_VARIANTS, BenchmarkSpec


@dataclass
class ModelCoordinates:
    label: str
    run_dir: Path
    focal_layer: int
    fit_rank: int
    n_fit_pairs: int
    coordinate_by_spec: dict[str, list[float]]
    valid_spec_ids: list[str]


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


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def model_label(run_dir: Path, run_json: dict[str, Any]) -> str:
    model = ((run_json.get("config") or {}).get("model") or {}).get("name")
    return str(model or run_dir.name)


def focal_layer_for_run(run_dir: Path, run_json: dict[str, Any]) -> int:
    for name in ["frontier_subspace.csv", "frontier_rank_scaling.csv"]:
        rows = read_csv_rows(run_dir / name)
        if rows:
            layer = finite_float(rows[0].get("layer"))
            if math.isfinite(layer):
                return int(layer)
    frontier = run_json.get("frontier_subspace") or {}
    layer = finite_float(frontier.get("layer"))
    if math.isfinite(layer):
        return int(layer)
    raise ValueError(f"could not infer focal layer for {run_dir}")


def rank_fit_pairs() -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(clean: str, corrupt: str) -> None:
        key = (clean, corrupt)
        if key not in seen:
            seen.add(key)
            pairs.append(key)

    for spec in BENCHMARK_SUITE:
        add(spec.clean_prompt, spec.corrupt_prompt)
    for variant in PROMPT_VARIANTS:
        add(variant.clean, variant.corrupt)
    for variant in AUTO_STRESS_PAIRS:
        add(variant.clean, variant.corrupt)
    return pairs


def build_coordinates(run_dir: Path, *, rank: int, max_fit_pairs: int = 0) -> ModelCoordinates:
    run_json = read_json(run_dir / "run.json")
    cfg = RunConfig.from_mapping(run_json.get("config") or {})
    label = model_label(run_dir, run_json)
    focal_layer = focal_layer_for_run(run_dir, run_json)
    print(f"Loading {label} for basis alignment at L{focal_layer}...")
    model = load_hooked_transformer(cfg.model)
    fit_pairs = rank_fit_pairs()
    if max_fit_pairs > 0:
        fit_pairs = fit_pairs[:max_fit_pairs]
    with torch.inference_mode():
        deltas = collect_residual_deltas(model, [focal_layer], fit_pairs)
        q_rows = contrast_basis_rows(deltas, rank=rank)
        coordinate_by_spec: dict[str, list[float]] = {}
        valid_spec_ids: list[str] = []
        for spec in BENCHMARK_SUITE:
            if validate_single_tokens(model, spec.target_token, spec.distractor_token):
                continue
            delta = collect_residual_deltas(model, [focal_layer], [(spec.clean_prompt, spec.corrupt_prompt)])[0]
            coeffs = (q_rows @ delta.reshape(-1).float().cpu()).tolist()
            coordinate_by_spec[spec.id] = [float(value) for value in coeffs]
            valid_spec_ids.append(spec.id)
    actual_rank = int(q_rows.shape[0])
    del model
    gc.collect()
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return ModelCoordinates(
        label=label,
        run_dir=run_dir,
        focal_layer=focal_layer,
        fit_rank=actual_rank,
        n_fit_pairs=len(fit_pairs),
        coordinate_by_spec=coordinate_by_spec,
        valid_spec_ids=valid_spec_ids,
    )


def pair_rows(
    models: list[ModelCoordinates],
    *,
    requested_rank: int,
    top_k: int,
    null_trials: int,
    seed: int,
    ridge: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    spec_lookup: dict[str, BenchmarkSpec] = {spec.id: spec for spec in BENCHMARK_SUITE}
    for left, right in combinations(models, 2):
        common = sorted(set(left.coordinate_by_spec) & set(right.coordinate_by_spec))
        cca_rank = cca_rank_for_n(len(common), requested_rank, left.fit_rank, right.fit_rank)
        if cca_rank <= 0:
            continue
        left_matrix = torch.tensor([left.coordinate_by_spec[spec_id][:cca_rank] for spec_id in common])
        right_matrix = torch.tensor([right.coordinate_by_spec[spec_id][:cca_rank] for spec_id in common])
        summary = permutation_cca_summary(
            left_matrix,
            right_matrix,
            trials=null_trials,
            seed=seed,
            top_k=top_k,
            ridge=ridge,
        )
        rows.append(
            {
                "left_model": left.label,
                "right_model": right.label,
                "left_layer": left.focal_layer,
                "right_layer": right.focal_layer,
                "left_fit_rank": left.fit_rank,
                "right_fit_rank": right.fit_rank,
                "cca_rank": cca_rank,
                "n_common": len(common),
                "n_fit_pairs_left": left.n_fit_pairs,
                "n_fit_pairs_right": right.n_fit_pairs,
                "cca1": summary.cca1,
                f"cca_mean_top{top_k}": summary.mean_topk,
                f"perm_mean_top{top_k}": summary.null_mean_topk,
                f"perm_sd_top{top_k}": summary.null_sd_topk,
                f"z_top{top_k}": summary.z_topk,
                f"p_top{top_k}": summary.p_topk,
                "common_surface_ids": ",".join(common),
                "common_surface_labels": ",".join(spec_lookup[spec_id].domain for spec_id in common),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_table(path: Path, rows: list[dict[str, Any]], *, top_k: int, null_trials: int) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    mean_key = f"cca_mean_top{top_k}"
    perm_key = f"perm_mean_top{top_k}"
    z_key = f"z_top{top_k}"
    p_key = f"p_top{top_k}"
    lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\small",
        f"\\caption{{Cross-model basis-coordinate alignment. Each model's residual SVD basis is fit in its own native residual space, matched benchmark surfaces are projected into those coordinates, and regularized CCA is compared with a row-permutation null ({int(null_trials)} permutations). Here $z$ is the observed mean top-{top_k} CCA minus the permutation mean, divided by the permutation standard deviation; $p$ is the empirical one-sided permutation p-value. This is not a raw residual-basis cosine.}}",
        "\\label{tab:basis-alignment}",
        "\\begin{adjustbox}{max width=\\linewidth}",
        "\\begin{tabular}{llrrrrrrr}",
        "\\toprule",
        f"Left model & Right model & Surfaces & Rank & CCA1 & Mean top-{top_k} & Perm. top-{top_k} & z & p \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    escape_tex(row["left_model"]),
                    escape_tex(row["right_model"]),
                    fmt(row["n_common"], 0),
                    fmt(row["cca_rank"], 0),
                    fmt(row["cca1"]),
                    fmt(row[mean_key]),
                    fmt(row[perm_key]),
                    fmt(row[z_key]),
                    fmt(row[p_key]),
                ]
            )
            + " \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_run_dir", nargs="?", type=Path, default=Path("runs/models"))
    parser.add_argument("--out-dir", type=Path, default=Path("paper/tables"))
    parser.add_argument("--csv-out", type=Path, default=None)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--null-trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--max-fit-pairs", type=int, default=0)
    parser.add_argument(
        "--runs",
        nargs="*",
        default=None,
        help="Optional run-directory names under model_run_dir. Defaults to all completed runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.runs:
        run_dirs = [args.model_run_dir / name for name in args.runs]
    else:
        run_dirs = sorted(path for path in args.model_run_dir.iterdir() if (path / "run.json").exists())
    models = [
        build_coordinates(run_dir, rank=args.rank, max_fit_pairs=args.max_fit_pairs)
        for run_dir in run_dirs
    ]
    rows = pair_rows(
        models,
        requested_rank=args.rank,
        top_k=args.top_k,
        null_trials=args.null_trials,
        seed=args.seed,
        ridge=args.ridge,
    )
    csv_out = args.csv_out or (args.model_run_dir / "cross_model_basis_alignment.csv")
    write_csv(csv_out, rows)
    write_table(args.out_dir / "tab_basis_alignment.tex", rows, top_k=args.top_k, null_trials=args.null_trials)
    print(f"Wrote basis-alignment CSV to {csv_out}")
    print(f"Wrote basis-alignment table to {args.out_dir / 'tab_basis_alignment.tex'}")


if __name__ == "__main__":
    main()
