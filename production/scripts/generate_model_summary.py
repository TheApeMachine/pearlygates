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


def fmt_gated(row: dict[str, Any], key: str, digits: int = 3) -> str:
    if row.get("metric_status") != "ok":
        return "--"
    return fmt(row.get(key), digits)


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


def benchmark_gap(row: dict[str, str]) -> float:
    return finite_float(row.get("clean_tgt")) - finite_float(row.get("corrupt_tgt"))


def usable_benchmark(row: dict[str, str], *, min_abs_gap: float) -> bool:
    gap = benchmark_gap(row)
    return math.isfinite(gap) and gap > 0.0 and abs(gap) >= min_abs_gap


def primary_gap(run_json: dict[str, Any], fallback: float) -> float:
    baseline = ((run_json.get("primary") or {}).get("baseline") or {})
    clean = finite_float(baseline.get("clean_tgt"))
    corrupt = finite_float(baseline.get("corrupt_tgt"))
    if math.isfinite(clean) and math.isfinite(corrupt):
        return clean - corrupt
    return fallback


def rank90(rows: list[dict[str, str]]) -> float:
    candidates = []
    for row in rows:
        rank = finite_float(row.get("rank"))
        transfer = finite_float(row.get("transfer_nt"))
        if math.isfinite(rank) and math.isfinite(transfer) and transfer >= 0.9:
            candidates.append(rank)
    return min(candidates) if candidates else float("nan")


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
    rank_scaling = read_csv_rows(run_dir / "frontier_rank_scaling.csv")
    cross_domain = read_csv_rows(run_dir / "frontier_cross_domain_summary.csv")
    benchmarks = read_csv_rows(run_dir / "benchmarks.csv")
    min_abs_gap = finite_float(((run_json.get("config") or {}).get("sweep") or {}).get("min_abs_target_gap"))
    if math.isnan(min_abs_gap):
        min_abs_gap = 1.5

    primary = run_json.get("primary") or {}
    primary_id = str(primary.get("benchmark_id") or run_json.get("primary_spec_id") or "geo_france_canonical")
    profile_label = "canonical" if primary_id == "geo_france_canonical" else "primary"
    primary_profile = next((row for row in profiles if row.get("label") == profile_label), {})
    if not primary_profile:
        primary_profile = next((row for row in profiles if row.get("label") == "canonical"), {})
    canonical_benchmark = next((row for row in benchmarks if row.get("benchmark_id") == "geo_france_canonical"), {})
    anchor_gap = benchmark_gap(canonical_benchmark) if canonical_benchmark else float("nan")
    calibrated_gap = primary_gap(run_json, anchor_gap)
    eligible_cross_domain = [
        row for row in cross_domain if finite_float(row.get("mean_random_nt_gap")) == finite_float(row.get("mean_random_nt_gap"))
    ]
    best_transfer = max(
        (finite_float(row.get("mean_random_nt_gap")) for row in eligible_cross_domain),
        default=float("nan"),
    )
    usable_specs = sum(1 for row in benchmarks if usable_benchmark(row, min_abs_gap=min_abs_gap))
    transfer_nt = finite_float(subspace.get("transfer_nt"))
    if not canonical_benchmark:
        status = "no anchor"
    elif anchor_gap <= 0.0:
        status = "inverted anchor"
    elif abs(anchor_gap) < min_abs_gap:
        status = "thin anchor"
    else:
        status = "ok"
    if calibrated_gap <= 0.0:
        metric_status = "inverted primary"
    elif abs(calibrated_gap) < min_abs_gap:
        metric_status = "thin primary"
    elif math.isnan(transfer_nt):
        metric_status = "missing subspace"
    else:
        metric_status = "ok"
    first_rank_row = rank_scaling[0] if rank_scaling else {}

    return {
        "model": model_label(run_dir, run_json),
        "status": status,
        "metric_status": metric_status,
        "primary_id": primary_id,
        "usable_specs": usable_specs if benchmarks else float("nan"),
        "anchor_gap": anchor_gap,
        "primary_gap": calibrated_gap,
        "subspace_nt": subspace.get("subspace_nt", ""),
        "random_nt": subspace.get("random_nt_mean", ""),
        "transfer_nt": subspace.get("transfer_nt", ""),
        "rank90": rank90(rank_scaling),
        "spectral_effective_rank": first_rank_row.get("spectral_effective_rank", ""),
        "shared_energy": shared.get("shared_energy_fraction", ""),
        "entropy": primary_profile.get("normalized_entropy", ""),
        "best_cross_domain_gap": best_transfer,
    }


def short_latents(value: str, *, limit: int = 8) -> str:
    parts = [part.strip() for part in str(value or "").split(",") if part.strip()]
    if not parts:
        return "--"
    suffix = ",..." if len(parts) > limit else ""
    return ",".join(parts[:limit]) + suffix


def summarize_saelens_run(run_dir: Path) -> dict[str, Any] | None:
    sae = read_first_csv(run_dir / "saelens_transfer.csv")
    if not sae:
        return None
    run_json_path = run_dir / "run.json"
    try:
        run_json = json.loads(run_json_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        run_json = {}
    primary = run_json.get("primary") or {}
    skipped = str(sae.get("skipped_reason") or "")
    return {
        "model": model_label(run_dir, run_json),
        "primary_id": str(primary.get("benchmark_id") or run_json.get("primary_spec_id") or ""),
        "release": sae.get("release", ""),
        "sae_id": sae.get("sae_id", ""),
        "hook_name": sae.get("hook_name", ""),
        "topk": sae.get("topk", ""),
        "latent_dim": sae.get("latent_dim", ""),
        "nt": sae.get("nt", ""),
        "nm": sae.get("nm", ""),
        "top_latents": short_latents(str(sae.get("selected_latents", ""))),
        "status": skipped or "ok",
    }


def write_table(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\small",
        "\\caption{Cross-model replication summary. The fixed-anchor columns report whether the canonical Llama-designed surface ports to each model; metric columns use the run's selected primary surface and are withheld when that calibrated primary remains unhealthy.}",
        "\\label{tab:model-replication}",
        "\\begin{adjustbox}{max width=\\linewidth}",
        "\\begin{tabular}{lllrrrrrrrrr}",
        "\\toprule",
        "Model & Fixed anchor & Primary & Usable & Fixed gap & Primary gap & Transfer nt & Random nt & Rank90 & Eff. rank & Shared energy & Heldout gap \\\\",
        "\\midrule",
    ]
    if rows:
        for row in rows:
            lines.append(
                " & ".join(
                    [
                        escape_tex(row["model"]),
                        escape_tex(row["status"]),
                        escape_tex(row["primary_id"]),
                        fmt(row["usable_specs"], 0),
                        fmt(row["anchor_gap"]),
                        fmt(row["primary_gap"]),
                        fmt_gated(row, "transfer_nt"),
                        fmt_gated(row, "random_nt"),
                        fmt_gated(row, "rank90", 0),
                        fmt_gated(row, "spectral_effective_rank"),
                        fmt_gated(row, "shared_energy"),
                        fmt_gated(row, "best_cross_domain_gap"),
                    ]
                )
                + " \\\\"
            )
    else:
        lines.append("\\multicolumn{12}{c}{No completed model replication runs found.} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_saelens_table(rows: list[dict[str, Any]], out_path: Path) -> None:
    if not rows:
        return
    lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\small",
        "\\caption{Pretrained SAELens transfer on completed model runs. A small set of clean-minus-corrupt SAE latent deltas is patched into the corrupt run and scored with the same normalized restoration metrics.}",
        "\\label{tab:pretrained-sae}",
        "\\begin{adjustbox}{max width=\\linewidth}",
        "\\begin{tabular}{llllrrrlll}",
        "\\toprule",
        "Model & Primary & SAE id & Hook & Top-k & SAE dim & nt & nm & Top latents & Status \\\\",
        "\\midrule",
    ]
    for row in rows:
        ok = row.get("status") == "ok"
        lines.append(
            " & ".join(
                [
                    escape_tex(row["model"]),
                    escape_tex(row["primary_id"]),
                    escape_tex(row["sae_id"]),
                    escape_tex(row["hook_name"]),
                    fmt(row["topk"], 0),
                    fmt(row["latent_dim"], 0),
                    fmt(row["nt"]) if ok else "--",
                    fmt(row["nm"]) if ok else "--",
                    escape_tex(row["top_latents"]),
                    escape_tex(row["status"]),
                ]
            )
            + " \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_run_dir", nargs="?", type=Path, default=Path("runs/models"))
    parser.add_argument("--out-dir", type=Path, default=Path("paper/tables"))
    args = parser.parse_args()

    rows = []
    sae_rows = []
    if args.model_run_dir.exists():
        for run_dir in sorted(path for path in args.model_run_dir.iterdir() if path.is_dir()):
            row = summarize_run(run_dir)
            if row is not None:
                rows.append(row)
            sae_row = summarize_saelens_run(run_dir)
            if sae_row is not None:
                sae_rows.append(sae_row)
    write_table(rows, args.out_dir / "tab_model_replication.tex")
    write_saelens_table(sae_rows, args.out_dir / "tab_pretrained_sae.tex")
    print(f"Wrote model replication table to {args.out_dir / 'tab_model_replication.tex'}")


if __name__ == "__main__":
    main()
