"""Generate LaTeX tables for the PearlyGates paper from run CSV artifacts."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def tex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def label(value: object) -> str:
    text = str(value)
    overrides = {
        "geo_france_canonical": "France canonical",
        "world_glass_drop_break": "glass drop -> broken",
        "world_intact_observation": "intact observation",
        "world_fire_heat": "fire -> hot",
        "world_freeze_cold": "freeze -> cold",
    }
    text = overrides.get(text, text)
    text = text.removeprefix("geo_").removeprefix("world_")
    return text.replace("_", " ")


def fmt(value: object, digits: int = 3) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return tex_escape(value)
    if not np.isfinite(x):
        return "--"
    return f"{x:.{digits}f}"


def shorten_text(value: object, limit: int = 88) -> str:
    text = str(value).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit].rstrip()
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0].rstrip(" ,.;:")
    return f"{cut}..."


def write_table(path: Path, caption: str, label_name: str, columns: list[str], rows: list[list[object]]) -> None:
    aligns = "l" + "r" * (len(columns) - 1)
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label_name}}}",
        r"\begin{adjustbox}{max width=\linewidth}",
        rf"\begin{{tabular}}{{{aligns}}}",
        r"\toprule",
        " & ".join(tex_escape(c) for c in columns) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(str(cell) for cell in row) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{adjustbox}",
            r"\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def domain_summary(run_dir: Path, out_dir: Path) -> None:
    df = read_csv(run_dir / "benchmarks.csv")
    if df.empty:
        return
    for col in ["clean_tgt", "corrupt_tgt", "top_den_norm", "top_noise_norm", "top_den_layer"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    rows = []
    for domain, group in df.groupby("domain"):
        mode_layer = Counter(group["top_den_layer"].dropna().astype(int)).most_common(1)
        rows.append(
            [
                tex_escape(label(domain)),
                len(group),
                fmt((group["clean_tgt"] - group["corrupt_tgt"]).mean()),
                fmt(group["top_den_norm"].mean()),
                fmt(group["top_noise_norm"].mean()),
                mode_layer[0][0] if mode_layer else "--",
            ]
        )
    write_table(
        out_dir / "tab_domain_summary.tex",
        "Aggregate benchmark behavior by semantic domain. The target gap is the clean target logit minus the corrupt target logit.",
        "tab:domain-summary",
        ["Domain", "n", "Gap", "Denoise nt", "Noise nt", "Mode denoise layer"],
        rows,
    )


def subspace_table(run_dir: Path, out_dir: Path) -> None:
    rows = []
    for filename, setting in [("frontier_subspace.csv", "fit"), ("frontier_subspace_holdout.csv", "holdout")]:
        df = read_csv(run_dir / filename)
        if df.empty:
            continue
        row = df.iloc[0]
        rows.append(
            [
                setting,
                int(row["rank"]),
                fmt(row["full_nt"]),
                fmt(row["subspace_nt"]),
                fmt(row["transfer_nt"]),
                fmt(row["random_nt_mean"], 4),
                fmt(row["full_nm"]),
                fmt(row["subspace_nm"]),
                fmt(row["transfer_nm"]),
                fmt(row["random_nm_mean"], 4),
            ]
        )
    write_table(
        out_dir / "tab_subspace_transfer.tex",
        "Low-rank residual-subspace transfer compared with the full donor residual and random orthonormal controls.",
        "tab:subspace-transfer",
        ["Setting", "Rank", "Full nt", "Subspace nt", "Transfer nt", "Random nt", "Full nm", "Subspace nm", "Transfer nm", "Random nm"],
        rows,
    )


def rank_scaling_table(run_dir: Path, out_dir: Path) -> None:
    df = read_csv(run_dir / "frontier_rank_scaling.csv")
    if df.empty:
        return
    for col in [
        "requested_rank",
        "rank",
        "transfer_nt",
        "transfer_nm",
        "random_nt_mean",
        "cumulative_energy",
        "spectral_effective_rank",
        "participation_rank",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values(["rank", "requested_rank"])
    rows = [
        [
            int(row["requested_rank"]) if np.isfinite(row["requested_rank"]) else "--",
            int(row["rank"]) if np.isfinite(row["rank"]) else "--",
            fmt(row["transfer_nt"]),
            fmt(row["transfer_nm"]),
            fmt(row["random_nt_mean"], 4),
            fmt(row["cumulative_energy"]),
            fmt(row["spectral_effective_rank"]),
            fmt(row["participation_rank"]),
        ]
        for _, row in df.iterrows()
    ]
    write_table(
        out_dir / "tab_rank_scaling.tex",
        "Rank-scaling diagnostic for residual-subspace recovery. Requested ranks above the fitted delta-matrix rank are capped to the available actual rank.",
        "tab:rank-scaling",
        ["Req. rank", "Rank", "Transfer nt", "Transfer nm", "Random nt", "Cum. energy", "Entropy rank", "Part. rank"],
        rows,
    )


def shared_local_table(run_dir: Path, out_dir: Path) -> None:
    df = read_csv(run_dir / "frontier_shared_local.csv")
    if df.empty:
        return
    row = df.iloc[0]
    rows = [
        [
            int(row["layer"]),
            int(row["shared_rank"]),
            int(row["n_surfaces"]),
            fmt(row["shared_energy_fraction"]),
            fmt(row["local_energy_fraction"]),
            fmt(row["mean_subspace_alignment"]),
            fmt(row["residual_pairwise_abs_cos_mean"]),
            fmt(row["residual_norm_mean"]),
        ]
    ]
    write_table(
        out_dir / "tab_shared_local.tex",
        "Shared/local decomposition of residual clean-corrupt deltas at the focal layer.",
        "tab:shared-local",
        ["Layer", "Rank", "Surfaces", "Shared energy", "Local energy", "Alignment", "Residual cosine", "Residual norm"],
        rows,
    )


def worldline_geometry_table(run_dir: Path, out_dir: Path) -> None:
    rows = []
    has_worldline = False
    for filename, family in [
        ("frontier_shared_local.csv", "prompt variants"),
        ("frontier_worldline_shared_local.csv", "worldline surfaces"),
    ]:
        df = read_csv(run_dir / filename)
        if df.empty:
            continue
        has_worldline = has_worldline or filename == "frontier_worldline_shared_local.csv"
        row = df.iloc[0]
        rows.append(
            [
                tex_escape(family),
                int(row["layer"]),
                int(row["shared_rank"]),
                int(row["n_surfaces"]),
                fmt(row["shared_energy_fraction"]),
                fmt(row["local_energy_fraction"]),
                fmt(row["mean_subspace_alignment"]),
                fmt(row["residual_pairwise_abs_cos_mean"]),
            ]
        )
    if not rows or not has_worldline:
        return
    write_table(
        out_dir / "tab_worldline_geometry.tex",
        "Shared/local residual geometry for worldline patch surfaces, compared with the main prompt-variant decomposition.",
        "tab:worldline-geometry",
        ["Surface family", "Layer", "Rank", "Surfaces", "Shared energy", "Local energy", "Alignment", "Residual cosine"],
        rows,
    )


def layer_profiles_table(run_dir: Path, out_dir: Path) -> None:
    df = read_csv(run_dir / "frontier_layer_profiles.csv")
    if df.empty:
        return
    for col in ["peak_layer", "mean_layer", "layer_sd", "normalized_entropy", "effective_layers", "top3_mass", "active_layers"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values(["active_layers", "normalized_entropy"], ascending=[False, False]).head(8)
    rows = [
        [
            tex_escape(label(row["label"])),
            int(row["peak_layer"]) if np.isfinite(row["peak_layer"]) else "--",
            fmt(row["mean_layer"]),
            fmt(row["layer_sd"]),
            fmt(row["normalized_entropy"]),
            fmt(row["effective_layers"]),
            fmt(row["top3_mass"]),
        ]
        for _, row in df.iterrows()
    ]
    write_table(
        out_dir / "tab_layer_profiles.tex",
        "Layer-profile summaries for representative surfaces. High entropy indicates distributed mediation across many layers.",
        "tab:layer-profiles",
        ["Surface", "Peak L", "Mean L", "SD", "Entropy", "Eff. layers", "Top-3 mass"],
        rows,
    )


def fingerprint_attack_table(run_dir: Path, out_dir: Path) -> None:
    df = read_csv(run_dir / "frontier_attack.csv")
    if df.empty:
        return
    for col in [
        "baseline_layer",
        "shifted_layer",
        "drift",
        "mutant_target_logit",
        "mutant_margin",
        "shifted_patch_nt",
        "shifted_patch_nm",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    row = df.iloc[0]
    rows = [
        [
            int(row["baseline_layer"]) if np.isfinite(row["baseline_layer"]) else "--",
            int(row["shifted_layer"]) if np.isfinite(row["shifted_layer"]) else "--",
            int(row["drift"]) if np.isfinite(row["drift"]) else "--",
            fmt(row["mutant_target_logit"]),
            fmt(row["mutant_margin"]),
            fmt(row["shifted_patch_nt"]),
            fmt(row["shifted_patch_nm"]),
            tex_escape(shorten_text(row.get("mutated_corrupt_prompt", ""))),
        ]
    ]
    write_table(
        out_dir / "tab_fingerprint_attack.tex",
        "Fingerprint-drift attack. A surface perturbation shifts the best residual layer while preserving positive patch recovery.",
        "tab:fingerprint-attack",
        ["Base L", "Shifted L", "Drift", "Target logit", "Margin", "nt", "nm", "Mutated corrupt prompt"],
        rows,
    )


def worldline_table(run_dir: Path, out_dir: Path) -> None:
    df = read_csv(run_dir / "worldline_model_alignment.csv")
    if df.empty:
        return
    for col in ["worldline_margin", "model_margin"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    rows = [
        [
            tex_escape(label(row["benchmark_id"])),
            tex_escape(str(row["target_token"]).strip()),
            tex_escape(str(row["distractor_token"]).strip()),
            fmt(row["worldline_margin"]),
            fmt(row["model_margin"]),
            tex_escape(row["aligned"]),
        ]
        for _, row in df.iterrows()
    ]
    write_table(
        out_dir / "tab_worldline_alignment.tex",
        "Worldline symbolic preference margins compared with model target-minus-distractor margins.",
        "tab:worldline-alignment",
        ["Case", "Target", "Distractor", "World margin", "Model margin", "Aligned"],
        rows,
    )


def cross_domain_table(run_dir: Path, out_dir: Path) -> None:
    summary = read_csv(run_dir / "frontier_cross_domain_summary.csv")
    if not summary.empty:
        for col in [
            "mean_clean_target_gap",
            "mean_transfer_nt",
            "mean_transfer_nm",
            "mean_subspace_nt",
            "mean_random_nt",
            "mean_random_nt_gap",
            "mean_empirical_nt",
            "mean_empirical_nt_gap",
            "n_eligible",
            "n_total",
        ]:
            summary[col] = pd.to_numeric(summary[col], errors="coerce")
        summary = summary[summary["n_eligible"].fillna(0) > 0].copy()
        if not summary.empty:
            summary = summary.sort_values(
                ["fit_domain", "mean_transfer_nt"],
                ascending=[True, False],
            ).head(12)
            rows = [
                [
                    tex_escape(label(row["fit_domain"])),
                    tex_escape(label(row["test_domain"])),
                    f"{int(row['n_eligible'])}/{int(row['n_total'])}",
                    fmt(row["mean_clean_target_gap"]),
                    fmt(row["mean_transfer_nt"]),
                    fmt(row["mean_transfer_nm"]),
                    fmt(row["mean_subspace_nt"]),
                    fmt(row["mean_random_nt"]),
                    fmt(row["mean_random_nt_gap"]),
                    fmt(row.get("mean_empirical_nt", np.nan)),
                    fmt(row.get("mean_empirical_nt_gap", np.nan)),
                ]
                for _, row in summary.iterrows()
            ]
            write_table(
                out_dir / "tab_cross_domain_transfer.tex",
                "Held-out semantic-family transfer aggregated by fit and test domain. Empirical controls are same-rank bases fit from other surface groupings.",
                "tab:cross-domain-transfer",
                [
                    "Fit",
                    "Test domain",
                    "n",
                    "Gap",
                    "Transfer nt",
                    "Transfer nm",
                    "Subspace nt",
                    "Random nt",
                    "Gap vs random",
                    "Emp. nt",
                    "Gap vs emp.",
                ],
                rows,
            )
            return
    df = read_csv(run_dir / "frontier_cross_domain_transfer.csv")
    if df.empty:
        return
    for col in ["transfer_nt", "transfer_nm", "subspace_nt", "random_nt_mean", "empirical_nt_mean", "clean_target_gap"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "skipped_reason" in df:
        df = df[df["skipped_reason"].fillna("") == ""]
    if df.empty:
        return
    df = df.sort_values(["fit_domain", "test_domain", "transfer_nt"], ascending=[True, True, False]).head(12)
    rows = [
        [
            tex_escape(label(row["fit_domain"])),
            tex_escape(label(row["test_domain"])),
            tex_escape(label(row["test_id"])),
            fmt(row["clean_target_gap"]),
            fmt(row["transfer_nt"]),
            fmt(row["transfer_nm"]),
            fmt(row["subspace_nt"]),
            fmt(row["random_nt_mean"], 4),
            fmt(row.get("empirical_nt_mean", np.nan), 4),
        ]
        for _, row in df.iterrows()
    ]
    write_table(
        out_dir / "tab_cross_domain_transfer.tex",
        "Held-out semantic-family transfer. Empirical controls are same-rank bases fit from other surface groupings.",
        "tab:cross-domain-transfer",
        ["Fit", "Test domain", "Test case", "Gap", "Transfer nt", "Transfer nm", "Subspace nt", "Random nt", "Emp. nt"],
        rows,
    )


def layer_band_table(run_dir: Path, out_dir: Path) -> None:
    df = read_csv(run_dir / "frontier_layer_band_reroute.csv")
    if df.empty:
        return
    for col in ["best_layer", "best_nt", "best_nm", "profile_entropy", "profile_effective_layers", "profile_top3_mass"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    rows = [
        [
            tex_escape(row["band_label"]),
            tex_escape(row["ablated_layers"]),
            int(row["best_layer"]) if np.isfinite(row["best_layer"]) else "--",
            fmt(row["best_nt"]),
            fmt(row["best_nm"]),
            fmt(row["profile_entropy"]),
            fmt(row["profile_effective_layers"]),
            fmt(row["profile_top3_mass"]),
        ]
        for _, row in df.iterrows()
    ]
    write_table(
        out_dir / "tab_layer_band_reroute.tex",
        "Layer-band reroute ablations. Contiguous residual bands are zeroed before rerunning residual patch sweeps.",
        "tab:layer-band-reroute",
        ["Ablation", "Layers", "Best L", "Best nt", "Best nm", "Entropy", "Eff. layers", "Top-3 mass"],
        rows,
    )


def layer_band_rescue_table(run_dir: Path, out_dir: Path) -> None:
    df = read_csv(run_dir / "frontier_layer_band_rescue.csv")
    if df.empty:
        return
    for col in ["ablated_count", "rank", "target_logit", "logit_margin", "nt", "nm", "focal_layer"]:
        if col not in df:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "surface_id" not in df:
        df["surface_id"] = "primary"
    if "surface_domain" not in df:
        df["surface_domain"] = ""

    def layer_and_nt(row: pd.Series | None) -> str:
        if row is None:
            return "--"
        layer_text = str(row.get("rescue_layers", ""))
        if layer_text == "nan" or not layer_text:
            layer_text = "--"
        return f"{tex_escape(layer_text)} / {fmt(row['nt'])}"

    rows = []
    for surface_id, group in df.groupby("surface_id", sort=False):
        if group.empty:
            continue
        max_count = int(group["ablated_count"].max())
        band_df = group[group["ablated_count"] == max_count].copy()
        if band_df.empty:
            continue
        none = band_df[band_df["rescue_mode"] == "none"]
        best_full = band_df[
            (band_df["rescue_mode"] == "full")
            & (band_df["rescue_label"] != "joint band")
            & np.isfinite(band_df["nt"])
        ]
        best_subspace = band_df[
            (band_df["rescue_mode"] == "subspace")
            & (band_df["rescue_label"] != "joint band")
            & np.isfinite(band_df["nt"])
        ]
        joint_full = band_df[(band_df["rescue_mode"] == "full") & (band_df["rescue_label"] == "joint band")]
        joint_subspace = band_df[(band_df["rescue_mode"] == "subspace") & (band_df["rescue_label"] == "joint band")]
        best_full_row = best_full.sort_values("nt", ascending=False).iloc[0] if not best_full.empty else None
        best_subspace_row = best_subspace.sort_values("nt", ascending=False).iloc[0] if not best_subspace.empty else None
        joint_full_row = joint_full.iloc[0] if not joint_full.empty else None
        joint_subspace_row = joint_subspace.iloc[0] if not joint_subspace.empty else None
        subspace_gap = (
            float(joint_subspace_row["nt"]) - float(best_subspace_row["nt"])
            if joint_subspace_row is not None and best_subspace_row is not None
            else np.nan
        )
        first = band_df.iloc[0]
        rows.append(
            [
                tex_escape(label(surface_id)),
                tex_escape(label(first.get("surface_domain", ""))),
                int(first["focal_layer"]) if np.isfinite(first["focal_layer"]) else "--",
                tex_escape(first["band_label"]),
                fmt(none.iloc[0]["nt"]) if not none.empty else "--",
                layer_and_nt(best_full_row),
                fmt(joint_full_row["nt"]) if joint_full_row is not None else "--",
                layer_and_nt(best_subspace_row),
                fmt(joint_subspace_row["nt"]) if joint_subspace_row is not None else "--",
                fmt(subspace_gap),
            ]
        )
    write_table(
        out_dir / "tab_layer_band_rescue.tex",
        "Layer-band ablate-and-rescue diagnostic across selected factual surfaces. For each surface, the widest band around that surface's best denoise layer is zeroed; best single-layer full and subspace rescues are compared with joint band rescues. The subspace gap is joint subspace nt minus best single-layer subspace nt.",
        "tab:layer-band-rescue",
        ["Surface", "Domain", "Focal L", "Band", "No rescue", "Best full", "Joint full", "Best subspace", "Joint subspace", "Subspace gap"],
        rows,
    )


def attention_path_table(run_dir: Path, out_dir: Path) -> None:
    df = read_csv(run_dir / "attention_path_interventions.csv")
    if df.empty:
        return
    for col in ["nt", "nm", "target_logit", "margin"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "skipped_reason" in df:
        df = df[df["skipped_reason"].fillna("") == ""]
    if df.empty:
        return
    rows = [
        [
            tex_escape(row["component"]),
            tex_escape(row["layers"]),
            fmt(row["target_logit"]),
            fmt(row["margin"]),
            fmt(row["nt"]),
            fmt(row["nm"]),
        ]
        for _, row in df.iterrows()
    ]
    write_table(
        out_dir / "tab_attention_path.tex",
        "Attention-path interventions. Clean attention components are patched into the corrupt run at the selected layer(s).",
        "tab:attention-path",
        ["Component", "Layers", "Target logit", "Margin", "nt", "nm"],
        rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", type=Path, default=Path("runs/frontier"))
    parser.add_argument("--out-dir", type=Path, default=Path("paper/tables"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    domain_summary(args.run_dir, args.out_dir)
    subspace_table(args.run_dir, args.out_dir)
    rank_scaling_table(args.run_dir, args.out_dir)
    shared_local_table(args.run_dir, args.out_dir)
    worldline_geometry_table(args.run_dir, args.out_dir)
    layer_profiles_table(args.run_dir, args.out_dir)
    fingerprint_attack_table(args.run_dir, args.out_dir)
    worldline_table(args.run_dir, args.out_dir)
    cross_domain_table(args.run_dir, args.out_dir)
    layer_band_table(args.run_dir, args.out_dir)
    layer_band_rescue_table(args.run_dir, args.out_dir)
    attention_path_table(args.run_dir, args.out_dir)
    print(f"Wrote LaTeX tables to {args.out_dir}")


if __name__ == "__main__":
    main()
