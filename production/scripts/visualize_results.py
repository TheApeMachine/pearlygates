"""Generate PDF visualization packs for PearlyGates run artifacts."""

from __future__ import annotations

import argparse
import ast
import textwrap
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm

FrameMap = dict[str, pd.DataFrame]
PageFn = Callable[[FrameMap, Path], plt.Figure | None]


LABEL_OVERRIDES = {
    "geo_france_canonical": "France canonical",
    "world_glass_drop_break": "glass drop -> broken",
    "world_intact_observation": "intact observation",
    "world_fire_heat": "fire -> hot",
    "world_freeze_cold": "freeze -> cold",
    "world_john_alive_observation": "John alive",
    "world_adversarial_caught_glass": "caught glass",
    "world_adversarial_dead_battery": "dead battery",
    "world_adversarial_hypothetical_fire": "hypothetical fire",
}

CSV_NAMES = {
    "benchmarks": "benchmarks.csv",
    "falsifications": "falsifications.csv",
    "frontier_attack": "frontier_attack.csv",
    "frontier_cross_domain_transfer": "frontier_cross_domain_transfer.csv",
    "frontier_cross_domain_summary": "frontier_cross_domain_summary.csv",
    "frontier_latent_transfer": "frontier_latent_transfer.csv",
    "frontier_layer_band_reroute": "frontier_layer_band_reroute.csv",
    "frontier_layer_band_reroute_rows": "frontier_layer_band_reroute_rows.csv",
    "frontier_layer_profile_distances": "frontier_layer_profile_distances.csv",
    "frontier_layer_profiles": "frontier_layer_profiles.csv",
    "frontier_pairwise_cosines": "frontier_pairwise_cosines.csv",
    "frontier_rank_scaling": "frontier_rank_scaling.csv",
    "frontier_residual_ranking": "frontier_residual_ranking.csv",
    "frontier_shared_local": "frontier_shared_local.csv",
    "frontier_worldline_shared_local": "frontier_worldline_shared_local.csv",
    "frontier_subspace": "frontier_subspace.csv",
    "frontier_subspace_holdout": "frontier_subspace_holdout.csv",
    "saelens_transfer": "saelens_transfer.csv",
    "attention_path_interventions": "attention_path_interventions.csv",
    "primary_head_z_denoise": "primary_head_z_denoise.csv",
    "primary_mlp_denoise": "primary_mlp_denoise.csv",
    "primary_resid_denoise": "primary_resid_denoise.csv",
    "primary_resid_noise": "primary_resid_noise.csv",
    "template_stress": "template_stress.csv",
    "worldline_audit": "worldline_audit.csv",
    "worldline_benchmarks": "worldline_benchmarks.csv",
    "worldline_model_alignment": "worldline_model_alignment.csv",
    "worldline_patch_surfaces": "worldline_patch_surfaces.csv",
    "worldline_preferences": "worldline_preferences.csv",
}


def read_frames(run_dir: Path) -> FrameMap:
    frames: FrameMap = {}
    for key, name in CSV_NAMES.items():
        path = run_dir / name
        if not path.exists() or path.stat().st_size == 0:
            frames[key] = pd.DataFrame()
            continue
        frames[key] = pd.read_csv(path)
    return frames


def numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def short_label(value: object, width: int = 28) -> str:
    text = str(value)
    text = LABEL_OVERRIDES.get(text, text)
    text = text.removeprefix("world_").removeprefix("geo_").removeprefix("stress_")
    text = text.replace("_", " ").strip()
    if len(text) <= width:
        return text
    return text[: max(1, width - 1)].rstrip() + "…"


def wrapped_label(value: object, width: int = 22) -> str:
    return textwrap.fill(short_label(value, width=80), width=width)


def dynamic_figsize(
    *,
    rows: int = 1,
    cols: int = 1,
    base: tuple[float, float] = (11.0, 8.5),
    row_height: float = 0.34,
    col_width: float = 0.45,
) -> tuple[float, float]:
    width = max(base[0], 5.0 + cols * col_width)
    height = max(base[1], 2.5 + rows * row_height)
    return (min(width, 20.0), min(height, 18.0))


def bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def setup_fig(title: str, *, figsize: tuple[float, float] = (11.0, 8.5)) -> plt.Figure:
    fig = plt.figure(figsize=figsize)
    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.98)
    return fig


def finish(fig: plt.Figure) -> plt.Figure:
    fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.95))
    return fig


def add_no_data(fig: plt.Figure, message: str = "No data available") -> plt.Figure:
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=15)
    return fig


def finite_matrix(values: pd.DataFrame) -> np.ndarray:
    arr = values.to_numpy(dtype=float).copy()
    arr[~np.isfinite(arr)] = np.nan
    return arr


def heatmap_page(
    title: str,
    matrix: pd.DataFrame,
    *,
    cmap: str = "viridis",
    center_zero: bool = False,
    cbar_label: str = "",
) -> plt.Figure:
    fig = setup_fig(title, figsize=dynamic_figsize(rows=matrix.shape[0], cols=matrix.shape[1]))
    ax = fig.add_subplot(111)
    arr = finite_matrix(matrix)
    masked = np.ma.masked_invalid(arr)
    norm = None
    if center_zero and np.isfinite(arr).any():
        max_abs = float(np.nanmax(np.abs(arr)))
        if max_abs > 0:
            norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)
    image = ax.imshow(masked, aspect="auto", cmap=cmap, norm=norm)
    x_font = 8 if matrix.shape[1] > 12 else 10
    y_font = 7 if matrix.shape[0] > 28 else 8 if matrix.shape[0] > 16 else 10
    ax.set_xticks(
        range(matrix.shape[1]),
        [wrapped_label(c, 16) for c in matrix.columns],
        rotation=35,
        ha="right",
        fontsize=x_font,
    )
    ax.set_yticks(range(matrix.shape[0]), [short_label(idx, 30) for idx in matrix.index], fontsize=y_font)
    ax.grid(False)
    cbar = fig.colorbar(image, ax=ax, shrink=0.82)
    if cbar_label:
        cbar.set_label(cbar_label)
    return finish(fig)


def title_page(frames: FrameMap, run_dir: Path) -> plt.Figure:
    fig = setup_fig("PearlyGates Visual Report", figsize=(11.0, 8.5))
    ax = fig.add_subplot(111)
    ax.axis("off")
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"Run directory: {run_dir}",
        f"Generated: {generated}",
        "",
        "Report sections:",
        "- Benchmark and worldline overview",
        "- Primary residual, MLP, and attention-head sweeps",
        "- Falsification and template-stress surfaces",
        "- Frontier causal-subspace geometry",
        "- Worldline symbolic/model alignment",
        "- Advanced diagnostics and profile geometry",
        "",
        "Each page is generated directly from the CSV artifacts in the run directory.",
    ]
    ax.text(0.05, 0.9, "\n".join(lines), va="top", fontsize=13, family="monospace")
    inventory = pd.DataFrame(
        [
            {"artifact": CSV_NAMES[key], "rows": len(df), "columns": len(df.columns)}
            for key, df in frames.items()
        ]
    )
    table = ax.table(
        cellText=inventory.values,
        colLabels=inventory.columns,
        loc="lower center",
        cellLoc="left",
        colLoc="left",
        bbox=[0.05, 0.04, 0.9, 0.42],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    return fig


def benchmark_effect_heatmap(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = frames["benchmarks"]
    if df.empty:
        return None
    df = numeric(df, ["top_den_norm", "top_den_norm_margin", "top_noise_norm", "top_noise_norm_margin"])
    matrix = df.set_index("benchmark_id")[
        ["top_den_norm", "top_den_norm_margin", "top_noise_norm", "top_noise_norm_margin"]
    ]
    matrix.columns = ["denoise nt", "denoise nm", "noise nt", "noise nm"]
    matrix = matrix.rename(index=lambda x: short_label(x, 32))
    return heatmap_page("Benchmark Recovery Fractions", matrix, cmap="magma", cbar_label="normalized effect")


def benchmark_layers_and_gaps(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = frames["benchmarks"]
    if df.empty:
        return None
    df = numeric(df, ["top_den_layer", "top_noise_layer", "clean_tgt", "corrupt_tgt", "top_den_norm", "top_noise_norm"])
    labels = [wrapped_label(x, 15) for x in df["benchmark_id"]]
    x = np.arange(len(df))
    fig = setup_fig("Benchmark Top Layers and Target Gaps", figsize=(14.0, 8.5))
    ax1 = fig.add_subplot(211)
    ax1.bar(x - 0.18, df["top_den_layer"], width=0.36, label="denoise top layer")
    ax1.bar(x + 0.18, df["top_noise_layer"], width=0.36, label="noise top layer")
    ax1.set_ylabel("layer")
    ax1.set_xticks(x, labels, rotation=60, ha="right", fontsize=8)
    ax1.legend(loc="upper left")
    ax1.grid(axis="y", alpha=0.25)
    ax2 = fig.add_subplot(212)
    gap = df["clean_tgt"] - df["corrupt_tgt"]
    ax2.scatter(gap, df["top_den_norm"], s=70, label="denoise nt", alpha=0.8)
    ax2.scatter(gap, df["top_noise_norm"], s=70, marker="s", label="noise nt", alpha=0.8)
    for _, row in df.iterrows():
        ax2.annotate(
            short_label(row["benchmark_id"], 12),
            (row["clean_tgt"] - row["corrupt_tgt"], row["top_den_norm"]),
            fontsize=6,
        )
    ax2.axhline(1.0, color="black", lw=1, alpha=0.35)
    ax2.axvline(0.0, color="black", lw=1, alpha=0.35)
    ax2.set_xlabel("clean target logit - corrupt target logit")
    ax2.set_ylabel("normalized target effect")
    ax2.legend()
    ax2.grid(alpha=0.25)
    return finish(fig)


def domain_summary(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = frames["benchmarks"]
    if df.empty or "domain" not in df:
        return None
    df = numeric(df, ["top_den_norm", "top_noise_norm", "clean_tgt", "corrupt_tgt"])
    df["target_gap"] = df["clean_tgt"] - df["corrupt_tgt"]
    grouped = df.groupby("domain")[["top_den_norm", "top_noise_norm", "target_gap"]].mean().sort_index()
    fig = setup_fig("Domain-Level Benchmark Summary", figsize=dynamic_figsize(rows=len(grouped), cols=3, base=(13.0, 8.5)))
    axes = fig.subplots(1, 3, sharey=True)
    labels = [short_label(x, 24) for x in grouped.index]
    y = np.arange(len(grouped))
    for ax, col, title in zip(
        axes,
        ["top_den_norm", "top_noise_norm", "target_gap"],
        ["mean denoise nt", "mean noise nt", "mean target gap"],
        strict=True,
    ):
        ax.barh(y, grouped[col], color="#4c78a8")
        ax.set_title(title)
        ax.axvline(0.0, color="black", lw=1, alpha=0.35)
        ax.grid(axis="x", alpha=0.25)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
    return finish(fig)


def primary_sweep_lines(frames: FrameMap, _: Path) -> plt.Figure | None:
    keys = [
        ("primary_resid_denoise", "resid denoise"),
        ("primary_resid_noise", "resid noise"),
        ("primary_mlp_denoise", "mlp denoise"),
    ]
    if all(frames[key].empty for key, _label in keys):
        return None
    fig = setup_fig("Primary Layer Sweeps", figsize=(12.5, 8.5))
    axes = fig.subplots(2, 1, sharex=True)
    for key, label in keys:
        df = numeric(frames[key], ["layer", "normalized_effect", "normalized_margin_effect"])
        if df.empty:
            continue
        axes[0].plot(df["layer"], df["normalized_effect"], marker="o", label=label)
        axes[1].plot(df["layer"], df["normalized_margin_effect"], marker="o", label=label)
    axes[0].axhline(1.0, color="black", lw=1, alpha=0.3)
    axes[1].axhline(1.0, color="black", lw=1, alpha=0.3)
    axes[0].set_ylabel("nt")
    axes[1].set_ylabel("nm")
    axes[1].set_xlabel("layer")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    return finish(fig)


def primary_logits(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = frames["primary_resid_denoise"]
    if df.empty:
        return None
    df = numeric(df, ["layer", "target_logit", "distractor_logit", "logit_margin"])
    fig = setup_fig("Primary Residual Denoise Logit Trajectories")
    ax = fig.add_subplot(111)
    ax.plot(df["layer"], df["target_logit"], marker="o", label="target logit")
    ax.plot(df["layer"], df["distractor_logit"], marker="o", label="distractor logit")
    ax.plot(df["layer"], df["logit_margin"], marker="o", label="target - distractor")
    ax.axhline(0.0, color="black", lw=1, alpha=0.3)
    ax.set_xlabel("layer")
    ax.set_ylabel("logit / margin")
    ax.grid(alpha=0.25)
    ax.legend()
    return finish(fig)


def head_heatmap(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = frames["primary_head_z_denoise"]
    if df.empty:
        return None
    df = numeric(df, ["layer", "head", "normalized_effect"])
    matrix = df.pivot_table(index="layer", columns="head", values="normalized_effect", aggfunc="mean")
    return heatmap_page("Attention Head Denoise nt Heatmap", matrix, cmap="coolwarm", center_zero=True, cbar_label="nt")


def top_heads(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = frames["primary_head_z_denoise"]
    if df.empty:
        return None
    df = numeric(df, ["layer", "head", "normalized_effect", "normalized_margin_effect"])
    top = df.sort_values("normalized_effect", ascending=False).head(20).copy()
    labels = [f"L{int(r.layer)} H{int(r.head)}" for r in top.itertuples()]
    fig = setup_fig("Top Attention Heads by Denoise nt", figsize=(12.0, 8.5))
    ax = fig.add_subplot(111)
    y = np.arange(len(top))
    ax.barh(y, top["normalized_effect"], label="nt", color="#4c78a8")
    ax.barh(y, top["normalized_margin_effect"], label="nm", color="#f58518", alpha=0.65)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.axvline(0.0, color="black", lw=1, alpha=0.4)
    ax.set_xlabel("normalized effect")
    ax.legend()
    ax.grid(axis="x", alpha=0.25)
    return finish(fig)


def surface_heatmap(frames: FrameMap, key: str, title: str, value_col: str = "normalized_effect") -> plt.Figure | None:
    df = frames[key]
    if df.empty or "prompt_label" not in df:
        return None
    df = numeric(df, ["layer", value_col])
    df["prompt_label"] = df["prompt_label"].fillna("unlabeled")
    matrix = df.pivot_table(index="prompt_label", columns="layer", values=value_col, aggfunc="mean")
    if not matrix.empty:
        peak_order = matrix.idxmax(axis=1).sort_values(kind="stable").index
        matrix = matrix.loc[peak_order]
        matrix = matrix.rename(index=lambda x: short_label(x, 34))
    return heatmap_page(title, matrix, cmap="coolwarm", center_zero=True, cbar_label=value_col)


def surface_peaks(frames: FrameMap, key: str, title: str) -> plt.Figure | None:
    df = frames[key]
    if df.empty or "prompt_label" not in df:
        return None
    df = numeric(df, ["layer", "normalized_effect", "normalized_margin_effect"])
    df["prompt_label"] = df["prompt_label"].fillna("unlabeled")
    df = df.dropna(subset=["normalized_effect"])
    if df.empty:
        return None
    idx = df.groupby("prompt_label")["normalized_effect"].idxmax()
    peaks = df.loc[idx].sort_values("layer")
    fig = setup_fig(title, figsize=dynamic_figsize(rows=len(peaks), cols=2, base=(12.5, 8.5), row_height=0.42))
    axes = fig.subplots(1, 2, sharey=True)
    labels = [short_label(x, 32) for x in peaks["prompt_label"]]
    y = np.arange(len(peaks))
    axes[0].barh(y, peaks["layer"], color="#54a24b")
    axes[0].set_xlabel("peak layer")
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[1].barh(y - 0.18, peaks["normalized_effect"], height=0.36, label="nt")
    axes[1].barh(y + 0.18, peaks["normalized_margin_effect"], height=0.36, label="nm")
    axes[1].set_xlabel("peak effect")
    axes[1].legend()
    for ax in axes:
        ax.grid(axis="x", alpha=0.25)
    return finish(fig)


def frontier_subspace_page(frames: FrameMap, _: Path) -> plt.Figure | None:
    rows = []
    for key, label in [("frontier_subspace", "fit"), ("frontier_subspace_holdout", "holdout")]:
        df = numeric(
            frames[key],
            ["full_nt", "full_nm", "subspace_nt", "subspace_nm", "random_nt_mean", "random_nm_mean"],
        )
        if df.empty:
            continue
        row = df.iloc[0]
        rows.extend(
            [
                {"setting": label, "metric": "full nt", "value": row["full_nt"]},
                {"setting": label, "metric": "subspace nt", "value": row["subspace_nt"]},
                {"setting": label, "metric": "random nt", "value": row["random_nt_mean"]},
                {"setting": label, "metric": "full nm", "value": row["full_nm"]},
                {"setting": label, "metric": "subspace nm", "value": row["subspace_nm"]},
                {"setting": label, "metric": "random nm", "value": row["random_nm_mean"]},
            ]
        )
    if not rows:
        return None
    plot_df = pd.DataFrame(rows)
    fig = setup_fig("Low-Rank Subspace Transfer vs Full Donor and Random")
    ax = fig.add_subplot(111)
    pivot = plot_df.pivot(index="metric", columns="setting", values="value")
    pivot.plot(kind="bar", ax=ax)
    ax.axhline(0.0, color="black", lw=1, alpha=0.35)
    ax.set_ylabel("normalized effect")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.25)
    return finish(fig)


def frontier_transfer_efficiency(frames: FrameMap, _: Path) -> plt.Figure | None:
    rows = []
    for key, label in [("frontier_subspace", "fit"), ("frontier_subspace_holdout", "holdout")]:
        df = numeric(frames[key], ["transfer_nt", "transfer_nm", "rank"])
        if df.empty:
            continue
        row = df.iloc[0]
        rows.append({"setting": label, "transfer nt": row["transfer_nt"], "transfer nm": row["transfer_nm"], "rank": row["rank"]})
    if not rows:
        return None
    df = pd.DataFrame(rows).set_index("setting")
    fig = setup_fig("Subspace Transfer Efficiency")
    ax = fig.add_subplot(111)
    df[["transfer nt", "transfer nm"]].plot(kind="bar", ax=ax, color=["#4c78a8", "#f58518"])
    for ix, (_setting, row) in enumerate(df.iterrows()):
        ax.text(ix, 1.04, f"rank={int(row['rank'])}", ha="center", fontsize=10)
    ax.axhline(1.0, color="black", lw=1, alpha=0.35)
    ax.set_ylim(0, max(1.15, float(np.nanmax(df[["transfer nt", "transfer nm"]].to_numpy())) + 0.15))
    ax.set_ylabel("subspace / full donor")
    ax.set_xlabel("")
    ax.grid(axis="y", alpha=0.25)
    return finish(fig)


def rank_scaling_curve_page(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = numeric(
        frames["frontier_rank_scaling"],
        [
            "requested_rank",
            "rank",
            "transfer_nt",
            "transfer_nm",
            "random_nt_mean",
            "random_nm_mean",
            "cumulative_energy",
            "spectral_effective_rank",
            "participation_rank",
        ],
    )
    if df.empty:
        return None
    df = df.sort_values(["requested_rank", "rank"])
    fig = setup_fig("Rank Scaling: Transfer Recovery vs Effective Rank", figsize=(12.0, 8.0))
    ax1 = fig.add_subplot(211)
    x = df["rank"].to_numpy()
    ax1.plot(x, df["transfer_nt"], marker="o", lw=2, label="learned transfer nt")
    ax1.plot(x, df["transfer_nm"], marker="s", lw=2, label="learned transfer nm")
    if "random_nt_mean" in df:
        ax1.plot(x, df["random_nt_mean"], marker="o", ls="--", color="gray", label="random nt")
    ax1.axhline(0.9, color="black", lw=1, alpha=0.25)
    ax1.axhline(1.0, color="black", lw=1, alpha=0.35)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(x, [str(int(v)) for v in x])
    ax1.set_ylabel("subspace / full donor")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right")

    ax2 = fig.add_subplot(212)
    ax2.plot(x, df["cumulative_energy"], marker="o", color="#54a24b", label="SVD cumulative energy")
    eff = float(df["spectral_effective_rank"].dropna().iloc[0]) if df["spectral_effective_rank"].notna().any() else np.nan
    pr = float(df["participation_rank"].dropna().iloc[0]) if df["participation_rank"].notna().any() else np.nan
    if np.isfinite(eff):
        ax2.axvline(eff, color="#e45756", ls="--", lw=1.5, label=f"entropy rank={eff:.1f}")
    if np.isfinite(pr):
        ax2.axvline(pr, color="#f58518", ls=":", lw=1.8, label=f"participation rank={pr:.1f}")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(x, [str(int(v)) for v in x])
    ax2.set_xlabel("actual rank")
    ax2.set_ylabel("residual-delta energy")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right")
    return finish(fig)


def pairwise_cosines(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = numeric(frames["frontier_pairwise_cosines"], ["left", "right", "abs_cosine"])
    if df.empty:
        return None
    n = int(max(df["left"].max(), df["right"].max())) + 1
    matrix = np.eye(n)
    for row in df.itertuples():
        matrix[int(row.left), int(row.right)] = row.abs_cosine
        matrix[int(row.right), int(row.left)] = row.abs_cosine
    fig = setup_fig("Pairwise Residual-Delta Cosines", figsize=(13.0, 6.5))
    ax1, ax2 = fig.subplots(1, 2)
    image = ax1.imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis")
    ax1.set_title("absolute cosine matrix")
    ax1.set_xlabel("surface index")
    ax1.set_ylabel("surface index")
    fig.colorbar(image, ax=ax1, shrink=0.75)
    ax2.hist(df["abs_cosine"], bins=min(12, max(4, len(df))), color="#4c78a8", edgecolor="white")
    ax2.set_title("cosine distribution")
    ax2.set_xlabel("|cosine|")
    ax2.set_ylabel("pairs")
    ax2.grid(axis="y", alpha=0.25)
    return finish(fig)


def shared_local(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = numeric(
        frames["frontier_shared_local"],
        [
            "shared_energy_fraction",
            "local_energy_fraction",
            "mean_subspace_alignment",
            "residual_pairwise_abs_cos_mean",
            "residual_norm_mean",
        ],
    )
    if df.empty:
        return None
    row = df.iloc[0]
    try:
        singular = ast.literal_eval(str(row.get("singular_value_energy", "[]")))
    except (SyntaxError, ValueError):
        singular = []
    fig = setup_fig("Shared vs Local Residual Geometry", figsize=(13.0, 7.5))
    axes = fig.subplots(1, 3)
    axes[0].bar(["shared", "local"], [row["shared_energy_fraction"], row["local_energy_fraction"]], color=["#4c78a8", "#f58518"])
    axes[0].set_ylim(0, 1)
    axes[0].set_title("delta energy split")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(
        ["alignment", "resid cos", "resid norm"],
        [row["mean_subspace_alignment"], row["residual_pairwise_abs_cos_mean"], row["residual_norm_mean"]],
        color=["#54a24b", "#e45756", "#72b7b2"],
    )
    axes[1].set_title("shared/local diagnostics")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].grid(axis="y", alpha=0.25)
    if singular:
        axes[2].plot(range(1, len(singular) + 1), singular, marker="o")
        axes[2].bar(range(1, len(singular) + 1), singular, alpha=0.3)
    axes[2].set_title("singular energy")
    axes[2].set_xlabel("component")
    axes[2].set_ylabel("energy fraction")
    axes[2].grid(alpha=0.25)
    return finish(fig)


def worldline_shared_local(frames: FrameMap, _: Path) -> plt.Figure | None:
    rows = []
    has_worldline = False
    for key, label in [
        ("frontier_shared_local", "prompt variants"),
        ("frontier_worldline_shared_local", "worldline surfaces"),
    ]:
        df = numeric(
            frames[key],
            [
                "shared_energy_fraction",
                "local_energy_fraction",
                "mean_subspace_alignment",
                "residual_pairwise_abs_cos_mean",
                "residual_norm_mean",
            ],
        )
        if df.empty:
            continue
        has_worldline = has_worldline or key == "frontier_worldline_shared_local"
        row = df.iloc[0]
        rows.append(
            {
                "family": label,
                "shared_energy": row["shared_energy_fraction"],
                "local_energy": row["local_energy_fraction"],
                "alignment": row["mean_subspace_alignment"],
                "residual_cosine": row["residual_pairwise_abs_cos_mean"],
                "residual_norm": row["residual_norm_mean"],
                "surfaces": row.get("n_surfaces", np.nan),
            }
        )
    if not rows or not has_worldline:
        return None
    df = pd.DataFrame(rows).set_index("family")
    fig = setup_fig("Worldline Shared/Local Residual Geometry", figsize=(12.5, 7.4))
    axes = fig.subplots(1, 2)
    df[["shared_energy", "local_energy"]].plot(kind="bar", ax=axes[0], color=["#4c78a8", "#f58518"])
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("energy fraction")
    axes[0].set_title("energy split")
    axes[0].tick_params(axis="x", rotation=20)
    df[["alignment", "residual_cosine"]].plot(kind="bar", ax=axes[1], color=["#54a24b", "#e45756"])
    axes[1].set_xlabel("")
    axes[1].set_title("geometry diagnostics")
    axes[1].tick_params(axis="x", rotation=20)
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    for ix, row in enumerate(df.itertuples()):
        axes[0].text(ix, 1.02, f"n={int(row.surfaces)}" if np.isfinite(row.surfaces) else "n=--", ha="center", fontsize=9)
    return finish(fig)


def frontier_profiles(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = numeric(frames["frontier_layer_profiles"], ["peak_layer", "mean_layer", "layer_sd", "normalized_entropy", "effective_layers", "top3_mass"])
    if df.empty:
        return None
    labels = [short_label(x, 18) for x in df["label"]]
    x = np.arange(len(df))
    fig = setup_fig("Layer Profile Distribution Summaries", figsize=(13.5, 8.5))
    axes = fig.subplots(3, 1, sharex=True)
    axes[0].bar(x - 0.18, df["peak_layer"], width=0.36, label="peak layer")
    axes[0].bar(x + 0.18, df["mean_layer"], width=0.36, label="mean layer")
    axes[1].bar(x - 0.18, df["normalized_entropy"], width=0.36, label="normalized entropy")
    axes[1].bar(x + 0.18, df["top3_mass"], width=0.36, label="top3 mass")
    axes[2].bar(x - 0.18, df["effective_layers"], width=0.36, label="effective layers")
    axes[2].bar(x + 0.18, df["layer_sd"], width=0.36, label="layer sd")
    axes[2].set_xticks(x, labels, rotation=45, ha="right")
    for ax in axes:
        ax.legend(loc="upper left")
        ax.grid(axis="y", alpha=0.25)
    return finish(fig)


def frontier_profile_distances(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = numeric(frames["frontier_layer_profile_distances"], ["symmetric_kl", "earth_mover"])
    if df.empty:
        return None
    labels = [short_label(x, 18) for x in df["right_label"]]
    x = np.arange(len(df))
    fig = setup_fig("Layer Profile Distance from Canonical", figsize=(12.0, 8.0))
    axes = fig.subplots(2, 1, sharex=True)
    axes[0].bar(x, df["symmetric_kl"], color="#4c78a8")
    axes[0].set_ylabel("symmetric KL")
    axes[1].bar(x, df["earth_mover"], color="#f58518")
    axes[1].set_ylabel("Earth mover")
    axes[1].set_xticks(x, labels, rotation=45, ha="right")
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    return finish(fig)


def residual_ranking(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = numeric(frames["frontier_residual_ranking"], ["layer", "nt", "nm"])
    if df.empty:
        return None
    # The CSV is emitted in competitive-rank order. Plot by layer order so the
    # connecting segments show a layer profile rather than a ranked traversal.
    df = df.sort_values("layer")
    fig = setup_fig("Competitive Residual Ranking")
    ax = fig.add_subplot(111)
    ax.plot(df["layer"], df["nt"], marker="o", label="nt")
    ax.plot(df["layer"], df["nm"], marker="o", label="nm")
    ax.axhline(1.0, color="black", lw=1, alpha=0.35)
    ax.set_xlabel("layer")
    ax.set_ylabel("normalized effect")
    ax.grid(alpha=0.25)
    ax.legend()
    return finish(fig)


def latent_and_attack(frames: FrameMap, _: Path) -> plt.Figure | None:
    latent = numeric(frames["frontier_latent_transfer"], ["nt", "nm", "latent_dim", "topk"])
    pretrained = numeric(frames["saelens_transfer"], ["nt", "nm", "latent_dim", "topk"])
    attack = numeric(frames["frontier_attack"], ["baseline_layer", "shifted_layer", "drift", "shifted_patch_nt", "shifted_patch_nm"])
    if latent.empty and pretrained.empty and attack.empty:
        return None
    panels = [
        name
        for name, frame in [
            ("latent", latent),
            ("pretrained", pretrained),
            ("attack", attack),
        ]
        if not frame.empty
    ]
    fig = setup_fig("Latent Transfer and Fingerprint Drift", figsize=(max(10.5, 5.6 * len(panels)), 7.0))
    axes_raw = fig.subplots(1, len(panels), squeeze=False)
    axes_by_panel = dict(zip(panels, axes_raw.reshape(-1), strict=True))
    if not latent.empty:
        row = latent.iloc[0]
        ax = axes_by_panel["latent"]
        ax.bar(["latent nt", "latent nm"], [row["nt"], row["nm"]], color=["#4c78a8", "#f58518"])
        ax.set_title(f"toy SAE topk={int(row['topk'])}, dim={int(row['latent_dim'])}")
        ax.axhline(1.0, color="black", lw=1, alpha=0.35)
        ax.grid(axis="y", alpha=0.25)
    if not pretrained.empty:
        row = pretrained.iloc[0]
        ax = axes_by_panel["pretrained"]
        ax.bar(["SAE nt", "SAE nm"], [row["nt"], row["nm"]], color=["#54a24b", "#b279a2"])
        ax.set_title(f"pretrained SAE topk={int(row['topk'])}, dim={int(row['latent_dim'])}")
        ax.axhline(1.0, color="black", lw=1, alpha=0.35)
        ax.grid(axis="y", alpha=0.25)
    if not attack.empty:
        row = attack.iloc[0]
        ax = axes_by_panel["attack"]
        ax.bar(["baseline layer", "shifted layer", "drift"], [row["baseline_layer"], row["shifted_layer"], row["drift"]], color=["#54a24b", "#e45756", "#72b7b2"])
        twin = ax.twinx()
        twin.plot(["baseline layer", "shifted layer", "drift"], [np.nan, row["shifted_patch_nt"], row["shifted_patch_nm"]], marker="o", color="black", label="shifted nt/nm")
        ax.set_title("fingerprint attack drift")
        ax.set_ylabel("layer / drift")
        twin.set_ylabel("shifted patch effect")
        ax.grid(axis="y", alpha=0.25)
    return finish(fig)


def fingerprint_drift_diagnostic(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = numeric(
        frames["frontier_attack"],
        ["baseline_layer", "shifted_layer", "drift", "mutant_target_logit", "mutant_margin", "shifted_patch_nt", "shifted_patch_nm"],
    )
    if df.empty:
        return None
    row = df.iloc[0]
    fig = setup_fig("Fingerprint Drift Anti-Localization Diagnostic", figsize=(12.0, 7.6))
    axes = fig.subplots(1, 2)
    axes[0].bar(
        ["baseline\nbest layer", "mutated\nbest layer", "absolute\ndrift"],
        [row["baseline_layer"], row["shifted_layer"], row["drift"]],
        color=["#54a24b", "#e45756", "#72b7b2"],
        alpha=0.9,
    )
    axes[0].set_ylabel("layer / drift")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(["shifted nt", "shifted nm"], [row["shifted_patch_nt"], row["shifted_patch_nm"]], color=["#4c78a8", "#f58518"])
    axes[1].axhline(0.0, color="black", lw=1, alpha=0.35)
    axes[1].axhline(1.0, color="black", lw=1, alpha=0.25)
    axes[1].set_ylabel("normalized recovery")
    axes[1].grid(axis="y", alpha=0.25)
    prompt = str(row.get("mutated_corrupt_prompt", ""))
    if prompt:
        fig.text(0.5, 0.05, textwrap.fill(prompt, width=120), ha="center", va="bottom", fontsize=8)
    return finish(fig)


def cross_domain_transfer_heatmap(frames: FrameMap, _: Path) -> plt.Figure | None:
    summary = numeric(frames["frontier_cross_domain_summary"], ["mean_transfer_nt"])
    if not summary.empty:
        matrix = summary.pivot_table(index="fit_domain", columns="test_domain", values="mean_transfer_nt", aggfunc="mean")
        return heatmap_page("Cross-Domain Held-Out Transfer Efficiency (nt)", matrix, cmap="magma", cbar_label="subspace/full")
    df = frames["frontier_cross_domain_transfer"]
    if df.empty:
        return None
    df = numeric(df, ["transfer_nt", "transfer_nm", "subspace_nt", "random_nt_mean", "clean_target_gap"])
    eligible = df[df["skipped_reason"].fillna("") == ""].copy()
    if eligible.empty:
        return None
    eligible["column"] = eligible["test_domain"].astype(str) + "\n" + eligible["test_id"].map(lambda x: short_label(x, 18))
    matrix = eligible.pivot_table(index="fit_domain", columns="column", values="transfer_nt", aggfunc="mean")
    return heatmap_page("Cross-Domain Held-Out Transfer Efficiency (nt)", matrix, cmap="magma", cbar_label="subspace/full")


def cross_domain_random_gap(frames: FrameMap, _: Path) -> plt.Figure | None:
    summary = numeric(
        frames["frontier_cross_domain_summary"],
        ["mean_transfer_nt", "mean_random_nt_gap", "mean_random_nt_z", "mean_empirical_nt_gap"],
    )
    if not summary.empty:
        df = summary[summary["n_eligible"].fillna(0).astype(int) > 0].copy()
        if df.empty:
            return None
        df = df.sort_values("mean_transfer_nt")
        labels = [f"{short_label(row.fit_domain, 14)} -> {short_label(row.test_domain, 18)}" for row in df.itertuples()]
        y = np.arange(len(df))
        fig = setup_fig("Cross-Domain Aggregate Transfer vs Null Controls", figsize=dynamic_figsize(rows=len(df), cols=3, base=(13.5, 8.5), row_height=0.36))
        axes = fig.subplots(1, 3, sharey=True)
        axes[0].barh(y, df["mean_transfer_nt"], color="#4c78a8")
        axes[0].axvline(1.0, color="black", lw=1, alpha=0.35)
        axes[0].set_xlabel("mean transfer nt")
        axes[0].set_yticks(y, labels)
        axes[0].invert_yaxis()
        axes[1].barh(y, df["mean_random_nt_gap"], color="#e45756")
        axes[1].axvline(0.0, color="black", lw=1, alpha=0.35)
        axes[1].set_xlabel("mean subspace nt - random nt")
        if "mean_empirical_nt_gap" in df:
            axes[2].barh(y, df["mean_empirical_nt_gap"], color="#f58518")
        axes[2].axvline(0.0, color="black", lw=1, alpha=0.35)
        axes[2].set_xlabel("mean subspace nt - empirical nt")
        for ax in axes:
            ax.grid(axis="x", alpha=0.25)
        return finish(fig)
    df = frames["frontier_cross_domain_transfer"]
    if df.empty:
        return None
    df = numeric(df, ["subspace_nt", "random_nt_mean", "empirical_nt_mean", "transfer_nt", "clean_target_gap"])
    df = df[df["skipped_reason"].fillna("") == ""].copy()
    if df.empty:
        return None
    df["gap_vs_random"] = df["subspace_nt"] - df["random_nt_mean"]
    df["gap_vs_empirical"] = df["subspace_nt"] - df["empirical_nt_mean"] if "empirical_nt_mean" in df else np.nan
    df = df.sort_values("transfer_nt")
    labels = [
        f"{short_label(row.fit_domain, 12)} -> {short_label(row.test_id, 20)}"
        for row in df.itertuples()
    ]
    y = np.arange(len(df))
    fig = setup_fig("Cross-Domain Subspace Transfer vs Null Controls", figsize=dynamic_figsize(rows=len(df), cols=3, base=(13.5, 8.5), row_height=0.36))
    axes = fig.subplots(1, 3, sharey=True)
    axes[0].barh(y, df["transfer_nt"], color="#4c78a8")
    axes[0].axvline(1.0, color="black", lw=1, alpha=0.35)
    axes[0].set_xlabel("transfer nt")
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[1].barh(y, df["gap_vs_random"], color="#e45756")
    axes[1].axvline(0.0, color="black", lw=1, alpha=0.35)
    axes[1].set_xlabel("subspace nt - random nt")
    axes[2].barh(y, df["gap_vs_empirical"], color="#f58518")
    axes[2].axvline(0.0, color="black", lw=1, alpha=0.35)
    axes[2].set_xlabel("subspace nt - empirical nt")
    for ax in axes:
        ax.grid(axis="x", alpha=0.25)
    return finish(fig)


def layer_band_reroute_summary(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = frames["frontier_layer_band_reroute"]
    if df.empty:
        return None
    df = numeric(df, ["ablated_count", "best_layer", "best_nt", "best_nm", "profile_entropy", "profile_effective_layers"])
    labels = [short_label(x, 18) for x in df["band_label"]]
    x = np.arange(len(df))
    fig = setup_fig("Layer-Band Reroute Ablation Summary", figsize=(12.5, 8.5))
    axes = fig.subplots(3, 1, sharex=True)
    axes[0].bar(x - 0.18, df["best_layer"], width=0.36, label="best layer")
    axes[0].bar(x + 0.18, df["ablated_count"], width=0.36, label="ablated count")
    axes[1].bar(x - 0.18, df["best_nt"], width=0.36, label="best nt")
    axes[1].bar(x + 0.18, df["best_nm"], width=0.36, label="best nm")
    axes[1].axhline(1.0, color="black", lw=1, alpha=0.35)
    axes[2].bar(x - 0.18, df["profile_entropy"], width=0.36, label="profile entropy")
    axes[2].bar(x + 0.18, df["profile_effective_layers"], width=0.36, label="effective layers")
    axes[2].set_xticks(x, labels, rotation=35, ha="right")
    for ax in axes:
        ax.legend(loc="upper left")
        ax.grid(axis="y", alpha=0.25)
    return finish(fig)


def layer_band_reroute_heatmap(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = frames["frontier_layer_band_reroute_rows"]
    if df.empty:
        return None
    df = numeric(df, ["layer", "normalized_effect"])
    matrix = df.pivot_table(index="prompt_label", columns="layer", values="normalized_effect", aggfunc="mean")
    matrix = matrix.rename(index=lambda x: short_label(x, 24))
    return heatmap_page("Layer-Band Reroute Residual Sweep nt", matrix, cmap="coolwarm", center_zero=True, cbar_label="nt")


def worldline_alignment(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = frames["worldline_model_alignment"]
    if df.empty:
        return None
    df = numeric(df, ["worldline_margin", "model_margin"])
    aligned = bool_series(df["aligned"]) if "aligned" in df else pd.Series([True] * len(df))
    fig = setup_fig("Worldline Prior vs Model Logit Margins")
    ax = fig.add_subplot(111)
    colors = np.where(aligned, "#54a24b", "#e45756")
    ax.scatter(df["worldline_margin"], df["model_margin"], s=90, c=colors, alpha=0.85)
    for _, row in df.iterrows():
        ax.annotate(short_label(row["benchmark_id"], 12), (row["worldline_margin"], row["model_margin"]), fontsize=8)
    ax.axhline(0.0, color="black", lw=1, alpha=0.35)
    ax.axvline(0.0, color="black", lw=1, alpha=0.35)
    ax.set_xlabel("symbolic worldline margin")
    ax.set_ylabel("model target-distractor margin")
    ax.grid(alpha=0.25)
    return finish(fig)


def worldline_preferences(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = numeric(frames["worldline_preferences"], ["target_total", "distractor_total", "margin"])
    if df.empty:
        return None
    labels = [short_label(x, 18) for x in df["benchmark_id"]]
    x = np.arange(len(df))
    fig = setup_fig("Worldline Symbolic Preferences", figsize=(12.5, 8.5))
    axes = fig.subplots(2, 1, sharex=True)
    axes[0].bar(x - 0.18, df["target_total"], width=0.36, label="target total")
    axes[0].bar(x + 0.18, df["distractor_total"], width=0.36, label="distractor total")
    axes[1].bar(x, df["margin"], color="#4c78a8")
    axes[1].axhline(0.0, color="black", lw=1, alpha=0.4)
    axes[0].legend()
    axes[0].set_ylabel("score")
    axes[1].set_ylabel("target - distractor")
    axes[1].set_xticks(x, labels, rotation=45, ha="right")
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    return finish(fig)


def worldline_audit(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = numeric(frames["worldline_audit"], ["total", "causal_score", "hawkes_score", "contradiction_penalty"])
    if df.empty:
        return None
    labels = [short_label(x, 18) for x in df["id"]]
    x = np.arange(len(df))
    fig = setup_fig("Worldline Audit Score Decomposition", figsize=(13.0, 8.5))
    ax = fig.add_subplot(111)
    bottom_pos = np.zeros(len(df))
    bottom_neg = np.zeros(len(df))
    for col, color in [("causal_score", "#54a24b"), ("hawkes_score", "#4c78a8"), ("contradiction_penalty", "#e45756")]:
        vals = df[col].fillna(0.0).to_numpy()
        bottoms = np.where(vals >= 0, bottom_pos, bottom_neg)
        ax.bar(x, vals, bottom=bottoms, label=col, color=color, alpha=0.85)
        bottom_pos += np.where(vals >= 0, vals, 0.0)
        bottom_neg += np.where(vals < 0, vals, 0.0)
    ax.plot(x, df["total"], color="black", marker="o", label="total")
    ax.axhline(0.0, color="black", lw=1, alpha=0.4)
    ax.set_xticks(x, labels, rotation=45, ha="right")
    ax.set_ylabel("score")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    return finish(fig)


def worldline_patch_surfaces(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = frames["worldline_patch_surfaces"]
    if df.empty:
        return None
    df = numeric(df, ["target_gap", "margin_gap"])
    df["label"] = df["benchmark_id"].astype(str).map(lambda x: short_label(x, 14)) + "\n" + df["candidate"].astype(str)
    selected = bool_series(df["selected"])
    colors = np.where(selected, "#e45756", "#4c78a8")
    x = np.arange(len(df))
    fig = setup_fig("Worldline Patch-Surface Candidate Gaps", figsize=(15.5, 8.5))
    ax = fig.add_subplot(111)
    ax.bar(x - 0.18, df["target_gap"], width=0.36, label="target gap", color=colors, alpha=0.85)
    ax.bar(x + 0.18, df["margin_gap"], width=0.36, label="margin gap", color="#f58518", alpha=0.65)
    ax.axhline(0.0, color="black", lw=1, alpha=0.4)
    ax.set_xticks(x, df["label"], rotation=80, ha="right", fontsize=7)
    ax.set_ylabel("clean - corrupt")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    return finish(fig)


def worldline_benchmarks(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = numeric(frames["worldline_benchmarks"], ["top_den_layer", "top_noise_layer", "top_den_norm", "top_noise_norm"])
    if df.empty:
        return None
    labels = [short_label(x, 18) for x in df["benchmark_id"]]
    x = np.arange(len(df))
    fig = setup_fig("Worldline Activation-Patching Benchmarks", figsize=(12.5, 8.5))
    axes = fig.subplots(2, 1, sharex=True)
    axes[0].bar(x - 0.18, df["top_den_layer"], width=0.36, label="denoise layer")
    axes[0].bar(x + 0.18, df["top_noise_layer"], width=0.36, label="noise layer")
    axes[1].bar(x - 0.18, df["top_den_norm"], width=0.36, label="denoise nt")
    axes[1].bar(x + 0.18, df["top_noise_norm"], width=0.36, label="noise nt")
    axes[1].axhline(1.0, color="black", lw=1, alpha=0.35)
    axes[1].set_xticks(x, labels, rotation=45, ha="right")
    for ax in axes:
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
    return finish(fig)


def attention_path_summary(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = frames["attention_path_interventions"]
    if df.empty:
        return None
    df = numeric(df, ["nt", "nm"])
    skipped = df["skipped_reason"].fillna("") if "skipped_reason" in df else pd.Series("", index=df.index)
    ok = df[skipped.astype(str) == ""].copy()
    if ok.empty:
        return add_no_data(setup_fig("Attention Path Interventions"), "All attention-path interventions were skipped")
    labels = [short_label(x, 18) for x in ok["component"]]
    x = np.arange(len(ok))
    fig = setup_fig("Attention Path Interventions", figsize=(12.5, 7.2))
    ax = fig.add_subplot(111)
    ax.bar(x - 0.18, ok["nt"], width=0.36, label="target recovery nt", color="#4c78a8", alpha=0.85)
    ax.bar(x + 0.18, ok["nm"], width=0.36, label="margin recovery nm", color="#f58518", alpha=0.85)
    ax.axhline(0.0, color="black", lw=1, alpha=0.35)
    ax.axhline(1.0, color="black", lw=1, alpha=0.25)
    ax.set_xticks(x, labels, rotation=35, ha="right")
    ax.set_ylabel("normalized recovery")
    ax.set_xlabel("patched attention component")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    subtitle = f"layers: {ok['layers'].iloc[0]}" if "layers" in ok else ""
    if subtitle:
        ax.set_title(subtitle, fontsize=10)
    return finish(fig)


def combined_surface_matrix(
    frames: FrameMap,
    keys: list[str],
    *,
    value_col: str = "normalized_effect",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    matrices = []
    metadata = []
    for key in keys:
        df = frames[key]
        if df.empty or "prompt_label" not in df:
            continue
        df = numeric(df, ["layer", value_col])
        df["prompt_label"] = df["prompt_label"].fillna("unlabeled")
        matrix = df.pivot_table(index="prompt_label", columns="layer", values=value_col, aggfunc="mean")
        for label in matrix.index:
            metadata.append({"row_id": f"{key}:{label}", "source": key, "label": label})
        matrix.index = [f"{key}:{idx}" for idx in matrix.index]
        matrices.append(matrix)
    if not matrices:
        return pd.DataFrame(), pd.DataFrame()
    combined = pd.concat(matrices, axis=0).sort_index(axis=1)
    combined = combined.fillna(0.0)
    return combined, pd.DataFrame(metadata).set_index("row_id")


def positive_row_distribution(matrix: pd.DataFrame) -> pd.DataFrame:
    clipped = matrix.clip(lower=0.0).fillna(0.0)
    row_sums = clipped.sum(axis=1)
    out = clipped.copy()
    for idx, total in row_sums.items():
        if total > 0:
            out.loc[idx] = out.loc[idx] / total
    return out


def pca_scores(matrix: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = matrix.to_numpy(dtype=float)
    if x.shape[0] < 2 or x.shape[1] < 2:
        return np.zeros((x.shape[0], 2)), np.zeros(2)
    x = x - np.nanmean(x, axis=0, keepdims=True)
    x = np.nan_to_num(x)
    _u, s, vh = np.linalg.svd(x, full_matrices=False)
    scores = x @ vh[:2].T
    denom = float(np.sum(s * s))
    explained = (s[:2] * s[:2] / denom) if denom > 0 else np.zeros(2)
    if scores.shape[1] == 1:
        scores = np.column_stack([scores[:, 0], np.zeros(scores.shape[0])])
    return scores[:, :2], explained


def benchmark_phase_portrait(frames: FrameMap, _: Path) -> plt.Figure | None:
    chunks = []
    for key, suite in [("benchmarks", "benchmark"), ("worldline_benchmarks", "worldline")]:
        df = frames[key]
        if df.empty:
            continue
        df = numeric(df, ["top_den_norm", "top_den_norm_margin", "top_noise_norm", "top_noise_norm_margin"])
        df = df.copy()
        df["suite"] = suite
        chunks.append(df)
    if not chunks:
        return None
    df = pd.concat(chunks, ignore_index=True)
    domains = sorted(df["domain"].dropna().unique())
    colors = {domain: plt.get_cmap("tab20")(i % 20) for i, domain in enumerate(domains)}
    fig = setup_fig("nt/nm Phase Portraits Across Benchmarks", figsize=(12.5, 6.8))
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    for ax, x_col, y_col, title in [
        (axes[0], "top_den_norm", "top_den_norm_margin", "denoise"),
        (axes[1], "top_noise_norm", "top_noise_norm_margin", "noise"),
    ]:
        for domain, group in df.groupby("domain"):
            ax.scatter(group[x_col], group[y_col], s=70, color=colors.get(domain), alpha=0.8, label=domain)
        for _, row in df.iterrows():
            if abs(float(row[x_col]) - float(row[y_col])) > 0.25 or float(row[x_col]) > 1.2:
                ax.annotate(short_label(row["benchmark_id"], 13), (row[x_col], row[y_col]), fontsize=7)
        lims = [
            float(np.nanmin([df[x_col].min(), df[y_col].min(), 0.0])) - 0.05,
            float(np.nanmax([df[x_col].max(), df[y_col].max(), 1.0])) + 0.08,
        ]
        ax.plot(lims, lims, color="black", lw=1, alpha=0.35)
        ax.axhline(1.0, color="black", lw=0.8, alpha=0.2)
        ax.axvline(1.0, color="black", lw=0.8, alpha=0.2)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_title(title)
        ax.set_xlabel("nt")
        ax.set_ylabel("nm")
        ax.grid(alpha=0.25)
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7)
    return finish(fig)


def layer_band_density(frames: FrameMap, _: Path) -> plt.Figure | None:
    chunks = []
    for key, suite in [("benchmarks", "benchmark"), ("worldline_benchmarks", "worldline")]:
        df = frames[key]
        if df.empty:
            continue
        df = numeric(df, ["top_den_layer", "top_noise_layer"])
        df["suite"] = suite
        chunks.append(df)
    if not chunks:
        return None
    df = pd.concat(chunks, ignore_index=True)
    max_layer = int(np.nanmax(df[["top_den_layer", "top_noise_layer"]].to_numpy()))
    layers = np.arange(max_layer + 1)
    fig = setup_fig("Dominant-Layer Band Density", figsize=(12.0, 7.2))
    ax = fig.add_subplot(111)
    for col, label, color in [
        ("top_den_layer", "denoise top layer", "#4c78a8"),
        ("top_noise_layer", "noise top layer", "#f58518"),
    ]:
        counts = df[col].value_counts().reindex(layers, fill_value=0).sort_index()
        ax.step(layers, counts, where="mid", label=label, color=color, lw=2.5)
        ax.fill_between(layers, counts, step="mid", color=color, alpha=0.18)
    ax.set_xlabel("layer")
    ax.set_ylabel("surface count")
    ax.set_xticks(layers)
    ax.legend()
    ax.grid(alpha=0.25)
    return finish(fig)


def surface_profile_correlation(frames: FrameMap, _: Path) -> plt.Figure | None:
    matrix, meta = combined_surface_matrix(frames, ["falsifications", "template_stress"])
    if matrix.empty or len(matrix) < 2:
        return None
    dist = positive_row_distribution(matrix)
    corr = np.corrcoef(dist.to_numpy(dtype=float))
    corr_df = pd.DataFrame(corr, index=dist.index, columns=dist.index)
    order = (
        meta.assign(peak=matrix.idxmax(axis=1))
        .sort_values(["source", "peak", "label"], kind="stable")
        .index
    )
    corr_df = corr_df.loc[order, order].rename(index=lambda x: short_label(meta.loc[x, "label"], 22), columns=lambda x: short_label(meta.loc[x, "label"], 22))
    return heatmap_page("Surface Layer-Profile Correlation", corr_df, cmap="coolwarm", center_zero=True, cbar_label="Pearson r")


def surface_profile_embedding(frames: FrameMap, _: Path) -> plt.Figure | None:
    matrix, meta = combined_surface_matrix(frames, ["falsifications", "template_stress"])
    if matrix.empty or len(matrix) < 2:
        return None
    dist = positive_row_distribution(matrix)
    scores, explained = pca_scores(dist)
    fig = setup_fig("Layer-Profile PCA Embedding", figsize=(11.5, 8.0))
    ax = fig.add_subplot(111)
    colors = {"falsifications": "#4c78a8", "template_stress": "#f58518"}
    for source, group in meta.reset_index().groupby("source"):
        idxs = [dist.index.get_loc(row_id) for row_id in group["row_id"]]
        ax.scatter(scores[idxs, 0], scores[idxs, 1], s=90, color=colors.get(source, "#777777"), alpha=0.82, label=source)
        for idx, label in zip(idxs, group["label"], strict=True):
            ax.annotate(short_label(label, 15), (scores[idx, 0], scores[idx, 1]), fontsize=8)
    ax.axhline(0.0, color="black", lw=1, alpha=0.25)
    ax.axvline(0.0, color="black", lw=1, alpha=0.25)
    ax.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% var)")
    ax.legend()
    ax.grid(alpha=0.25)
    return finish(fig)


def surface_peak_phase(frames: FrameMap, _: Path) -> plt.Figure | None:
    rows = []
    for key in ["falsifications", "template_stress"]:
        df = frames[key]
        if df.empty or "prompt_label" not in df:
            continue
        df = numeric(df, ["layer", "normalized_effect", "normalized_margin_effect"])
        df = df.dropna(subset=["normalized_effect"])
        if df.empty:
            continue
        for label, group in df.groupby("prompt_label"):
            row = group.loc[group["normalized_effect"].idxmax()]
            rows.append(
                {
                    "source": key,
                    "label": label,
                    "peak_layer": row["layer"],
                    "peak_nt": row["normalized_effect"],
                    "peak_nm": row["normalized_margin_effect"],
                }
            )
    if not rows:
        return None
    df = pd.DataFrame(rows)
    fig = setup_fig("Surface Peak-Layer Phase Plot", figsize=(11.5, 7.8))
    ax = fig.add_subplot(111)
    for source, group, color, marker in [
        ("falsifications", df[df["source"] == "falsifications"], "#4c78a8", "o"),
        ("template_stress", df[df["source"] == "template_stress"], "#f58518", "s"),
    ]:
        if group.empty:
            continue
        sizes = 55 + 75 * np.clip(group["peak_nm"].fillna(0).to_numpy(), 0, None)
        ax.scatter(group["peak_layer"], group["peak_nt"], s=sizes, color=color, marker=marker, alpha=0.78, label=source)
        for _, row in group.iterrows():
            ax.annotate(short_label(row["label"], 14), (row["peak_layer"], row["peak_nt"]), fontsize=7)
    ax.axhline(1.0, color="black", lw=1, alpha=0.3)
    ax.set_xlabel("peak layer")
    ax.set_ylabel("peak nt")
    ax.legend()
    ax.grid(alpha=0.25)
    return finish(fig)


def head_layer_aggregate(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = numeric(frames["primary_head_z_denoise"], ["layer", "head", "normalized_effect", "normalized_margin_effect"])
    if df.empty:
        return None
    grouped = df.groupby("layer").agg(
        max_nt=("normalized_effect", "max"),
        mean_positive_nt=("normalized_effect", lambda s: s[s > 0].mean()),
        positive_heads=("normalized_effect", lambda s: int((s > 0).sum())),
        max_nm=("normalized_margin_effect", "max"),
    )
    fig = setup_fig("Attention-Head Layer Aggregates", figsize=(12.0, 7.5))
    ax = fig.add_subplot(111)
    ax.plot(grouped.index, grouped["max_nt"], marker="o", label="max head nt", color="#4c78a8")
    ax.plot(grouped.index, grouped["mean_positive_nt"], marker="o", label="mean positive nt", color="#54a24b")
    ax.plot(grouped.index, grouped["max_nm"], marker="o", label="max head nm", color="#f58518")
    twin = ax.twinx()
    twin.bar(grouped.index, grouped["positive_heads"], alpha=0.18, color="gray", label="positive heads")
    ax.set_xlabel("layer")
    ax.set_ylabel("effect")
    twin.set_ylabel("head count")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    twin.legend(loc="upper right")
    return finish(fig)


def head_phase_portrait(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = numeric(frames["primary_head_z_denoise"], ["layer", "head", "normalized_effect", "normalized_margin_effect"])
    if df.empty:
        return None
    fig = setup_fig("Attention Head nt/nm Phase Portrait", figsize=(10.5, 8.2))
    ax = fig.add_subplot(111)
    scatter = ax.scatter(
        df["normalized_effect"],
        df["normalized_margin_effect"],
        c=df["layer"],
        cmap="viridis",
        s=35,
        alpha=0.75,
    )
    top = df.sort_values("normalized_effect", ascending=False).head(12)
    for row in top.itertuples():
        ax.annotate(f"L{int(row.layer)}H{int(row.head)}", (row.normalized_effect, row.normalized_margin_effect), fontsize=8)
    lims = [
        float(np.nanmin([df["normalized_effect"].min(), df["normalized_margin_effect"].min(), 0.0])) - 0.05,
        float(np.nanmax([df["normalized_effect"].max(), df["normalized_margin_effect"].max(), 1.0])) + 0.05,
    ]
    ax.plot(lims, lims, color="black", lw=1, alpha=0.35)
    ax.axhline(0.0, color="black", lw=1, alpha=0.25)
    ax.axvline(0.0, color="black", lw=1, alpha=0.25)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("nt")
    ax.set_ylabel("nm")
    ax.grid(alpha=0.25)
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("layer")
    return finish(fig)


def subspace_random_control(frames: FrameMap, _: Path) -> plt.Figure | None:
    rows = []
    for key, label in [("frontier_subspace", "fit"), ("frontier_subspace_holdout", "holdout")]:
        df = numeric(
            frames[key],
            [
                "subspace_nt",
                "subspace_nm",
                "random_nt_mean",
                "random_nt_sd",
                "random_nm_mean",
                "random_nm_sd",
            ],
        )
        if df.empty:
            continue
        row = df.iloc[0]
        for metric in ["nt", "nm"]:
            sd = row[f"random_{metric}_sd"]
            z = (row[f"subspace_{metric}"] - row[f"random_{metric}_mean"]) / sd if sd and np.isfinite(sd) else np.nan
            rows.append(
                {
                    "setting": label,
                    "metric": metric,
                    "subspace": row[f"subspace_{metric}"],
                    "random_mean": row[f"random_{metric}_mean"],
                    "random_sd": sd,
                    "z": z,
                }
            )
    if not rows:
        return None
    df = pd.DataFrame(rows)
    fig = setup_fig("Subspace vs Random-Control Separation", figsize=(11.5, 7.5))
    ax = fig.add_subplot(111)
    x = np.arange(len(df))
    ax.errorbar(x, df["random_mean"], yerr=df["random_sd"], fmt="o", color="gray", capsize=5, label="random mean +/- sd")
    ax.scatter(x, df["subspace"], s=110, color="#e45756", label="learned subspace")
    for ix, row in df.iterrows():
        ax.text(ix, row["subspace"] + 0.04, f"z={row['z']:.1f}" if np.isfinite(row["z"]) else "z=nan", ha="center", fontsize=9)
    ax.set_xticks(x, [f"{r.setting}\n{r.metric}" for r in df.itertuples()])
    ax.axhline(0.0, color="black", lw=1, alpha=0.35)
    ax.set_ylabel("normalized effect")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    return finish(fig)


def claim_scorecard(frames: FrameMap, _: Path) -> plt.Figure | None:
    sub = numeric(frames["frontier_subspace"], ["transfer_nt", "transfer_nm", "random_nt_mean", "random_nm_mean"])
    shared = numeric(
        frames["frontier_shared_local"],
        ["shared_energy_fraction", "local_energy_fraction", "mean_subspace_alignment", "residual_pairwise_abs_cos_mean"],
    )
    profiles = numeric(frames["frontier_layer_profiles"], ["normalized_entropy", "effective_layers", "top3_mass"])
    if sub.empty and shared.empty and profiles.empty:
        return None
    metrics = []
    if not sub.empty:
        row = sub.iloc[0]
        metrics.extend(
            [
                ("transfer nt", row.get("transfer_nt", np.nan), 1.0),
                ("transfer nm", row.get("transfer_nm", np.nan), 1.0),
                ("random nt mean", row.get("random_nt_mean", np.nan), 1.0),
                ("random nm mean", row.get("random_nm_mean", np.nan), 1.0),
            ]
        )
    if not shared.empty:
        row = shared.iloc[0]
        metrics.extend(
            [
                ("shared energy", row.get("shared_energy_fraction", np.nan), 1.0),
                ("local energy", row.get("local_energy_fraction", np.nan), 1.0),
                ("shared alignment", row.get("mean_subspace_alignment", np.nan), 1.0),
                ("residual cosine", row.get("residual_pairwise_abs_cos_mean", np.nan), 1.0),
            ]
        )
    if not profiles.empty:
        metrics.extend(
            [
                ("mean profile entropy", profiles["normalized_entropy"].mean(), 1.0),
                ("mean effective layers", profiles["effective_layers"].mean(), max(1.0, profiles["effective_layers"].max())),
                ("mean top3 mass", profiles["top3_mass"].mean(), 1.0),
            ]
        )
    fig = setup_fig("Causal-Subspace Claim Scorecard", figsize=(12.0, 8.0))
    ax = fig.add_subplot(111)
    y = np.arange(len(metrics))
    values = np.array([m[1] for m in metrics], dtype=float)
    scales = np.array([m[2] for m in metrics], dtype=float)
    shown = values / np.where(scales == 0, 1.0, scales)
    ax.barh(y, shown, color="#4c78a8")
    ax.set_yticks(y, [m[0] for m in metrics])
    ax.invert_yaxis()
    ax.axvline(1.0, color="black", lw=1, alpha=0.35)
    ax.set_xlabel("scaled value")
    for iy, value in enumerate(values):
        ax.text(shown[iy] + 0.02, iy, f"{value:.3g}", va="center", fontsize=10)
    ax.grid(axis="x", alpha=0.25)
    return finish(fig)


def worldline_margin_residuals(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = numeric(frames["worldline_model_alignment"], ["worldline_margin", "model_margin"])
    if df.empty:
        return None
    df = df.copy()
    df["model_minus_world"] = df["model_margin"] - df["worldline_margin"]
    df = df.sort_values("model_minus_world")
    labels = [short_label(x, 28) for x in df["benchmark_id"]]
    y = np.arange(len(df))
    fig = setup_fig("Worldline Alignment Residuals", figsize=(11.5, 7.0))
    ax = fig.add_subplot(111)
    colors = np.where(df["model_minus_world"] >= 0, "#54a24b", "#e45756")
    ax.barh(y, df["model_minus_world"], color=colors, alpha=0.85)
    ax.set_yticks(y, labels)
    ax.axvline(0.0, color="black", lw=1, alpha=0.4)
    ax.set_xlabel("model margin - symbolic margin")
    ax.grid(axis="x", alpha=0.25)
    return finish(fig)


def worldline_candidate_phase(frames: FrameMap, _: Path) -> plt.Figure | None:
    df = numeric(frames["worldline_patch_surfaces"], ["target_gap", "margin_gap"])
    if df.empty:
        return None
    selected = bool_series(df["selected"])
    eligible = bool_series(df["eligible"])
    fig = setup_fig("Worldline Candidate Selection Phase Space", figsize=(11.5, 8.0))
    ax = fig.add_subplot(111)
    colors = np.where(selected, "#e45756", np.where(eligible, "#54a24b", "#4c78a8"))
    sizes = np.where(selected, 150, 65)
    ax.scatter(df["target_gap"], df["margin_gap"], c=colors, s=sizes, alpha=0.82)
    for _, row in df.iterrows():
        if str(row["selected"]).lower() == "true" or abs(float(row["target_gap"])) < 0.2:
            ax.annotate(f"{short_label(row['benchmark_id'], 13)}\n{row['candidate']}", (row["target_gap"], row["margin_gap"]), fontsize=7)
    ax.axhline(0.0, color="black", lw=1, alpha=0.35)
    ax.axvline(0.0, color="black", lw=1, alpha=0.35)
    ax.set_xlabel("target gap: clean - corrupt")
    ax.set_ylabel("margin gap: clean - corrupt")
    ax.grid(alpha=0.25)
    return finish(fig)


def write_report(run_dir: Path, output_dir: Path, section_name: str, pages: list[PageFn]) -> int:
    frames = read_frames(run_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"{section_name}.pdf"
    count = 0
    with PdfPages(pdf_path) as pdf:
        for page_fn in pages:
            fig = page_fn(frames, run_dir)
            if fig is None:
                continue
            pdf.savefig(fig)
            plt.close(fig)
            count += 1
    if count == 0:
        fig = add_no_data(setup_fig(section_name))
        with PdfPages(pdf_path) as pdf:
            pdf.savefig(fig)
        plt.close(fig)
        count = 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", default="paper", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    run_dir = args.run_dir
    output_dir = args.output_dir or run_dir / "visualizations"

    sections: dict[str, list[PageFn]] = {
        "00_overview": [title_page, benchmark_effect_heatmap, benchmark_layers_and_gaps, domain_summary],
        "01_primary_sweeps": [primary_sweep_lines, primary_logits, head_heatmap, top_heads],
        "02_surfaces": [
            lambda frames, path: surface_heatmap(frames, "falsifications", "Falsification Surfaces: Residual nt", "normalized_effect"),
            lambda frames, path: surface_heatmap(frames, "falsifications", "Falsification Surfaces: Residual nm", "normalized_margin_effect"),
            lambda frames, path: surface_peaks(frames, "falsifications", "Falsification Surface Peaks"),
            lambda frames, path: surface_heatmap(frames, "template_stress", "Template Stress: Residual nt", "normalized_effect"),
            lambda frames, path: surface_peaks(frames, "template_stress", "Template Stress Peaks"),
        ],
        "03_frontier_geometry": [
            frontier_subspace_page,
            frontier_transfer_efficiency,
            rank_scaling_curve_page,
            pairwise_cosines,
            shared_local,
            frontier_profiles,
            frontier_profile_distances,
            residual_ranking,
            latent_and_attack,
            cross_domain_transfer_heatmap,
            cross_domain_random_gap,
            layer_band_reroute_summary,
            layer_band_reroute_heatmap,
        ],
        "04_worldline": [
            worldline_alignment,
            worldline_preferences,
            worldline_audit,
            worldline_patch_surfaces,
            worldline_benchmarks,
            worldline_shared_local,
        ],
        "05_advanced_diagnostics": [
            benchmark_phase_portrait,
            layer_band_density,
            surface_profile_correlation,
            surface_profile_embedding,
            surface_peak_phase,
            head_layer_aggregate,
            head_phase_portrait,
            subspace_random_control,
            claim_scorecard,
            worldline_margin_residuals,
            worldline_candidate_phase,
            attention_path_summary,
            fingerprint_drift_diagnostic,
        ],
    }
    all_pages: list[PageFn] = []
    for pages in sections.values():
        all_pages.extend(pages)
    sections["all_results_visual_report"] = all_pages

    counts = {}
    for section, pages in sections.items():
        counts[section] = write_report(run_dir, output_dir, section, pages)

    print(f"Wrote visualizations to {output_dir}")
    for section, count in counts.items():
        print(f"  {section}.pdf: {count} page(s)")


if __name__ == "__main__":
    main()
