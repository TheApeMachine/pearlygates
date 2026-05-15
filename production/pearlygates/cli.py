"""Command-line interface."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from .config import RunConfig
from .modeling import load_hooked_transformer, preferred_device, resolve_device, resolve_dtype
from .patching import final_residual_layer_idx, token_logit, top_k_scores, validate_single_tokens
from .reporting import benchmark_table, result_line
from .runner import PearlyGatesRunner
from .specs import BENCHMARK_SUITE, CANONICAL_FRANCE, PROMPT_VARIANTS
from .worldline import (
    NUNER_MODEL_ID,
    NUNER_THRESHOLD,
    WORLDLINE_SUITE,
    WorldEvidence,
    audit_worldline_cases,
    compare_worldline_to_model_logits,
    make_world_extractor,
    score_worldline_suite,
)

app = typer.Typer(help="PearlyGates activation-patching harness")
console = Console()
PACKAGE_DIR = Path(__file__).resolve().parent

DumpSourceOption = Annotated[
    bool,
    typer.Option(
        "--dump-source",
        help="Write the relevant source/config files to output_dir/source_snapshot.txt (or stdout if no output_dir).",
    ),
]
DumpSourceStdoutOption = Annotated[
    bool,
    typer.Option(
        "--dump-source-stdout",
        help="Print the relevant source/config files to stdout before command output.",
    ),
]
ExtractorOption = Annotated[
    str,
    typer.Option(
        "--extractor",
        help="Worldline extractor: lexicon, gliner, or nuner.",
    ),
]
ExtractorModelOption = Annotated[
    str,
    typer.Option(
        "--extractor-model",
        help="GLiNER/NuNER model id when --extractor is gliner/nuner.",
    ),
]
ExtractorThresholdOption = Annotated[
    float,
    typer.Option(
        "--threshold",
        help="GLiNER/NuNER entity threshold.",
    ),
]


@app.command()
def inspect(
    config: Annotated[Path | None, typer.Option("--config", "-c", help="YAML run config")] = None,
    dump_source: DumpSourceOption = False,
    dump_source_stdout: DumpSourceStdoutOption = False,
) -> None:
    """Print the resolved config and benchmark inventory without loading a model."""
    cfg = RunConfig.load(config)
    if dump_source or dump_source_stdout:
        _dump_source_bundle(
            _inspect_source_paths(config),
            title="pearlygates inspect",
            out_file=None if dump_source_stdout else Path(cfg.output_dir) / "source_snapshot.txt",
        )
    table = Table(title="PearlyGates inspection")
    table.add_column("section")
    table.add_column("value")
    resolved_device = resolve_device(cfg.model.device)
    table.add_row("model", cfg.model.name)
    table.add_row("loader", cfg.model.loader)
    table.add_row("device", f"{cfg.model.device} → {resolved_device}")
    table.add_row("dtype", str(resolve_dtype(cfg.model.dtype, resolved_device)))
    if cfg.model.n_layers is not None:
        table.add_row("n_layers", str(cfg.model.n_layers))
    if cfg.model.n_ctx is not None:
        table.add_row("n_ctx", str(cfg.model.n_ctx))
    table.add_row("output_dir", cfg.output_dir)
    table.add_row("benchmarks", str(len(BENCHMARK_SUITE)))
    table.add_row("worldline benchmarks", str(len(WORLDLINE_SUITE)))
    table.add_row("falsification surfaces", str(len(PROMPT_VARIANTS)))
    table.add_row("canonical", CANONICAL_FRANCE.id)
    console.print(table)


@app.command()
def run(
    config: Annotated[Path | None, typer.Option("--config", "-c", help="YAML run config")] = None,
    mode: Annotated[
        str,
        typer.Option("--mode", "-m", help="baseline, frontier, milestone, or all"),
    ] = "baseline",
    dump_source: DumpSourceOption = False,
    dump_source_stdout: DumpSourceStdoutOption = False,
) -> None:
    """Run the configured activation-patching experiment."""
    cfg = RunConfig.load(config)
    if dump_source or dump_source_stdout:
        _dump_source_bundle(
            _run_source_paths(config, cfg, mode),
            title=f"pearlygates run --mode {mode}",
            out_file=None if dump_source_stdout else Path(cfg.output_dir) / "source_snapshot.txt",
        )
    resolved_device = resolve_device(cfg.model.device)
    console.print(f"Loading {cfg.model.name!r} on {resolved_device} ({preferred_device()} available).")
    if resolved_device == "mps":
        console.print("[yellow]Warning: MPS support is provisional. Prefer CPU or CUDA for final results.[/yellow]")
    model = load_hooked_transformer(cfg.model)
    runner = PearlyGatesRunner(model, cfg)
    result = runner.run(mode=mode)
    console.print(f"\nResults written to [bold]{runner.output_dir}[/bold]")
    if result.benchmark_outcomes:
        console.print("\n[bold]Benchmark harness[/bold]")
        console.print(benchmark_table(result.benchmark_outcomes))
        if result.skipped_specs:
            console.print("\nSkipped specs:")
            for skipped in result.skipped_specs:
                console.print(f"  - {skipped['id']}: {skipped['reason']}")
    if result.worldline_surface_rows:
        console.print("\n[bold]Worldline patch-surface selection[/bold]")
        _print_worldline_surface_selection(result.worldline_surface_rows)
    if result.worldline_outcomes:
        console.print("\n[bold]Worldline causal-state harness[/bold]")
        console.print(benchmark_table(result.worldline_outcomes))
    if result.worldline_preference_rows:
        console.print("\n[bold]Worldline symbolic preferences[/bold]")
        _print_worldline_preferences(result.worldline_preference_rows)
        if result.worldline_skipped_specs:
            console.print("\nSkipped worldline specs:")
            for skipped in result.worldline_skipped_specs:
                console.print(f"  - {skipped['id']}: {skipped['reason']}")
    if result.worldline_model_alignment_rows:
        console.print("\n[bold]Worldline vs model preferences[/bold]")
        _print_worldline_model_comparison(result.worldline_model_alignment_rows)
    if result.worldline_audit_rows:
        console.print("\n[bold]Worldline audit[/bold]")
        _print_worldline_audit(result.worldline_audit_rows)
    if result.primary is not None:
        primary = result.primary
        console.print(f"\n[bold]Primary deep-dive[/bold] {primary.benchmark_id or 'unknown'}")
        console.print(f"Target gap: {primary.baseline.target_gap:.4f}; margin gap: {primary.baseline.margin_gap:.4f}")
        console.print(f"Readout upper-bound layer: L{final_residual_layer_idx(model):02d}")
        console.print("Top residual denoise:")
        for row in top_k_scores(primary.resid_denoise, min(cfg.sweep.top_k, len(primary.resid_denoise))):
            console.print("  " + result_line(row))
        console.print("Top residual noise:")
        for row in top_k_scores(primary.resid_noise, min(cfg.sweep.top_k, len(primary.resid_noise))):
            console.print("  " + result_line(row))
        if primary.best_mlp:
            console.print(f"Best MLP: {result_line(primary.best_mlp)}")
        if primary.best_head:
            console.print(f"Best head: {result_line(primary.best_head)}")
    if result.robustness is not None:
        console.print("\n[bold]Robustness[/bold]")
        console.print(result.robustness)
    if result.frontier_subspace:
        console.print("\n[bold]Frontier subspace (fit-on-test)[/bold]")
        console.print(result.frontier_subspace)
    if getattr(result, "frontier_subspace_holdout", None):
        console.print("\n[bold]Frontier subspace (holdout)[/bold]")
        console.print(result.frontier_subspace_holdout)
    if getattr(result, "frontier_rank_scaling", None):
        eligible = [row for row in result.frontier_rank_scaling if row.transfer_nt == row.transfer_nt]
        if eligible:
            rank90 = next((row.rank for row in eligible if row.transfer_nt >= 0.9), None)
            console.print("\n[bold]Rank-scaling recovery[/bold]")
            console.print(
                f"{len(eligible)} ranks; "
                f"rank90_nt={rank90 if rank90 is not None else 'not reached'}; "
                f"effective_rank={eligible[0].spectral_effective_rank:.2f}"
            )
    if result.frontier_shared_local:
        console.print("\n[bold]Shared/local residual geometry[/bold]")
        console.print(result.frontier_shared_local)
    if result.frontier_layer_profiles:
        console.print("\n[bold]Layer profile distributions[/bold]")
        _print_layer_profiles(result.frontier_layer_profiles)
    if result.frontier_cross_domain_transfer:
        eligible = [row for row in result.frontier_cross_domain_transfer if not row.skipped_reason]
        console.print(
            f"\n[bold]Cross-domain subspace transfer[/bold]\n"
            f"{len(eligible)} eligible evaluations; "
            f"{len(result.frontier_cross_domain_transfer) - len(eligible)} flagged thin/inverted/skipped."
        )
        for row in result.frontier_cross_domain_summary[:8]:
            console.print(
                f"  fit {row.fit_domain} -> {row.test_domain}: "
                f"transfer_nt={row.mean_transfer_nt:.3f} random_gap={row.mean_random_nt_gap:.3f} "
                f"empirical_gap={row.mean_empirical_nt_gap:.3f} "
                f"n={row.n_eligible}/{row.n_total}"
            )
    if result.frontier_layer_band_reroute:
        console.print("\n[bold]Layer-band reroute ablations[/bold]")
        for row in result.frontier_layer_band_reroute:
            console.print(
                f"  {row.band_label}: best L{row.best_layer} "
                f"nt={row.best_nt:.3f} nm={row.best_nm:.3f} H={row.profile_entropy:.3f}"
            )
    if result.frontier_layer_band_rescue:
        console.print("\n[bold]Layer-band ablate-and-rescue[/bold]")
        surface_ids = list(dict.fromkeys(row.surface_id or "primary" for row in result.frontier_layer_band_rescue))
        for surface_id in surface_ids:
            surface_rows = [row for row in result.frontier_layer_band_rescue if (row.surface_id or "primary") == surface_id]
            largest = max(row.ablated_count for row in surface_rows)
            rows = [row for row in surface_rows if row.ablated_count == largest]
            best = max(rows, key=lambda row: row.nt)
            console.print(
                f"  {surface_id} {best.band_label}: best rescue {best.rescue_label} "
                f"({best.rescue_mode}) nt={best.nt:.3f} nm={best.nm:.3f}"
            )
    if result.frozen_attention:
        console.print("\n[bold]Frozen attention[/bold]")
        console.print(result.frozen_attention)
    if result.attention_path_results:
        console.print("\n[bold]Attention path interventions[/bold]")
        for row in result.attention_path_results:
            if row.skipped_reason:
                console.print(f"  {row.component}: skipped ({row.skipped_reason})")
            else:
                console.print(f"  {row.component}: nt={row.nt:.3f} nm={row.nm:.3f}")
    if result.saelens_transfer:
        console.print("\n[bold]SAELens[/bold]")
        console.print(result.saelens_transfer)


@app.command("validate-tokens")
def validate_tokens(
    config: Annotated[Path | None, typer.Option("--config", "-c", help="YAML run config")] = None,
    dump_source: DumpSourceOption = False,
    dump_source_stdout: DumpSourceStdoutOption = False,
) -> None:
    """Load the model and report prompt tokenization compatibility."""
    cfg = RunConfig.load(config)
    if dump_source or dump_source_stdout:
        _dump_source_bundle(
            _validate_source_paths(config),
            title="pearlygates validate-tokens",
            out_file=None if dump_source_stdout else Path(cfg.output_dir) / "source_snapshot.txt",
        )
    model = load_hooked_transformer(cfg.model)
    table = Table(title="single-token target/distractor validation")
    table.add_column("benchmark")
    table.add_column("target")
    table.add_column("distractor")
    table.add_column("status")
    for spec in BENCHMARK_SUITE:
        bad = []
        for token in (spec.target_token, spec.distractor_token):
            try:
                model.to_single_token(token)
            except Exception:
                bad.append(token)
        table.add_row(spec.id, repr(spec.target_token), repr(spec.distractor_token), "ok" if not bad else f"bad: {bad}")
    console.print(table)


@app.command("worldline-audit")
def worldline_audit_cmd(
    dump_source: DumpSourceOption = False,
    dump_source_stdout: DumpSourceStdoutOption = False,
    extractor_name: ExtractorOption = "lexicon",
    extractor_model: ExtractorModelOption = NUNER_MODEL_ID,
    threshold: ExtractorThresholdOption = NUNER_THRESHOLD,
) -> None:
    """Run the model-free causal-state preference and audit cases."""
    if dump_source or dump_source_stdout:
        _dump_source_bundle(
            [PACKAGE_DIR / "worldline.py", PACKAGE_DIR / "cli.py"],
            title="pearlygates worldline-audit",
            out_file=None, # no output_dir for this command
        )
    extractor = _build_world_extractor(extractor_name, extractor_model, threshold)
    console.print(
        f"Using worldline extractor: [bold]{extractor_name}[/bold]. "
        "The tables score whether the event field prefers each target completion over "
        "its distractor before activation patching."
    )
    try:
        preference_rows = score_worldline_suite(extractor=extractor)
        audit_rows = audit_worldline_cases(extractor=extractor)
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    _print_worldline_preferences(preference_rows)
    _print_worldline_audit(audit_rows)


@app.command("worldline-extract")
def worldline_extract_cmd(
    text: Annotated[str, typer.Argument(help="Text to extract worldline evidence from.")],
    dump_source: DumpSourceOption = False,
    dump_source_stdout: DumpSourceStdoutOption = False,
    extractor_name: ExtractorOption = "lexicon",
    extractor_model: ExtractorModelOption = NUNER_MODEL_ID,
    threshold: ExtractorThresholdOption = NUNER_THRESHOLD,
) -> None:
    """Extract facts and events from text for the worldline/Hawkes layer."""
    if dump_source or dump_source_stdout:
        _dump_source_bundle(
            [PACKAGE_DIR / "worldline.py", PACKAGE_DIR / "cli.py"],
            title="pearlygates worldline-extract",
            out_file=None,
        )
    extractor = _build_world_extractor(extractor_name, extractor_model, threshold)
    try:
        evidence = extractor.extract(text)
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    _print_world_evidence(evidence)


@app.command("worldline-compare")
def worldline_compare_cmd(
    config: Annotated[Path | None, typer.Option("--config", "-c", help="YAML run config")] = None,
    dump_source: DumpSourceOption = False,
    dump_source_stdout: DumpSourceStdoutOption = False,
    extractor_name: ExtractorOption = "lexicon",
    extractor_model: ExtractorModelOption = NUNER_MODEL_ID,
    threshold: ExtractorThresholdOption = NUNER_THRESHOLD,
) -> None:
    """Compare worldline target/distractor preferences against model logits."""
    cfg = RunConfig.load(config)
    if dump_source or dump_source_stdout:
        _dump_source_bundle(
            _worldline_compare_source_paths(config),
            title="pearlygates worldline-compare",
            out_file=None if dump_source_stdout else Path(cfg.output_dir) / "source_snapshot.txt",
        )
    extractor = _build_world_extractor(extractor_name, extractor_model, threshold)
    resolved_device = resolve_device(cfg.model.device)
    console.print(f"Loading {cfg.model.name!r} on {resolved_device} ({preferred_device()} available).")
    if resolved_device == "mps":
        console.print("[yellow]Warning: MPS support is provisional. Prefer CPU or CUDA for final results.[/yellow]")
    model = load_hooked_transformer(cfg.model)
    rows, skipped = _collect_worldline_model_comparisons(model, extractor)
    _print_worldline_model_comparison(rows)
    if skipped:
        console.print("\nSkipped worldline specs:")
        for row in skipped:
            console.print(f"  - {row['id']}: {row['reason']}")


def _print_worldline_preferences(rows: list[dict[str, object]]) -> None:
    table = Table(title="worldline target-vs-distractor preferences")
    table.add_column("case")
    table.add_column("choice")
    table.add_column("pref")
    table.add_column("margin", justify="right")
    table.add_column("target evidence", max_width=20, overflow="fold")
    table.add_column("distractor evidence", max_width=20, overflow="fold")
    for row in rows:
        preferred = "target" if row["preferred_token"] == row["target_token"] else "distractor"
        table.add_row(
            _short_worldline_label(str(row["benchmark_id"])),
            f"{str(row['target_token']).strip()} / {str(row['distractor_token']).strip()}",
            preferred if row["passed"] else f"{preferred} (fail)",
            f"{float(row['margin']):+.3f}",
            str(row["target_brief"]),
            str(row["distractor_brief"]),
        )
    console.print(table)
    console.print("Positive margin means the symbolic world-state prior prefers the target completion.")


def _print_worldline_audit(rows: list[dict[str, object]]) -> None:
    table = Table(title="worldline audit")
    table.add_column("case")
    table.add_column("ok")
    table.add_column("expect")
    table.add_column("total", justify="right")
    table.add_column("contr", justify="right")
    table.add_column("driver")
    table.add_column("novel")
    for row in rows:
        table.add_row(
            _short_worldline_label(str(row["id"])),
            "yes" if row["passed"] else "no",
            "positive" if row["expected_positive"] else "negative",
            f"{float(row['total']):.3f}",
            str(row["contradiction_count"]),
            str(row["driver"]),
            str(row["novel_facts"] or row["novel_events"]),
        )
    console.print(table)
    console.print("Audit totals are signed: positive means coherent, negative means penalized.")


def _print_worldline_model_comparison(rows: list[dict[str, object]]) -> None:
    table = Table(title="worldline prior vs model logits")
    table.add_column("case")
    table.add_column("choice")
    table.add_column("align")
    table.add_column("world", justify="right")
    table.add_column("model", justify="right")
    table.add_column("w_pref")
    table.add_column("m_pref")
    table.add_column("driver", max_width=20, overflow="fold")
    for row in rows:
        table.add_row(
            _short_worldline_label(str(row["benchmark_id"])),
            f"{str(row['target_token']).strip()} / {str(row['distractor_token']).strip()}",
            "yes" if row["aligned"] else "no",
            f"{float(row['worldline_margin']):+.3f}",
            f"{float(row['model_margin']):+.3f}",
            str(row["worldline_preferred_token"]).strip(),
            str(row["model_preferred_token"]).strip(),
            str(row["target_driver"]),
        )
    console.print(table)
    console.print("Disagreements are high-value cases: the symbolic event prior and model logits prefer different continuations.")


def _print_worldline_surface_selection(rows: list[dict[str, object]]) -> None:
    selected = [row for row in rows if row["selected"]]
    table = Table(title="selected worldline corrupt surfaces")
    table.add_column("case")
    table.add_column("candidate")
    table.add_column("status")
    table.add_column("target_gap", justify="right")
    table.add_column("margin_gap", justify="right")
    table.add_column("corrupt prompt", max_width=48, overflow="fold")
    for row in selected:
        table.add_row(
            _short_worldline_label(str(row["benchmark_id"])),
            str(row["candidate"]),
            "patch" if row["eligible"] else "skip",
            f"{float(row['target_gap']):+.3f}",
            f"{float(row['margin_gap']):+.3f}",
            str(row["corrupt_prompt"]),
        )
    console.print(table)
    console.print("Worldline activation patching uses the selected corrupt prompt only when it suppresses the target logit enough.")


def _print_layer_profiles(rows: Sequence) -> None:
    table = Table()
    table.add_column("label")
    table.add_column("peak", justify="right")
    table.add_column("mean", justify="right")
    table.add_column("sd", justify="right")
    table.add_column("H", justify="right")
    table.add_column("eff_L", justify="right")
    table.add_column("top3", justify="right")
    for row in rows:
        table.add_row(
            row.label,
            str(row.peak_layer),
            f"{row.mean_layer:.2f}",
            f"{row.layer_sd:.2f}",
            f"{row.normalized_entropy:.3f}",
            f"{row.effective_layers:.2f}",
            f"{row.top3_mass:.3f}",
        )
    console.print(table)


def _print_world_evidence(evidence: WorldEvidence) -> None:
    fact_table = Table(title="worldline facts")
    fact_table.add_column("entity")
    fact_table.add_column("attr")
    fact_table.add_column("source")
    fact_table.add_column("t", justify="right")
    for fact in evidence.facts:
        fact_table.add_row(fact.entity, fact.attr, fact.source, f"{fact.t:.3f}")
    if not evidence.facts:
        fact_table.add_row("-", "-", "-", "-")
    event_table = Table(title="worldline events")
    event_table.add_column("kind")
    event_table.add_column("source")
    event_table.add_column("t", justify="right")
    for event in evidence.events:
        event_table.add_row(event.kind, event.source, f"{event.t:.3f}")
    if not evidence.events:
        event_table.add_row("-", "-", "-")
    console.print(fact_table)
    console.print(event_table)


def _short_worldline_label(value: str) -> str:
    labels = {
        "world_glass_drop_break": "drop_break",
        "world_intact_observation": "intact_obs",
        "world_fire_heat": "fire_heat",
        "world_freeze_cold": "freeze_cold",
        "world_john_alive_observation": "john_alive",
        "glass_drop_then_break": "drop_then_break",
        "glass_drop_then_intact": "drop_then_intact",
        "glass_contradiction": "contradiction",
        "fire_then_hot": "fire_then_hot",
        "freeze_then_hot": "freeze_then_hot",
    }
    return labels.get(value, value.removeprefix("world_"))


def _build_world_extractor(name: str, model_id: str, threshold: float):
    try:
        return make_world_extractor(name, model_id=model_id, threshold=threshold)
    except (RuntimeError, ValueError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc


def _collect_worldline_model_comparisons(model, extractor) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    skipped: list[dict[str, object]] = []
    for spec in WORLDLINE_SUITE:
        bad = validate_single_tokens(model, spec.target_token, spec.distractor_token)
        if bad:
            skipped.append({"id": spec.id, "reason": f"not single-token: {bad}"})
            continue
        logits, _ = model.run_with_cache(spec.clean_prompt)
        comparison = compare_worldline_to_model_logits(
            spec,
            model_target_logit=token_logit(model, logits, spec.target_token),
            model_distractor_logit=token_logit(model, logits, spec.distractor_token),
            extractor=extractor,
        )
        rows.append(comparison.to_dict())
    return rows, skipped


def _inspect_source_paths(config: Path | None) -> list[Path]:
    return _existing_paths(
        [
            config,
            PACKAGE_DIR / "cli.py",
            PACKAGE_DIR / "config.py",
            PACKAGE_DIR / "specs.py",
            PACKAGE_DIR / "modeling.py",
        ]
    )


def _validate_source_paths(config: Path | None) -> list[Path]:
    return _existing_paths(
        [
            config,
            PACKAGE_DIR / "cli.py",
            PACKAGE_DIR / "config.py",
            PACKAGE_DIR / "modeling.py",
            PACKAGE_DIR / "specs.py",
            PACKAGE_DIR / "patching.py",
        ]
    )


def _worldline_compare_source_paths(config: Path | None) -> list[Path]:
    return _existing_paths(
        [
            config,
            PACKAGE_DIR / "cli.py",
            PACKAGE_DIR / "worldline.py",
            PACKAGE_DIR / "modeling.py",
            PACKAGE_DIR / "patching.py",
            PACKAGE_DIR / "specs.py",
        ]
    )


def _run_source_paths(config: Path | None, cfg: RunConfig, mode: str) -> list[Path]:
    paths: list[Path | None] = [
        config,
        PACKAGE_DIR / "cli.py",
        PACKAGE_DIR / "config.py",
        PACKAGE_DIR / "runner.py",
        PACKAGE_DIR / "specs.py",
        PACKAGE_DIR / "metrics.py",
        PACKAGE_DIR / "patching.py",
        PACKAGE_DIR / "hooks.py",
        PACKAGE_DIR / "reporting.py",
        PACKAGE_DIR / "modeling.py",
    ]
    if cfg.sweep.run_worldline_suite or cfg.sweep.run_worldline_audit:
        paths.append(PACKAGE_DIR / "worldline.py")
    if mode in {"frontier", "all"} or cfg.frontier.enabled:
        paths.append(PACKAGE_DIR / "frontier.py")
    if mode in {"milestone", "all"} or cfg.milestone.enabled:
        paths.append(PACKAGE_DIR / "milestone.py")
    return _existing_paths(paths)


def _existing_paths(paths: Sequence[Path | None]) -> list[Path]:
    seen: set[Path] = set()
    out: list[Path] = []
    for path in paths:
        if path is None:
            continue
        resolved = path.resolve()
        if resolved in seen or not resolved.exists():
            continue
        seen.add(resolved)
        out.append(resolved)
    return out


def _dump_source_bundle(paths: Sequence[Path], *, title: str, out_file: Path | None = None) -> None:
    lines = [
        "=" * 80,
        f"SOURCE DUMP: {title}",
        "=" * 80,
    ]
    for path in paths:
        lines.append(f"\n--- BEGIN {path} ---")
        text = path.read_text(encoding="utf-8")
        lines.append(text if text.endswith("\n") else text + "\n")
        lines.append(f"--- END {path} ---")
    lines.append("\n" + "=" * 80)
    lines.append("END SOURCE DUMP")
    lines.append("=" * 80 + "\n")
    
    content = "\n".join(lines)
    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(content, encoding="utf-8")
    else:
        print(content, end="")
