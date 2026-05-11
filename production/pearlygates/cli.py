"""Command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .config import RunConfig
from .modeling import load_hooked_transformer, preferred_device, resolve_device, resolve_dtype
from .patching import final_residual_layer_idx, top_k_scores
from .reporting import benchmark_table, result_line
from .runner import PearlyGatesRunner
from .specs import BENCHMARK_SUITE, CANONICAL_FRANCE, PROMPT_VARIANTS

app = typer.Typer(help="PearlyGates activation-patching harness")
console = Console()


@app.command()
def inspect(config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML run config")) -> None:
    """Print the resolved config and benchmark inventory without loading a model."""
    cfg = RunConfig.load(config)
    table = Table(title="PearlyGates inspection")
    table.add_column("section")
    table.add_column("value")
    table.add_row("model", cfg.model.name)
    table.add_row("device", f"{cfg.model.device} → {resolve_device(cfg.model.device)}")
    table.add_row("dtype", str(resolve_dtype(cfg.model.dtype, resolve_device(cfg.model.device))))
    table.add_row("output_dir", cfg.output_dir)
    table.add_row("benchmarks", str(len(BENCHMARK_SUITE)))
    table.add_row("falsification surfaces", str(len(PROMPT_VARIANTS)))
    table.add_row("canonical", CANONICAL_FRANCE.id)
    console.print(table)


@app.command()
def run(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML run config"),
    mode: str = typer.Option("baseline", "--mode", "-m", help="baseline, frontier, milestone, or all"),
) -> None:
    """Run the configured activation-patching experiment."""
    cfg = RunConfig.load(config)
    console.print(f"Loading {cfg.model.name!r} on {resolve_device(cfg.model.device)} ({preferred_device()} available).")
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
    if result.primary is not None:
        primary = result.primary
        console.print("\n[bold]Primary France deep-dive[/bold]")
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
        console.print("\n[bold]Frontier subspace[/bold]")
        console.print(result.frontier_subspace)
    if result.frozen_attention:
        console.print("\n[bold]Frozen attention[/bold]")
        console.print(result.frozen_attention)
    if result.saelens_transfer:
        console.print("\n[bold]SAELens[/bold]")
        console.print(result.saelens_transfer)


@app.command("validate-tokens")
def validate_tokens(config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML run config")) -> None:
    """Load the model and report prompt tokenization compatibility."""
    cfg = RunConfig.load(config)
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
