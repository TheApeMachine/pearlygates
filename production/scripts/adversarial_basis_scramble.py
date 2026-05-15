"""Run adversarial residual-basis scrambling controls for the paper."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from pearlygates.config import RunConfig
from pearlygates.frontier import contrast_basis_rows, make_subspace_residual_hook, random_row_orthonormal_basis
from pearlygates.hooks import last_pos_full_patch
from pearlygates.modeling import load_hooked_transformer
from pearlygates.patching import patch_metrics, run_clean_corrupt
from pearlygates.specs import AUTO_STRESS_PAIRS, BENCHMARK_SUITE, PROMPT_VARIANTS, BenchmarkSpec, by_id


@dataclass(frozen=True)
class BasisSummary:
    rank: int
    basis: str
    trials: int
    full_nt: float
    full_nm: float
    nt_mean: float
    nt_sd: float
    nm_mean: float
    nm_sd: float
    transfer_nt_mean: float
    transfer_nm_mean: float
    p_nt_ge_matched: float
    p_nm_ge_matched: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "basis": self.basis,
            "trials": self.trials,
            "full_nt": self.full_nt,
            "full_nm": self.full_nm,
            "nt_mean": self.nt_mean,
            "nt_sd": self.nt_sd,
            "nm_mean": self.nm_mean,
            "nm_sd": self.nm_sd,
            "transfer_nt_mean": self.transfer_nt_mean,
            "transfer_nm_mean": self.transfer_nm_mean,
            "p_nt_ge_matched": self.p_nt_ge_matched,
            "p_nm_ge_matched": self.p_nm_ge_matched,
        }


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


def fmt_pm(mean: Any, sd: Any, digits: int = 3) -> str:
    mean_f = finite_float(mean)
    sd_f = finite_float(sd)
    if math.isnan(mean_f):
        return "--"
    if math.isnan(sd_f) or sd_f <= 0.0:
        return fmt(mean_f, digits)
    return f"{mean_f:.{digits}f} $\\pm$ {sd_f:.{digits}f}"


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


def primary_spec_for_run(run_json: dict[str, Any], fallback: str) -> BenchmarkSpec:
    primary_id = str(run_json.get("primary_spec_id") or fallback)
    return by_id(BENCHMARK_SUITE, primary_id)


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


def final_residual_vector(model: Any, prompt: str, layer: int) -> torch.Tensor:
    hook_name = f"blocks.{layer}.hook_resid_post"
    _, cache = model.run_with_cache(prompt)
    return cache[hook_name][:, -1, :].detach().reshape(-1).float().cpu()


def derangement(n: int, generator: torch.Generator) -> list[int]:
    if n < 2:
        raise ValueError("need at least two items for derangement")
    for _ in range(10_000):
        perm = torch.randperm(n, generator=generator).tolist()
        if all(i != int(j) for i, j in enumerate(perm)):
            return [int(j) for j in perm]
    return [(i + 1) % n for i in range(n)]


def basis_from_scrambled_marginals(
    clean_vectors: Sequence[torch.Tensor],
    corrupt_vectors: Sequence[torch.Tensor],
    matched_norms: Sequence[float],
    *,
    rank: int,
    generator: torch.Generator,
) -> torch.Tensor:
    perm = derangement(len(clean_vectors), generator)
    deltas: list[torch.Tensor] = []
    for i, j in enumerate(perm):
        delta = clean_vectors[i] - corrupt_vectors[j]
        norm = float(torch.norm(delta).item())
        if norm > 1e-9:
            delta = delta * (float(matched_norms[i]) / norm)
        deltas.append(delta)
    return contrast_basis_rows(deltas, rank=rank)


def readout_margin_basis(model: Any, target_token: str, distractor_token: str, *, rank: int, seed: int) -> torch.Tensor:
    if not hasattr(model, "W_U"):
        raise RuntimeError("model does not expose W_U for readout basis")
    target_id = model.to_single_token(target_token)
    distractor_id = model.to_single_token(distractor_token)
    base = (model.W_U[:, target_id] - model.W_U[:, distractor_id]).detach().float().cpu()
    base = base / torch.clamp(torch.norm(base), min=1e-9)
    if rank <= 1:
        return base.reshape(1, -1)
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    random_rows = torch.randn(max(1, rank - 1), int(base.numel()), generator=gen, dtype=torch.float32)
    random_rows = random_rows - (random_rows @ base).reshape(-1, 1) * base.reshape(1, -1)
    q, _ = torch.linalg.qr(random_rows.T, mode="reduced")
    rows = torch.cat([base.reshape(1, -1), q.T[: rank - 1]], dim=0)
    return rows / torch.clamp(torch.norm(rows, dim=1, keepdim=True), min=1e-9)


def evaluate_q(
    model: Any,
    *,
    corrupt_prompt: str,
    clean_cache: Any,
    baseline: Any,
    target_token: str,
    distractor_token: str,
    focal_layer: int,
    q_rows: torch.Tensor,
) -> tuple[float, float]:
    hook_name = f"blocks.{focal_layer}.hook_resid_post"
    logits = model.run_with_hooks(
        corrupt_prompt,
        fwd_hooks=[(hook_name, make_subspace_residual_hook(clean_cache, q_rows))],
    )
    _, _, _, nt, nm = patch_metrics(
        model,
        logits,
        model.to_single_token(target_token),
        model.to_single_token(distractor_token),
        baseline,
        direction="denoise",
    )
    return nt, nm


def finite_mean(values: Sequence[float]) -> float:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    return statistics.mean(finite) if finite else float("nan")


def finite_sd(values: Sequence[float]) -> float:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    return statistics.stdev(finite) if len(finite) > 1 else 0.0


def empirical_p_ge(values: Sequence[float], observed: float) -> float:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite or not math.isfinite(float(observed)):
        return float("nan")
    return (1.0 + sum(1 for value in finite if value >= float(observed))) / (1.0 + len(finite))


def summarize(
    *,
    rank: int,
    basis: str,
    nt_values: Sequence[float],
    nm_values: Sequence[float],
    full_nt: float,
    full_nm: float,
    matched_nt: float,
    matched_nm: float,
) -> BasisSummary:
    nt_mean = finite_mean(nt_values)
    nm_mean = finite_mean(nm_values)
    return BasisSummary(
        rank=rank,
        basis=basis,
        trials=len(nt_values),
        full_nt=full_nt,
        full_nm=full_nm,
        nt_mean=nt_mean,
        nt_sd=finite_sd(nt_values),
        nm_mean=nm_mean,
        nm_sd=finite_sd(nm_values),
        transfer_nt_mean=nt_mean / full_nt if math.isfinite(full_nt) and abs(full_nt) > 1e-9 else float("nan"),
        transfer_nm_mean=nm_mean / full_nm if math.isfinite(full_nm) and abs(full_nm) > 1e-9 else float("nan"),
        p_nt_ge_matched=empirical_p_ge(nt_values, matched_nt),
        p_nm_ge_matched=empirical_p_ge(nm_values, matched_nm),
    )


def run_experiment(
    *,
    run_dir: Path,
    ranks: Sequence[int],
    trials: int,
    seed: int,
) -> list[BasisSummary]:
    run_json = read_json(run_dir / "run.json")
    cfg = RunConfig.from_mapping(run_json.get("config") or {})
    spec = primary_spec_for_run(run_json, cfg.sweep.primary_spec_id)
    focal_layer = focal_layer_for_run(run_dir, run_json)
    print(f"Loading {cfg.model.name} for adversarial scrambling at L{focal_layer} on {spec.id}...")
    model = load_hooked_transformer(cfg.model)
    fit_pairs = [
        pair
        for pair in rank_fit_pairs()
        if pair != (spec.clean_prompt, spec.corrupt_prompt)
    ]
    with torch.inference_mode():
        baseline, clean_cache, _corrupt_cache, _clean_logits, _corrupt_logits = run_clean_corrupt(
            model,
            spec.clean_prompt,
            spec.corrupt_prompt,
            spec.target_token,
            spec.distractor_token,
            cache_corrupt=False,
        )
        hook_name = f"blocks.{focal_layer}.hook_resid_post"
        logits_full = model.run_with_hooks(
            spec.corrupt_prompt,
            fwd_hooks=[(hook_name, last_pos_full_patch(clean_cache))],
        )
        _, _, _, full_nt, full_nm = patch_metrics(
            model,
            logits_full,
            model.to_single_token(spec.target_token),
            model.to_single_token(spec.distractor_token),
            baseline,
            direction="denoise",
        )
        clean_vectors = [final_residual_vector(model, clean, focal_layer) for clean, _ in fit_pairs]
        corrupt_vectors = [final_residual_vector(model, corrupt, focal_layer) for _, corrupt in fit_pairs]
        matched_deltas = [clean - corrupt for clean, corrupt in zip(clean_vectors, corrupt_vectors, strict=True)]
        matched_norms = [float(torch.norm(delta).item()) for delta in matched_deltas]

        rows: list[BasisSummary] = []
        for rank in ranks:
            rr = max(1, min(int(rank), len(matched_deltas), int(model.cfg.d_model)))
            matched_q = contrast_basis_rows(matched_deltas, rank=rr)
            matched_nt, matched_nm = evaluate_q(
                model,
                corrupt_prompt=spec.corrupt_prompt,
                clean_cache=clean_cache,
                baseline=baseline,
                target_token=spec.target_token,
                distractor_token=spec.distractor_token,
                focal_layer=focal_layer,
                q_rows=matched_q,
            )
            rows.append(
                summarize(
                    rank=rr,
                    basis="matched heldout",
                    nt_values=[matched_nt],
                    nm_values=[matched_nm],
                    full_nt=full_nt,
                    full_nm=full_nm,
                    matched_nt=matched_nt,
                    matched_nm=matched_nm,
                )
            )

            scrambled_nt: list[float] = []
            scrambled_nm: list[float] = []
            random_nt: list[float] = []
            random_nm: list[float] = []
            for i in range(max(0, int(trials))):
                gen = torch.Generator()
                gen.manual_seed(int(seed) + 1009 * rr + i)
                scrambled_q = basis_from_scrambled_marginals(
                    clean_vectors,
                    corrupt_vectors,
                    matched_norms,
                    rank=rr,
                    generator=gen,
                )
                nt_s, nm_s = evaluate_q(
                    model,
                    corrupt_prompt=spec.corrupt_prompt,
                    clean_cache=clean_cache,
                    baseline=baseline,
                    target_token=spec.target_token,
                    distractor_token=spec.distractor_token,
                    focal_layer=focal_layer,
                    q_rows=scrambled_q,
                )
                scrambled_nt.append(nt_s)
                scrambled_nm.append(nm_s)
                random_q = random_row_orthonormal_basis(dim=int(model.cfg.d_model), rank=rr, generator=gen)
                nt_r, nm_r = evaluate_q(
                    model,
                    corrupt_prompt=spec.corrupt_prompt,
                    clean_cache=clean_cache,
                    baseline=baseline,
                    target_token=spec.target_token,
                    distractor_token=spec.distractor_token,
                    focal_layer=focal_layer,
                    q_rows=random_q,
                )
                random_nt.append(nt_r)
                random_nm.append(nm_r)
            rows.append(
                summarize(
                    rank=rr,
                    basis="marginal scramble",
                    nt_values=scrambled_nt,
                    nm_values=scrambled_nm,
                    full_nt=full_nt,
                    full_nm=full_nm,
                    matched_nt=matched_nt,
                    matched_nm=matched_nm,
                )
            )
            rows.append(
                summarize(
                    rank=rr,
                    basis="random orthonormal",
                    nt_values=random_nt,
                    nm_values=random_nm,
                    full_nt=full_nt,
                    full_nm=full_nm,
                    matched_nt=matched_nt,
                    matched_nm=matched_nm,
                )
            )
            try:
                readout_q = readout_margin_basis(model, spec.target_token, spec.distractor_token, rank=rr, seed=seed + rr)
                readout_nt, readout_nm = evaluate_q(
                    model,
                    corrupt_prompt=spec.corrupt_prompt,
                    clean_cache=clean_cache,
                    baseline=baseline,
                    target_token=spec.target_token,
                    distractor_token=spec.distractor_token,
                    focal_layer=focal_layer,
                    q_rows=readout_q,
                )
                rows.append(
                    summarize(
                        rank=rr,
                        basis="readout margin",
                        nt_values=[readout_nt],
                        nm_values=[readout_nm],
                        full_nt=full_nt,
                        full_nm=full_nm,
                        matched_nt=matched_nt,
                        matched_nm=matched_nm,
                    )
                )
            except RuntimeError:
                pass
    del model
    gc.collect()
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return rows


def write_csv(path: Path, rows: Sequence[BasisSummary]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].to_dict()) if rows else ["rank", "basis"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_dict())


def write_table(path: Path, rows: Sequence[BasisSummary]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\small",
        "\\caption{Adversarial basis-scrambling controls. The matched basis is fit after holding out the evaluated surface. The marginal-scramble control deranges clean/corrupt pairings while preserving prompt marginals and rescaling each scrambled delta to the matched-delta norm before fitting the same-rank SVD basis.}",
        "\\label{tab:adversarial-scramble}",
        "\\begin{adjustbox}{max width=\\linewidth}",
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        "Rank & Basis & Trials & nt & nm & Transfer nt & $p_{nt}\\geq$ matched \\\\",
        "\\midrule",
    ]
    for row in rows:
        p_cell = fmt(row.p_nt_ge_matched) if row.trials > 1 else "--"
        lines.append(
            " & ".join(
                [
                    str(row.rank),
                    escape_tex(row.basis),
                    str(row.trials),
                    fmt_pm(row.nt_mean, row.nt_sd),
                    fmt_pm(row.nm_mean, row.nm_sd),
                    fmt(row.transfer_nt_mean),
                    p_cell,
                ]
            )
            + " \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", nargs="?", type=Path, default=Path("runs/frontier"))
    parser.add_argument("--out-dir", type=Path, default=Path("paper/tables"))
    parser.add_argument("--csv-out", type=Path, default=None)
    parser.add_argument("--ranks", nargs="+", type=int, default=[1, 8])
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = run_experiment(run_dir=args.run_dir, ranks=args.ranks, trials=args.trials, seed=args.seed)
    csv_out = args.csv_out or (args.run_dir / "frontier_adversarial_scramble.csv")
    write_csv(csv_out, rows)
    write_table(args.out_dir / "tab_adversarial_scramble.tex", rows)
    print(f"Wrote adversarial-scramble CSV to {csv_out}")
    print(f"Wrote adversarial-scramble table to {args.out_dir / 'tab_adversarial_scramble.tex'}")


if __name__ == "__main__":
    main()
