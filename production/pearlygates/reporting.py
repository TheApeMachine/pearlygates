"""Text, JSON, and CSV reporting helpers."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .metrics import BenchmarkOutcome, PatchResult


def finite_fmt(x: float, digits: int = 3) -> str:
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return f"{x:.{digits}f}"


def result_line(row: PatchResult) -> str:
    head = "" if row.head is None else f" H{row.head:02d}"
    return (
        f"L{row.layer:02d}{head} tgt={row.target_logit:.3f} margin={row.logit_margin:.3f} "
        f"nt={finite_fmt(row.normalized_effect)} nm={finite_fmt(row.normalized_margin_effect)}"
    )


def benchmark_flags(row: BenchmarkOutcome) -> str:
    flags = ""
    if row.inverted_gap:
        flags += "I"
    if row.thin_gap_warn:
        flags += "T"
    if row.denoise_nt_nm_conflict:
        flags += "d"
    if row.noise_nt_nm_conflict:
        flags += "m"
    return flags or "-"


def benchmark_table(rows: Sequence[BenchmarkOutcome]) -> str:
    header = (
        f"{'benchmark_id':<36} {'domain':<24} {'dn_L':>5} {'d_nt':>7} {'d_nm':>7} "
        f"{'nz_L':>5} {'n_nt':>7} {'n_nm':>7} {'gap':>8} {'flg':^7}"
    )
    out = [header, "-" * len(header)]
    for row in rows:
        out.append(
            f"{row.benchmark_id:<36} {row.domain:<24} {row.top_den_layer:5d} "
            f"{finite_fmt(row.top_den_norm):>7} {finite_fmt(row.top_den_norm_margin):>7} "
            f"{row.top_noise_layer:5d} {finite_fmt(row.top_noise_norm):>7} "
            f"{finite_fmt(row.top_noise_norm_margin):>7} {row.clean_tgt - row.corrupt_tgt:+8.2f} "
            f"{benchmark_flags(row):^7}"
        )
    return "\n".join(out)


def to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj):
        return to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def write_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(to_jsonable(obj), indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows_list = list(rows)
    if not rows_list:
        p.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for row in rows_list:
        for key in row:
            if key not in keys:
                keys.append(key)
    with p.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows_list)
