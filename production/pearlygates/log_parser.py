"""Parser for the uploaded monolithic code/run log.

This is intentionally permissive: it extracts the benchmark tables and named modes from
`code.txt` without depending on the original prototype.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


MODE_RE = re.compile(r"^################################################################\n# pearlygates — mode=([^\n]+)\n################################################################\n", re.M)


@dataclass(frozen=True)
class ParsedBenchmarkRow:
    mode: str
    benchmark_id: str
    domain: str
    denoise_layer: int
    denoise_nt: float | None
    denoise_nm: float | None
    noise_layer: int
    noise_nt: float | None
    noise_nm: float | None
    gap: float
    flags: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def split_modes(text: str) -> dict[str, str]:
    matches = list(MODE_RE.finditer(text))
    out: dict[str, str] = {}
    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        out[match.group(1).strip()] = text[start:end]
    return out


def _num(s: str) -> float | None:
    return None if s.strip().lower() == "nan" else float(s)


def parse_benchmark_table(mode: str, text: str) -> list[ParsedBenchmarkRow]:
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.startswith("benchmark_id") and "dn_L" in line and "flg" in line:
            start = i + 2
            break
    if start is None:
        return []
    rows: list[ParsedBenchmarkRow] = []
    for line in lines[start:]:
        if not line.strip() or line.startswith("(") or line.startswith("Across eligible"):
            break
        m = re.match(
            r"^(?P<bid>\S+)\s+"
            r"(?P<domain>.+?)\s+"
            r"(?P<dnL>-?\d+)\s+"
            r"(?P<dnt>nan|-?\d+\.\d+)\s+"
            r"(?P<dnm>nan|-?\d+\.\d+)\s+"
            r"(?P<nzL>-?\d+)\s+"
            r"(?P<nnt>nan|-?\d+\.\d+)\s+"
            r"(?P<nnm>nan|-?\d+\.\d+)\s+"
            r"(?P<gap>[+-]?\d+\.\d+)\s+"
            r"(?P<flags>\S+)\s*$",
            line,
        )
        if not m:
            continue
        rows.append(
            ParsedBenchmarkRow(
                mode=mode,
                benchmark_id=m.group("bid"),
                domain=m.group("domain").strip(),
                denoise_layer=int(m.group("dnL")),
                denoise_nt=_num(m.group("dnt")),
                denoise_nm=_num(m.group("dnm")),
                noise_layer=int(m.group("nzL")),
                noise_nt=_num(m.group("nnt")),
                noise_nm=_num(m.group("nnm")),
                gap=float(m.group("gap")),
                flags=m.group("flags"),
            )
        )
    return rows


def parse_all_benchmark_tables(text: str) -> list[ParsedBenchmarkRow]:
    rows: list[ParsedBenchmarkRow] = []
    for mode, chunk in split_modes(text).items():
        rows.extend(parse_benchmark_table(mode, chunk))
    return rows


def read_parse(path: str | Path) -> list[ParsedBenchmarkRow]:
    return parse_all_benchmark_tables(Path(path).read_text(encoding="utf-8"))
