"""Reading tables, building extension specs, writing results."""

from __future__ import annotations

import csv
import sys
from dataclasses import fields
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from .params import ExtSpec, Params
from .seqtools import DNA, clean


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suf = path.suffix.lower()
    if suf in (".csv",):
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    if suf in (".tsv", ".txt"):
        return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if suf in (".xlsx", ".xlsm", ".xls"):
        try:
            return pd.read_excel(path, dtype=str, keep_default_na=False)
        except ImportError as e:
            raise SystemExit(f"reading Excel needs openpyxl: pip install openpyxl ({e})")
    raise SystemExit(f"unsupported input type {suf!r}; use csv, tsv or xlsx")


def write_table(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        df.to_excel(path, index=False)
    else:
        df.to_csv(path, index=False)


def load_handles(df: pd.DataFrame, column: str, name_column: Optional[str] = None,
                 ) -> Tuple[Dict[str, str], List[str], List[str]]:
    """Return (label -> clean sequence for every valid row, label per row position, warnings).

    Blank cells are skipped silently and cells with non-ACGT characters are skipped with a
    warning - they only become an error if you actually select that row."""
    if column not in df.columns:
        raise SystemExit(f"column {column!r} not found; available: {list(df.columns)}")
    if name_column and name_column not in df.columns:
        raise SystemExit(f"name column {name_column!r} not found; available: {list(df.columns)}")
    seqs: Dict[str, str] = {}
    labels: List[str] = []
    warns: List[str] = []
    used = set()
    for pos, raw in enumerate(df[column].tolist()):
        base = str(df[name_column].iloc[pos]).strip() if name_column else f"row{pos}"
        label = base or f"row{pos}"
        if label in used:
            label = f"{label}#{pos}"
        used.add(label)
        labels.append(label)
        s = clean(raw)
        if not s:
            continue
        bad = sorted(set(s) - set(DNA))
        if bad:
            warns.append(f"row {pos} ({label}): invalid character(s) {bad} - row ignored")
            continue
        seqs[label] = s
    return seqs, labels, warns


def parse_direction(tok: str) -> str:
    t = str(tok).strip().replace("'", "").replace("’", "").replace("p", "").replace("P", "")
    if t not in ("3", "5"):
        raise SystemExit(f"direction must be 3 or 5 (optionally 3'/5'), got {tok!r}")
    return t


def _broadcast(vals: Optional[Sequence], n: int, what: str):
    if vals is None:
        return [None] * n
    vals = list(vals)
    if len(vals) == 1 and n > 1:
        return vals * n
    if len(vals) != n:
        raise SystemExit(f"--{what} has {len(vals)} value(s) but {n} row(s) were requested "
                         "(give one value per row, or a single value to use for all rows)")
    return vals


def _none(tok):
    return None if tok is None or str(tok).strip() in ("", "-", "none", "None", ".") else str(tok).strip()


def _coerce(name: str, val: str):
    ftypes = {f.name: str(f.type) for f in fields(Params)}
    t = ftypes[name]
    if name == "forbid":
        return tuple(x for x in clean(val.replace(";", ",").replace(",", " ")).split() if x) if False else \
            tuple(x.strip().upper() for x in val.replace(";", ",").split(",") if x.strip())
    if "int" in t and "float" not in t:
        return int(float(val))
    if "float" in t:
        return float(val)
    return val


def build_specs_from_cli(df: pd.DataFrame, labels: List[str], seqs: Dict[str, str], rows: Sequence[str],
                         directions: Sequence[str], lengths: Optional[Sequence[int]],
                         name_column: Optional[str], row_base: int,
                         require: Optional[Sequence[str]] = None, require_pos: Optional[Sequence[str]] = None,
                         templates: Optional[Sequence[str]] = None) -> List[ExtSpec]:
    n = len(rows)
    if len(directions) == 0:
        raise SystemExit("--directions is required")
    directions = _broadcast(directions, n, "directions")
    lengths = _broadcast(lengths, n, "lengths")
    require = _broadcast(require, n, "require")
    require_pos = _broadcast(require_pos, n, "require-pos")
    templates = _broadcast(templates, n, "templates")
    specs = []
    for k, tok in enumerate(rows):
        pos = _resolve_row(tok, df, labels, name_column, row_base)
        label = labels[pos]
        if label not in seqs:
            raise SystemExit(f"selected row {tok!r} (table position {pos}) has an empty or invalid handle sequence")
        tpl = _none(templates[k])
        L = lengths[k]
        if tpl is None and L is None:
            raise SystemExit(f"row {tok!r}: need a length (--lengths) or a template")
        sp = ExtSpec(index=k, row=pos, name=label, handle=seqs[label], direction=parse_direction(directions[k]),
                     length=int(L) if L is not None else 0, template=tpl, require=_none(require[k]),
                     require_pos=_none(require_pos[k]) or "any")
        sp.validate()
        specs.append(sp)
    _check_unique(specs)
    return specs


def _resolve_row(tok: str, df: pd.DataFrame, labels: List[str], name_column: Optional[str], row_base: int) -> int:
    if name_column:
        try:
            return labels.index(str(tok))
        except ValueError:
            raise SystemExit(f"no row named {tok!r} in column {name_column!r}")
    try:
        pos = int(tok) - row_base
    except ValueError:
        raise SystemExit(f"row {tok!r} is not an integer (use --name-column to select rows by name)")
    if not (0 <= pos < len(df)):
        raise SystemExit(f"row {tok} out of range (table has {len(df)} data rows; row base is {row_base})")
    return pos


def _check_unique(specs: List[ExtSpec]) -> None:
    seen = {}
    for s in specs:
        if s.name in seen:
            # same handle extended twice: keep both but make labels unique
            seen[s.name] += 1
            s.name = f"{s.name}.{seen[s.name]}"
            print(f"warning: row {s.row} selected more than once; second extension labelled {s.name}", file=sys.stderr)
        else:
            seen[s.name] = 1


def build_specs_from_file(path: str, df: pd.DataFrame, labels: List[str], seqs: Dict[str, str],
                          name_column: Optional[str], row_base: int) -> List[ExtSpec]:
    """Spec CSV: columns ``row`` (index or name), ``direction``, ``length`` and optionally
    ``template``, ``require``, ``require_pos`` plus any design-parameter name
    (gc_min, gc_max, tm_target, tm_tol, alphabet, max_homopolymer, ...)."""
    spec_df = pd.read_csv(path, dtype=str, keep_default_na=False)
    need = {"row", "direction"}
    if not need <= set(spec_df.columns):
        raise SystemExit(f"spec file needs columns {sorted(need)} (+ length or template); has {list(spec_df.columns)}")
    pnames = {f.name for f in fields(Params)}
    unknown = [c for c in spec_df.columns if c not in pnames | {"row", "direction", "length", "template",
                                                                 "require", "require_pos"}]
    if unknown:
        raise SystemExit(f"unknown column(s) in spec file: {unknown}")
    specs = []
    for k, r in spec_df.iterrows():
        pos = _resolve_row(r["row"], df, labels, name_column, row_base)
        label = labels[pos]
        if label not in seqs:
            raise SystemExit(f"spec line {k + 2}: row {r['row']!r} has an empty or invalid handle")
        over = {c: _coerce(c, r[c]) for c in spec_df.columns if c in pnames and str(r[c]).strip() != ""}
        L = str(r.get("length", "")).strip()
        sp = ExtSpec(index=k, row=pos, name=label, handle=seqs[label], direction=parse_direction(r["direction"]),
                     length=int(float(L)) if L else 0, template=_none(r.get("template")),
                     require=_none(r.get("require")), require_pos=_none(r.get("require_pos")) or "any",
                     overrides=over)
        sp.validate()
        specs.append(sp)
    _check_unique(specs)
    return specs


def read_sequence_list(path: str) -> List[str]:
    """One sequence per line (or a one-column csv); blank lines and # comments ignored."""
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#")[0].strip().split(",")[0].strip()
        if line:
            s = clean(line)
            bad = set(s) - set(DNA)
            if bad:
                raise SystemExit(f"{path}: invalid DNA {line!r}")
            out.append(s)
    return out
