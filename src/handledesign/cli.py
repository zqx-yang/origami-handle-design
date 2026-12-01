"""Command-line interface:  handledesign design ... | handledesign qc ..."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import List, Optional

import pandas as pd

from . import __version__, io
from .designer import Designer
from .params import FORBID_PRESETS, ExtSpec, Params
from .report import collect, summary_lines
from .scaffold import read_fasta
from .seqtools import clean
from .thermo import Conditions


def _add_common(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("conditions / thermodynamics")
    g.add_argument("--backend", default="auto", choices=["auto", "primer3", "vienna", "nupack", "nn"],
                   help="thermodynamic back-end (default: auto = primer3 > ViennaRNA > pure-python nn)")
    g.add_argument("--temp", type=float, default=25.0, help="temperature for dG calculations, deg C (25)")
    g.add_argument("--na", type=float, default=50.0, help="monovalent cations, mM (50)")
    g.add_argument("--mg", type=float, default=12.5, help="Mg2+, mM (12.5)")
    g.add_argument("--strand-conc", type=float, default=1000.0, help="total strand concentration for Tm, nM (1000)")

    g = ap.add_argument_group("single-sequence constraints")
    g.add_argument("--alphabet", default="ACGT", help="allowed bases, e.g. ACT for a 3-letter code")
    g.add_argument("--gc-min", type=float, default=None)
    g.add_argument("--gc-max", type=float, default=None)
    g.add_argument("--gc-target", type=float, default=None, help="target GC fraction (use with --gc-tol)")
    g.add_argument("--gc-tol", type=float, default=None)
    g.add_argument("--max-homopolymer", type=int, default=None)
    g.add_argument("--min-base-fraction", type=float, default=None)
    g.add_argument("--max-base-fraction", type=float, default=None)
    g.add_argument("--forbid", nargs="*", default=[], metavar="MOTIF",
                   help="forbidden motifs (both strands), e.g. GAATTC")
    g.add_argument("--forbid-preset", nargs="*", default=[], choices=sorted(FORBID_PRESETS),
                   help="preset motif lists: " + ", ".join(f"{k} ({len(v)})" for k, v in FORBID_PRESETS.items()))
    g.add_argument("--max-hairpin-stem", type=int, default=None)
    g.add_argument("--max-self-comp-run", type=int, default=None)
    g.add_argument("--hairpin-dg-min", type=float, default=None, help="kcal/mol, default -2.0 (primer3 scale)")
    g.add_argument("--homodimer-dg-min", type=float, default=None, help="kcal/mol, default -8.0")
    g.add_argument("--full-hairpin-ddg-min", type=float, default=None,
                   help="max extra hairpin stability the extension may add to the handle, kcal/mol (default -2.0)")
    g.add_argument("--tm-target", type=float, default=None, help="target Tm (deg C) of extension:anti-handle")
    g.add_argument("--tm-tol", type=float, default=None)

    g = ap.add_argument_group("cross-talk constraints")
    g.add_argument("--max-ext-complement-run", type=int, default=None)
    g.add_argument("--max-ext-shared-run", type=int, default=None)
    g.add_argument("--min-hamming", type=int, default=None)
    g.add_argument("--pair-dg-min", type=float, default=None, help="hard cap on any extension-extension interaction")
    g.add_argument("--check-handles", choices=["all", "selected", "none"], default=None)
    g.add_argument("--max-handle-complement-run", type=int, default=None)
    g.add_argument("--max-handle-shared-run", type=int, default=None)
    g.add_argument("--handle-dg-min", type=float, default=None)
    g.add_argument("--existing", default=None, metavar="FILE",
                   help="file with sequences already in use (one per line) to stay orthogonal to")

    g = ap.add_argument_group("scaffold screening")
    g.add_argument("--scaffold", default=None, metavar="FASTA", help="scaffold sequence(s), e.g. M13mp18")
    g.add_argument("--scaffold-linear", action="store_true", help="treat scaffold as linear (default circular)")
    g.add_argument("--scaffold-max-run", type=int, default=None)
    g.add_argument("--scaffold-dg-min", type=float, default=None)
    g.add_argument("--no-scaffold-dg", action="store_true", help="screen by exact runs only")

    g = ap.add_argument_group("general")
    g.add_argument("--seed", type=int, default=0, help="random seed (results are identical for any --jobs)")
    g.add_argument("--jobs", type=int, default=1, help="worker processes (default 1)")
    g.add_argument("--quiet", action="store_true")
    g.add_argument("--version", action="version", version=f"handledesign {__version__}")


def _params(a: argparse.Namespace) -> Params:
    forbid = [clean(m) for m in a.forbid]
    for pr in a.forbid_preset:
        forbid.extend(FORBID_PRESETS[pr])
    d = dict(alphabet=clean(a.alphabet), gc_min=a.gc_min, gc_max=a.gc_max, gc_target=a.gc_target, gc_tol=a.gc_tol,
             max_homopolymer=a.max_homopolymer, min_base_fraction=a.min_base_fraction,
             max_base_fraction=a.max_base_fraction, max_hairpin_stem=a.max_hairpin_stem,
             max_self_comp_run=a.max_self_comp_run, hairpin_dg_min=a.hairpin_dg_min,
             homodimer_dg_min=a.homodimer_dg_min, full_hairpin_ddg_min=a.full_hairpin_ddg_min,
             tm_target=a.tm_target, tm_tol=a.tm_tol, max_ext_complement_run=a.max_ext_complement_run,
             max_ext_shared_run=a.max_ext_shared_run, min_hamming=a.min_hamming, pair_dg_min=a.pair_dg_min,
             check_handles=a.check_handles, max_handle_complement_run=a.max_handle_complement_run,
             max_handle_shared_run=a.max_handle_shared_run, handle_dg_min=a.handle_dg_min,
             scaffold_max_run=a.scaffold_max_run, scaffold_dg_min=a.scaffold_dg_min,
             optimize_rounds=getattr(a, "optimize_rounds", None), pool_eval=getattr(a, "pool_eval", None))
    p = Params().merged(**{k: v for k, v in d.items() if v is not None})
    p.forbid = tuple(dict.fromkeys(forbid))
    if a.no_scaffold_dg:
        p.scaffold_dg_min = None
    if set(p.alphabet) - set("ACGT") or not p.alphabet:
        raise SystemExit("--alphabet must be a non-empty subset of ACGT")
    return p


def _cond(a) -> Conditions:
    return Conditions(temp_c=a.temp, mv_mM=a.na, dv_mM=a.mg, strand_nM=a.strand_conc)


def _logger(a):
    return (lambda m: None) if a.quiet else (lambda m: print(m, file=sys.stderr, flush=True))


def _run(a, specs: List[ExtSpec], seqs, df_labels, p: Params) -> int:
    log = _logger(a)
    scaffold = read_fasta(a.scaffold) if a.scaffold else None
    existing = io.read_sequence_list(a.existing) if a.existing else []
    selected = [s.name for s in specs]
    d = Designer(specs, seqs, selected, p, backend=a.backend, cond=_cond(a), scaffold=scaffold,
                 scaffold_circular=not a.scaffold_linear, existing=existing, seed=a.seed, jobs=a.jobs, log=log)
    log(f"back-end: {d.backend.name}; {len(specs)} extension(s); {len(seqs)} handle(s) in table; jobs={a.jobs}; seed={a.seed}")
    log(f"run limits (auto-scaled unless set): extension-extension identical<={d.p.max_ext_shared_run} / "
        f"complementary<={d.p.max_ext_complement_run} nt; extension-handle identical<={d.p.max_handle_shared_run} / "
        f"complementary<={d.p.max_handle_complement_run} nt")
    res = d.run()
    df = collect(d, res)
    io.write_table(df, a.output)
    if getattr(a, "matrix_out", None) and len(res.labels):
        pd.DataFrame(res.matrix, index=res.labels, columns=res.labels).round(2).to_csv(a.matrix_out)
    for line in summary_lines(df, res):
        print(line)
    print(f"wrote {len(df)} row(s) to {a.output}")
    failed = int((df["status"] == "FAILED").sum()) if "status" in df else 0
    return 2 if failed else 0


def cmd_design(a) -> int:
    df = io.read_table(a.input)
    seqs, labels, warns = io.load_handles(df, a.column, a.name_column)
    for w in warns:
        print("warning:", w, file=sys.stderr)
    if a.spec:
        specs = io.build_specs_from_file(a.spec, df, labels, seqs, a.name_column, a.row_base)
    else:
        if a.rows is None or a.directions is None or (a.lengths is None and a.templates is None):
            raise SystemExit("give --spec FILE, or --rows with --directions and --lengths (or --templates)")
        specs = io.build_specs_from_cli(df, labels, seqs, a.rows, a.directions, a.lengths, a.name_column,
                                        a.row_base, a.require, a.require_pos, a.templates)
    return _run(a, specs, seqs, labels, _params(a))


def cmd_qc(a) -> int:
    df = io.read_table(a.input)
    if a.column not in df.columns:
        raise SystemExit(f"column {a.column!r} not found; available: {list(df.columns)}")
    handles, labels, warns = {}, [], []
    if a.handle_column:
        handles, labels, warns = io.load_handles(df, a.handle_column, a.name_column)
    else:
        labels = [str(df[a.name_column].iloc[i]).strip() if a.name_column else f"row{i}" for i in range(len(df))]
    for w in warns:
        print("warning:", w, file=sys.stderr)
    specs = []
    for i in range(len(df)):
        e = clean(df[a.column].iloc[i])
        if not e:
            continue
        direction = io.parse_direction(df[a.direction_column].iloc[i]) if a.direction_column else a.direction
        specs.append(ExtSpec(index=len(specs), row=i, name=labels[i], handle=handles.get(labels[i], ""),
                             direction=direction, template=e))
        specs[-1].validate()
    io._check_unique(specs)
    p = _params(a)
    p.optimize_rounds = 0
    return _run(a, specs, handles, labels, p)


def main(argv: Optional[List[str]] = None) -> int:
    warnings.filterwarnings("ignore", message="primer3 cannot score")
    ap = argparse.ArgumentParser(prog="handledesign",
                                 description="Design and vet DNA-origami handle extensions.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("design", help="design extensions for selected handles",
                       formatter_class=argparse.RawDescriptionHelpFormatter,
                       epilog="example:\n  handledesign design staples.xlsx --column Handle --rows 5 8 13 "
                              "--directions 3 5 3 --lengths 20 20 25 --output designed.csv --jobs 4")
    d.add_argument("input", help="csv / tsv / xlsx table")
    d.add_argument("--column", required=True, help="column holding the handle sequences")
    d.add_argument("--name-column", default=None, help="column with row names (then --rows takes names)")
    d.add_argument("--rows", nargs="+", help="rows to extend (0-based table positions; see --row-base) or names")
    d.add_argument("--row-base", type=int, default=0, choices=[0, 1],
                   help="0: first data row is row 0 (default); 1: first data row is row 1")
    d.add_argument("--directions", nargs="+", help="3 or 5 per row (a single value applies to all)")
    d.add_argument("--lengths", nargs="+", type=int, help="extension length per row (single value = all)")
    d.add_argument("--templates", nargs="+", help="IUPAC template per row, e.g. TTATACNNNNNNNN ('-' = none)")
    d.add_argument("--require", nargs="+", help="motif that must be present in each extension ('-' = none)")
    d.add_argument("--require-pos", nargs="+",
                   help="where the motif goes: start|end|junction|distal|any|<offset> (default any)")
    d.add_argument("--spec", default=None, help="CSV with per-row specs/overrides instead of the lists above")
    d.add_argument("--output", required=True, help="output .csv or .xlsx")
    d.add_argument("--matrix-out", default=None, help="write the off-target dG matrix to this csv")
    d.add_argument("--optimize-rounds", type=int, default=None, help="min-max local-search rounds (default 200, 0 = off)")
    d.add_argument("--pool-eval", type=int, default=None, help="candidates scored thermodynamically per extension (8)")
    _add_common(d)
    d.set_defaults(func=cmd_design)

    q = sub.add_parser("qc", help="run the same QC on existing extension sequences (no design)")
    q.add_argument("input")
    q.add_argument("--column", required=True, help="column with the extension sequences")
    q.add_argument("--handle-column", default=None, help="optional column with the corresponding handles")
    q.add_argument("--name-column", default=None)
    q.add_argument("--direction", default="3", choices=["3", "5"])
    q.add_argument("--direction-column", default=None)
    q.add_argument("--output", required=True)
    q.add_argument("--matrix-out", default=None)
    _add_common(q)
    q.set_defaults(func=cmd_qc)

    a = ap.parse_args(argv)
    try:
        return a.func(a)
    except (ValueError, KeyError) as e:      # input problems -> a message, not a traceback
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
