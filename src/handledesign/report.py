"""Per-extension QC table (used by both ``design`` and ``qc``)."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import qc
from .designer import Designer, DesignResult, _group, _p_for
from .params import ExtSpec, Params
from .seqtools import (
    base_fractions, find_motifs, gc_content, longest_homopolymer, min_hamming, revcomp,
    self_complement_run,
)


def collect(designer: Designer, res: DesignResult) -> pd.DataFrame:
    p = designer.p
    be = designer.backend
    scaf = designer.scaffold
    handles = designer.cfg["handles_all"] if p.check_handles != "selected" else designer.cfg["handles_sel"]
    done = [r for r in res.results if r.ext]
    seqs = [r.ext for r in done]
    labels = [designer.label(r.spec) for r in done]
    background = designer.existing
    all_seqs = seqs + [s for _, s in background]
    all_labels = labels + [l for l, _ in background]
    shared, comp, sp, cp = qc.longest_runs_vs_others(all_seqs)
    idx_of = {id(r): i for i, r in enumerate(done)}

    rows: List[dict] = []
    for r in res.results:
        s = r.spec
        sp_ = _p_for(s, p)
        base = dict(row=s.row, name=s.name, handle=s.handle, direction=f"{s.direction}'", status=r.status)
        if not r.ext:
            base.update(extension="", qc_pass=False, qc_notes=r.reject_summary or "not designed")
            rows.append(base)
            continue
        e = r.ext
        i = idx_of[id(r)]
        anti = revcomp(e)
        full = qc.full_sequence(s.handle, e, s.direction)
        fr = base_fractions(e)
        row = dict(base)
        row.update(
            extension=e, anti_handle=anti, full_sequence=full, length=len(e),
            gc=round(gc_content(e), 3), tm_C=round(be.tm(e), 1), target_dG=round(be.target_dg(e), 2),
            homopolymer=longest_homopolymer(e), junction_run=qc.junction_run(s.handle, e, s.direction),
            frac_A=round(fr["A"], 2), frac_C=round(fr["C"], 2), frac_G=round(fr["G"], 2), frac_T=round(fr["T"], 2),
            hairpin_stem=qc.hairpin_stem(e), self_comp_run=self_complement_run(e),
            hairpin_dG=round(be.hairpin(e), 2), hairpin_dG_anti=round(be.hairpin(anti), 2),
            homodimer_dG=round(be.homodimer(e), 2), homodimer_dG_anti=round(be.homodimer(anti), 2),
        )
        if s.handle:
            row["full_hairpin_ddG"] = round(be.hairpin(full) - be.hairpin(s.handle), 2)
        # extension vs extension
        row.update(
            max_shared_run_vs_ext=shared[i], shared_partner=all_labels[sp[i]] if sp[i] >= 0 else "",
            max_complement_run_vs_ext=comp[i], complement_partner=all_labels[cp[i]] if cp[i] >= 0 else "",
        )
        others = [(l, o) for j, (l, o) in enumerate(zip(all_labels, all_seqs)) if j != i]
        if others:
            row["min_hamming_vs_ext"] = min(min(min_hamming(e, o), min_hamming(e, revcomp(o))) for _, o in others)
        # thermodynamic worst pair (shared-motif pairs excluded; they are expected to interact)
        grp = _group(s)
        worst, who = qc.self_dg(e, be), "(self)"
        for (l, o) in others:
            og = next((x.spec for x in done if designer.label(x.spec) == l), None)
            if grp and og is not None and _group(og) == grp:
                continue
            d = qc.pair_dg(e, o, be)
            if d < worst:
                worst, who = d, l
        row.update(worst_pair_dG=round(worst, 2), worst_pair_partner=who,
                   selectivity_gap=round(worst - row["target_dG"], 2))
        # extension vs handles
        if handles:
            hs, hsp, hc, hcp = qc.runs_vs_background(e, handles)
            row.update(handle_shared_run=hs, handle_shared_partner=hsp, handle_complement_run=hc,
                       handle_complement_partner=hcp)
            if sp_.handle_dg_min is not None:
                row["worst_handle_dG"] = round(min(be.heterodimer(e, h) for h in handles.values()), 2)
        # scaffold
        if scaf is not None:
            run, dg, hit = scaf.screen(e, be)
            row.update(scaffold_longest_run=run, scaffold_worst_dG=round(dg, 2),
                       scaffold_mode=hit.mode if hit else "")
        if s.require:
            row["motif_present"] = s.require in e
        if p.forbid or sp_.forbid:
            row["forbidden_hits"] = ",".join(find_motifs(qc.junction_window(s.handle, e, s.direction, 12), sp_.forbid))
        notes = _final_notes(e, s, sp_, be, scaf, row, designer)
        row["qc_pass"] = not notes
        row["qc_notes"] = "; ".join(notes)
        rows.append(row)

    df = pd.DataFrame(rows)
    front = ["row", "name", "handle", "direction", "extension", "full_sequence", "anti_handle", "status",
             "qc_pass", "qc_notes"]
    cols = [c for c in front if c in df.columns] + [c for c in df.columns if c not in front]
    return df[cols]


def _final_notes(e: str, s: ExtSpec, p: Params, be, scaf, row: dict, designer: Designer) -> List[str]:
    notes: List[str] = []
    qc.check_basic(e, s, p, be, sink=notes)          # exhaustive: list every failed check, not just the first
    qc.check_thermo(e, s, p, be, scaf, sink=notes)
    if row.get("max_shared_run_vs_ext", 0) > p.max_ext_shared_run and not _shared_motif(row, s):
        notes.append(f"ext_shared({row['max_shared_run_vs_ext']}nt with {row['shared_partner']})")
    if row.get("max_complement_run_vs_ext", 0) > p.max_ext_complement_run and not _shared_motif(row, s):
        notes.append(f"ext_complement({row['max_complement_run_vs_ext']}nt with {row['complement_partner']})")
    if p.min_hamming and row.get("min_hamming_vs_ext", 99) < p.min_hamming:
        notes.append(f"hamming({row['min_hamming_vs_ext']})")
    if p.pair_dg_min is not None and row["worst_pair_dG"] < p.pair_dg_min:
        notes.append(f"pair_dg({row['worst_pair_dG']} vs {row['worst_pair_partner']})")
    if p.check_handles != "none":
        if row.get("handle_shared_run", 0) > p.max_handle_shared_run:
            notes.append(f"handle_shared({row['handle_shared_run']}nt with {row['handle_shared_partner']})")
        if row.get("handle_complement_run", 0) > p.max_handle_complement_run:
            notes.append(f"handle_complement({row['handle_complement_run']}nt with {row['handle_complement_partner']})")
    if p.handle_dg_min is not None and row.get("worst_handle_dG", 0) < p.handle_dg_min:
        notes.append(f"handle_dg({row['worst_handle_dG']})")
    if s.require and not row.get("motif_present", True):
        notes.append("required_motif_missing")
    return notes


def _shared_motif(row: dict, s: ExtSpec) -> bool:
    """A run that is just the user-required motif shared between rows is expected."""
    if not s.require:
        return False
    return max(row.get("max_shared_run_vs_ext", 0), row.get("max_complement_run_vs_ext", 0)) <= len(s.require) + 1


def summary_lines(df: pd.DataFrame, res: DesignResult) -> List[str]:
    ok = df[df["extension"] != ""]
    out = [f"designed/evaluated {len(ok)}/{len(df)} extensions with back-end '{res.backend_name}' in {res.seconds:.1f}s"]
    if len(ok):
        out.append(f"QC pass: {int(ok['qc_pass'].sum())}/{len(ok)}")
        out.append(f"intended duplex dG: {ok['target_dG'].min():.1f} .. {ok['target_dG'].max():.1f} kcal/mol; "
                   f"Tm {ok['tm_C'].min():.1f} .. {ok['tm_C'].max():.1f} C")
        out.append(f"strongest off-target interaction: {ok['worst_pair_dG'].min():.2f} kcal/mol "
                   f"(smallest selectivity gap {ok['selectivity_gap'].min():.1f} kcal/mol)")
        if res.objective_start != res.objective_end:
            out.append(f"min-max optimisation: {res.objective_start:.2f} -> {res.objective_end:.2f} kcal/mol")
    bad = df[~df["qc_pass"].astype(bool)]
    for _, r in bad.iterrows():
        out.append(f"  ! {r['name']}: {r['qc_notes']}")
    return out
