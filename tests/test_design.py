import re

import pytest

pytest.importorskip("primer3")

from handledesign import Designer, ExtSpec, Params
from handledesign import qc
from handledesign.params import FORBID_PRESETS
from handledesign.seqtools import (
    gc_content, longest_common_substring, longest_homopolymer, revcomp,
)


def make_specs(handles, names, direction="3", length=20, **kw):
    specs = []
    for i, n in enumerate(names):
        d = direction[i] if isinstance(direction, (list, tuple)) else direction
        s = ExtSpec(index=i, row=i, name=n, handle=handles[n], direction=d, length=length, **kw)
        s.validate()
        specs.append(s)
    return specs


def run(handles, specs, **kw):
    p = kw.pop("params", Params(optimize_rounds=kw.pop("opt", 0)))
    d = Designer(specs, handles, [s.name for s in specs], p, backend="primer3",
                 seed=kw.pop("seed", 1), jobs=kw.pop("jobs", 1), **kw)
    return d, d.run()


def exts(res):
    return [r.ext for r in res.results]


def test_design_satisfies_all_hard_constraints(handles):
    names = list(handles)[:10]
    specs = make_specs(handles, names, direction=["3", "5"] * 5)
    d, res = run(handles, specs)
    es = exts(res)
    assert all(r.status == "ok" for r in res.results) and None not in es
    p = d.p
    for s, e in zip(specs, es):
        assert len(e) == 20
        assert 0.35 <= gc_content(e) <= 0.65
        assert longest_homopolymer(e) <= 3
        assert qc.junction_run(s.handle, e, s.direction) <= 3          # junction is checked too
        assert qc.hairpin_stem(e) <= p.max_hairpin_stem
    for i, a in enumerate(es):
        for b in es[i + 1:]:
            assert a != b and a != revcomp(b)
            assert longest_common_substring(a, b) <= p.max_ext_shared_run        # anti-handle cross-talk
            assert longest_common_substring(a, revcomp(b)) <= p.max_ext_complement_run
    for e in es:                                                                     # vs the handle table
        for h in handles.values():
            assert longest_common_substring(e, h) <= p.max_handle_shared_run
            assert longest_common_substring(e, revcomp(h)) <= p.max_handle_complement_run


@pytest.mark.parametrize("direction", ["3", "5"])
@pytest.mark.parametrize("pos,offset", [("start", 0), ("end", 12), ("junction", None), ("distal", None), ("5", 5)])
def test_required_motif_position(handles, direction, pos, offset):
    motif = "TTATACATCTA"[:8]
    names = list(handles)[:3]
    # handles that cannot form a homopolymer with the motif's end bases (T) across the junction
    hs = {n: "G" + handles[n][1:-1] + "A" for n in names}
    specs = make_specs(hs, names, direction=direction, length=20, require=motif, require_pos=pos)
    _, res = run(hs, specs)
    for e in exts(res):
        assert e is not None
        if pos == "junction":
            expect = 0 if direction == "3" else 12
        elif pos == "distal":
            expect = 12 if direction == "3" else 0
        else:
            expect = offset
        assert e[expect:expect + len(motif)] == motif


def test_required_motif_anywhere_and_template(handles):
    specs = make_specs(handles, list(handles)[:2], require="GATTACA", require_pos="any")
    t = ExtSpec(index=2, row=2, name=list(handles)[2], handle=handles[list(handles)[2]], direction="3",
                template="NNNNTTTTNNNNNNNNNNNN")
    t.validate()
    _, res = run(handles, specs + [t])
    assert all("GATTACA" in e for e in exts(res)[:2])
    assert exts(res)[2][4:8] == "TTTT" and len(exts(res)[2]) == 20


def test_forbidden_motifs_both_strands(handles):
    forbid = FORBID_PRESETS["restriction"] + FORBID_PRESETS["nicking"]
    p = Params(optimize_rounds=0, forbid=tuple(forbid))
    specs = make_specs(handles, list(handles)[:12])
    _, res = run(handles, specs, params=p)
    for s, e in zip(specs, exts(res)):
        win = qc.junction_window(s.handle, e, s.direction, 12)
        for m in forbid:
            assert m not in win and revcomp(m) not in win


def test_three_letter_alphabet_and_tm_target(handles):
    p = Params(optimize_rounds=0, alphabet="ACT", tm_target=55.0, tm_tol=2.0, gc_min=0.0, gc_max=0.5)
    specs = make_specs(handles, list(handles)[:4], length=22)
    d, res = run(handles, specs, params=p)
    for e in exts(res):
        assert e is not None and set(e) <= set("ACT")
        assert abs(d.backend.tm(e) - 55.0) <= 2.0


def test_reproducible_for_any_worker_count(handles):
    specs = make_specs(handles, list(handles)[:6])
    _, r1 = run(handles, specs, opt=15, jobs=1, seed=7)
    _, r2 = run(handles, specs, opt=15, jobs=2, seed=7)
    _, r3 = run(handles, specs, opt=15, jobs=1, seed=8)
    assert exts(r1) == exts(r2)
    assert exts(r1) != exts(r3)


def test_optimisation_never_makes_worst_pair_worse(handles):
    specs = make_specs(handles, list(handles)[:12])
    _, res = run(handles, specs, opt=60, seed=3)
    assert res.objective_end >= res.objective_start - 1e-9


def test_impossible_constraints_fail_cleanly(handles):
    p = Params(optimize_rounds=0, gc_min=0.95, gc_max=1.0, max_rounds=1)
    specs = make_specs(handles, list(handles)[:1])
    _, res = run(handles, specs, params=p)
    r = res.results[0]
    assert r.ext is None and r.status == "FAILED" and "gc" in r.reject_summary


def test_fixed_extension_is_kept_and_new_ones_avoid_it_and_existing_library(handles):
    names = list(handles)[:4]
    fixed = ExtSpec(index=0, row=0, name=names[0], handle=handles[names[0]], direction="3",
                    template="ACGGTCATTGCAAGTCCGTA")
    fixed.validate()
    rest = make_specs(handles, names[1:])
    for i, s in enumerate(rest, 1):
        s.index = i
    existing = ["TTGACCAGTCGATCGGATCCATGA"]
    d, res = run(handles, [fixed] + rest, existing=existing)
    es = exts(res)
    assert es[0] == "ACGGTCATTGCAAGTCCGTA" and res.results[0].status == "fixed"
    limit = d.p.max_ext_shared_run
    for e in es[1:]:
        assert longest_common_substring(e, es[0]) <= limit
        assert longest_common_substring(e, revcomp(es[0])) <= d.p.max_ext_complement_run
        assert longest_common_substring(e, existing[0]) <= limit


def test_scaffold_screening_blocks_scaffold_binders(handles, scaffold_seq):
    p = Params(optimize_rounds=0, scaffold_max_run=9, scaffold_dg_min=None)
    specs = make_specs(handles, list(handles)[:6])
    _, res = run(handles, specs, params=p, scaffold={"s": scaffold_seq})
    S = scaffold_seq + scaffold_seq[:30]
    for e in exts(res):
        assert longest_common_substring(e, S) < 9 and longest_common_substring(revcomp(e), S) < 9


def test_shared_required_motif_is_not_flagged_as_crosstalk(handles):
    from handledesign.report import collect
    specs = make_specs(handles, list(handles)[:3], require="TTATACATCTA", require_pos="junction")
    d, res = run(handles, specs)
    df = collect(d, res)
    assert df["qc_pass"].all(), df[["name", "qc_notes"]]
    assert df["motif_present"].all()


def test_nn_backend_end_to_end_without_optional_dependencies(handles):
    d = Designer(make_specs(handles, list(handles)[:3], length=18), handles, [], Params(optimize_rounds=0),
                 backend="nn", seed=2)
    res = d.run()
    assert all(r.ext for r in res.results)


def test_impossible_motif_junction_reports_reason(handles):
    """A motif whose end base would extend a handle's homopolymer past the limit cannot be placed there."""
    n = list(handles)[0]
    h = "TTT" + handles[n][3:]
    s = ExtSpec(index=0, row=0, name=n, handle=h, direction="5", length=20, require="GATTACAT", require_pos="end")
    s.validate()
    _, res = run({n: h}, [s], params=Params(optimize_rounds=0, max_rounds=1))
    r = res.results[0]
    assert r.ext is None and "junction_homopolymer" in r.reject_summary
