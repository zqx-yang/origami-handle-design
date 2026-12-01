"""Quality-control checks and metrics for extensions.

Two kinds of cross-talk are tracked between extensions *i* and *j*, because in a
handle / anti-handle system both matter:

* **complementary run** between ext_i and ext_j  -> two handles stick to each other;
* **identical (shared) run** between ext_i and ext_j -> the anti-handle of *i*
  (its reverse complement) binds handle *j*.

A purely "complementarity" screen (as in the original script) only covers the first.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .params import ExtSpec, Params
from .seqtools import (
    DNA, IUPAC, base_fractions, find_motifs, gc_content, kmers, longest_homopolymer,
    min_hamming, revcomp, self_complement_run,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def hairpin_stem(seq: str, loop_min: int = 3, stem_cap: int = 10) -> int:
    """Longest perfectly paired stem (>=1 loop of ``loop_min`` nt or more) - fast heuristic."""
    n = len(seq)
    best = 0
    for stem in range(3, stem_cap + 1):
        found = False
        for i in range(n - 2 * stem - loop_min + 1):
            rc = revcomp(seq[i:i + stem])
            if rc in seq[i + stem + loop_min:]:
                found = True
                break
        if found:
            best = stem
        else:
            break
    return best


def junction_run(handle: str, ext: str, direction: str) -> int:
    """Length of the single-base run spanning the handle/extension junction (0 if none)."""
    if not handle or not ext:
        return 0
    if direction == "3":
        left, right = handle, ext
    else:
        left, right = ext, handle
    if left[-1] != right[0]:
        return 0
    ch = left[-1]
    a = len(left) - len(left.rstrip(ch))
    b = len(right) - len(right.lstrip(ch))
    return a + b


def full_sequence(handle: str, ext: str, direction: str) -> str:
    return handle + ext if direction == "3" else ext + handle


def junction_window(handle: str, ext: str, direction: str, w: int) -> str:
    """Sequence around the junction (w-1 nt of handle on the handle side + the extension)."""
    if w <= 1:
        return ext
    if direction == "3":
        return handle[-(w - 1):] + ext
    return ext + handle[:w - 1]


class KmerMap:
    """k-mer -> owner label.  ``rc=True`` stores reverse complements, so a hit is a
    contiguous complementary run of at least ``k``."""

    def __init__(self, k: int, rc: bool = False):
        self.k, self.rc = k, rc
        self.m: Dict[str, str] = {}

    def add(self, seq: str, label: str) -> None:
        for km in kmers(seq, self.k):
            self.m.setdefault(revcomp(km) if self.rc else km, label)

    def hit(self, seq: str, exempt: Optional[Set[str]] = None) -> Optional[str]:
        for km in kmers(seq, self.k):
            if km in self.m and not (exempt and km in exempt):
                return self.m[km]
        return None


def exempt_kmers(motif_text: str, k: int) -> Set[str]:
    out: Set[str] = set()
    for chunk in motif_text.split():
        for km in kmers(chunk, k):
            out.add(km)
            out.add(revcomp(km))
    return out


class Context:
    """Everything a candidate is compared against."""

    def __init__(self, p: Params):
        self.p = p
        self.ext_shared = KmerMap(p.max_ext_shared_run + 1)
        self.ext_comp = KmerMap(p.max_ext_complement_run + 1, rc=True)
        self.handle_shared = KmerMap(p.max_handle_shared_run + 1)
        self.handle_comp = KmerMap(p.max_handle_complement_run + 1, rc=True)
        self.exts: List[Tuple[str, str]] = []   # (label, sequence)

    def add_ext(self, label: str, seq: str) -> None:
        self.exts.append((label, seq))
        self.ext_shared.add(seq, label)
        self.ext_comp.add(seq, label)

    def add_handle(self, label: str, seq: str) -> None:
        self.handle_shared.add(seq, label)
        self.handle_comp.add(seq, label)


# ---------------------------------------------------------------------------
# candidate generation
# ---------------------------------------------------------------------------
def generate(spec: ExtSpec, p: Params, rng: random.Random, template: Optional[str] = None) -> str:
    """Random candidate honouring the template, alphabet and homopolymer limit.

    Positions are filled starting at the handle/extension junction and moving outwards,
    so a run that began inside the handle cannot be silently continued."""
    tpl = template or rng.choice(spec.templates())
    L = len(tpl)
    order = range(L) if spec.direction == "3" else range(L - 1, -1, -1)
    # run state coming from the handle side
    h = spec.handle
    if spec.direction == "3":
        last = h[-1] if h else ""
        run = len(h) - len(h.rstrip(last)) if h else 0
    else:
        last = h[0] if h else ""
        run = len(h) - len(h.lstrip(last)) if h else 0
    limit = max(p.max_homopolymer, _motif_run(spec))
    out = [""] * L
    for i in order:
        if tpl[i] in DNA:
            allowed = [tpl[i]]
        else:
            allowed = [b for b in IUPAC[tpl[i]] if b in p.alphabet] or list(IUPAC[tpl[i]])
        if run >= limit and last in allowed and len(allowed) > 1:
            allowed = [b for b in allowed if b != last]
        b = rng.choice(allowed)
        run = run + 1 if b == last else 1
        last = b
        out[i] = b
    return "".join(out)


def _motif_run(spec: ExtSpec) -> int:
    return max((longest_homopolymer(c) for c in spec.motif_text().split()), default=0)


def mutate(spec: ExtSpec, seq: str, p: Params, rng: random.Random, n_mut: int = 2) -> str:
    """Point-mutate free (non-templated) positions."""
    tpl = spec.templates()
    # choose the template this sequence is compatible with
    t = next((t for t in tpl if all(s in IUPAC[c] for s, c in zip(seq, t))), tpl[0])
    free = [i for i, c in enumerate(t) if len(IUPAC[c]) > 1]
    if not free:
        return seq
    s = list(seq)
    for i in rng.sample(free, min(n_mut, len(free))):
        choices = [b for b in IUPAC[t[i]] if b in p.alphabet and b != s[i]]
        if choices:
            s[i] = rng.choice(choices)
    return "".join(s)


# ---------------------------------------------------------------------------
# single-candidate checks (cheap first)
# ---------------------------------------------------------------------------
def check_basic(ext: str, spec: ExtSpec, p: Params, backend, stats: Optional[Counter] = None,
                 sink: Optional[list] = None) -> Optional[str]:
    """Cheap, purely sequence-based hard filters.  Returns the first failed check or None."""

    def fail(reason: str) -> Optional[str]:
        """Record a failed check.  With ``sink`` every failure is collected (exhaustive mode) and the
        caller keeps going; without it the first failure ends the check."""
        if stats is not None:
            stats[reason] += 1
        if sink is not None:
            sink.append(reason)
            return None
        return reason

    motif = spec.motif_text()
    gc_lo, gc_hi = p.gc_bounds()
    gc = gc_content(ext)
    if not (gc_lo - 1e-9 <= gc <= gc_hi + 1e-9):
        if fail("gc"):
            return "gc"

    hp_limit = max(p.max_homopolymer, _motif_run(spec))
    if longest_homopolymer(ext) > hp_limit:
        if fail("homopolymer"):
            return "homopolymer"
    if junction_run(spec.handle, ext, spec.direction) > hp_limit:
        if fail("junction_homopolymer"):
            return "junction_homopolymer"

    lo, hi = p.base_bounds()
    fr = base_fractions(ext)
    for b in set(p.alphabet):
        if fr[b] < lo - 1e-9 or (fr[b] > hi + 1e-9 and not motif.strip()):
            if fail("composition"):
                return "composition"
            break

    if p.forbid:
        win = junction_window(spec.handle, ext, spec.direction, max(len(m) for m in p.forbid))
        chunks = motif.split()
        active = [m for m in p.forbid
                  if not any(m in c or revcomp(m) in c for c in chunks)]   # motifs inside a required motif are waived
        if find_motifs(win, active):
            if fail("forbidden_motif"):
                return "forbidden_motif"

    if hairpin_stem(ext) > p.max_hairpin_stem and not _inside_motif_only(ext, motif, "hairpin"):
        if fail("hairpin_stem"):
            return "hairpin_stem"
    if self_complement_run(ext) > p.max_self_comp_run and not _inside_motif_only(ext, motif, "selfcomp"):
        if fail("self_complementarity"):
            return "self_complementarity"

    if p.tm_target is not None and abs(backend.tm(ext) - p.tm_target) > p.tm_tol:
        if fail("tm"):
            return "tm"
    return sink[0] if sink else None

def check_thermo(ext: str, spec: ExtSpec, p: Params, backend, scaffold=None,
                 stats: Optional[Counter] = None, sink: Optional[list] = None) -> Optional[str]:
    """Thermodynamic filters (slower).  Returns the first failed check or None."""

    def fail(reason: str) -> Optional[str]:
        """Record a failed check.  With ``sink`` every failure is collected (exhaustive mode) and the
        caller keeps going; without it the first failure ends the check."""
        if stats is not None:
            stats[reason] += 1
        if sink is not None:
            sink.append(reason)
            return None
        return reason

    anti = revcomp(ext)
    if p.hairpin_dg_min is not None:
        if backend.hairpin(ext) < p.hairpin_dg_min or backend.hairpin(anti) < p.hairpin_dg_min:
            if fail("hairpin_dg"):
                return "hairpin_dg"
    if p.homodimer_dg_min is not None:
        if backend.homodimer(ext) < p.homodimer_dg_min or backend.homodimer(anti) < p.homodimer_dg_min:
            if fail("homodimer_dg"):
                return "homodimer_dg"
    if p.full_hairpin_ddg_min is not None and spec.handle:
        full = full_sequence(spec.handle, ext, spec.direction)
        if backend.hairpin(full) - backend.hairpin(spec.handle) < p.full_hairpin_ddg_min:
            if fail("full_hairpin"):
                return "full_hairpin"
    if scaffold is not None:
        run, dg, _ = scaffold.screen(ext, backend if p.scaffold_dg_min is not None else None)
        if run >= p.scaffold_max_run:
            if fail("scaffold_run"):
                return "scaffold_run"
        if p.scaffold_dg_min is not None and dg < p.scaffold_dg_min:
            if fail("scaffold_dg"):
                return "scaffold_dg"
    return sink[0] if sink else None

def _inside_motif_only(ext: str, motif: str, kind: str) -> bool:
    """Waive the fast self-structure filters only when the *whole* offending feature is
    unavoidable, i.e. the motif alone already violates it."""
    if not motif.strip():
        return False
    chunks = [c for c in motif.split() if c]
    if kind == "hairpin":
        return any(hairpin_stem(c) > 0 and hairpin_stem(c) >= hairpin_stem(ext) for c in chunks)
    return any(self_complement_run(c) >= self_complement_run(ext) for c in chunks)


def check_pairwise_kmers(ext: str, spec: ExtSpec, ctx: Context, own_label: Optional[str] = None) -> Optional[str]:
    """k-mer based cross-talk limits against other extensions and the handle table."""
    p = ctx.p
    motif = spec.motif_text()
    for kind, kmap in (("ext_shared", ctx.ext_shared), ("ext_complement", ctx.ext_comp)):
        ex = exempt_kmers(motif, kmap.k) if motif else None
        h = kmap.hit(ext, ex)
        if h is not None and h != own_label:
            return kind
    if p.check_handles != "none":
        for kind, kmap in (("handle_shared", ctx.handle_shared), ("handle_complement", ctx.handle_comp)):
            ex = exempt_kmers(motif, kmap.k) if motif else None
            h = kmap.hit(ext, ex)
            if h is not None:
                return kind
    if p.min_hamming > 0:
        for lab, other in ctx.exts:
            if lab == own_label:
                continue
            if min_hamming(ext, other) < p.min_hamming or min_hamming(ext, revcomp(other)) < p.min_hamming:
                return "hamming"
    return None


# ---------------------------------------------------------------------------
# pairwise thermodynamics
# ---------------------------------------------------------------------------
def pair_dg(a: str, b: str, backend) -> float:
    """Strongest unintended interaction between extensions a and b (kcal/mol, negative):
    handle:handle, handle(a):anti-handle(b) and handle(b):anti-handle(a)."""
    return min(backend.heterodimer(a, b),
               backend.heterodimer(a, revcomp(b)),
               backend.heterodimer(b, revcomp(a)))


def self_dg(a: str, backend) -> float:
    return min(backend.homodimer(a), backend.homodimer(revcomp(a)))


# ---------------------------------------------------------------------------
# set-level run statistics
# ---------------------------------------------------------------------------
def longest_runs_vs_others(seqs: Sequence[str], kmin: int = 3) -> Tuple[List[int], List[int], List[int], List[int]]:
    """For every sequence: longest identical run and longest complementary run shared with
    any *other* sequence in ``seqs``, plus the index of one partner for each."""
    n = len(seqs)
    shared = [0] * n
    comp = [0] * n
    sp = [-1] * n
    cp = [-1] * n
    if n < 2:
        return shared, comp, sp, cp
    maxlen = max(len(s) for s in seqs)
    for k in range(kmin, maxlen + 1):
        own: Dict[str, Set[int]] = {}
        for i, s in enumerate(seqs):
            for km in kmers(s, k):
                own.setdefault(km, set()).add(i)
        if not own:
            break
        for i, s in enumerate(seqs):
            for km in sorted(kmers(s, k)):          # sorted -> partner choice is reproducible
                owners = own[km] - {i}
                if owners and shared[i] < k:
                    shared[i], sp[i] = k, min(owners)
                owners = own.get(revcomp(km), set()) - {i}
                if owners and comp[i] < k:
                    comp[i], cp[i] = k, min(owners)
    return shared, comp, sp, cp


def runs_vs_background(ext: str, background: Dict[str, str], kmin: int = 3) -> Tuple[int, str, int, str]:
    """(longest shared run, partner, longest complement run, partner) of ``ext`` against a
    dict label -> sequence (e.g. all handles)."""
    best_s, best_c, ps, pc = 0, 0, "", ""
    ext_rc = revcomp(ext)
    for lab, seq in background.items():
        for k in range(max(kmin, best_s + 1), len(ext) + 1):
            if any(km in seq for km in kmers(ext, k)):
                best_s, ps = k, lab
            else:
                break
        for k in range(max(kmin, best_c + 1), len(ext) + 1):
            if any(km in seq for km in kmers(ext_rc, k)):
                best_c, pc = k, lab
            else:
                break
    return best_s, ps, best_c, pc
