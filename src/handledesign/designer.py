"""Design engine: parallel candidate pools -> greedy min-max selection -> local-search polish."""

from __future__ import annotations

import math
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import qc
from .params import ExtSpec, Params
from .scaffold import Scaffold
from .seqtools import gc_content, longest_homopolymer, revcomp
from .thermo import Conditions, get_backend

N_POOL_TASKS = 4          # fixed (independent of --jobs) so results are reproducible for any worker count
RAW_PER_TASK = 6000       # raw candidates tried per task per round

# ---------------------------------------------------------------------------
# worker-side state
# ---------------------------------------------------------------------------
_W: Dict[str, object] = {}


def _init_worker(cfg: dict) -> None:
    import warnings
    warnings.filterwarnings("ignore", message="primer3 cannot score")
    _W["backend"] = get_backend(cfg["backend"], cfg["cond"])
    _W["handles_all"] = cfg["handles_all"]
    _W["handles_sel"] = cfg["handles_sel"]
    sc = cfg["scaffold"]
    _W["scaffold"] = Scaffold(sc["records"], k=sc["k"], circular=sc["circular"]) if sc else None


def _group(spec: ExtSpec) -> Optional[str]:
    return spec.require if spec.require else None


def _p_for(spec: ExtSpec, p: Params) -> Params:
    return p.merged(**spec.overrides) if spec.overrides else p


def _make_ctx(spec: ExtSpec, p: Params, accepted: Sequence[Tuple[str, str]]) -> qc.Context:
    ctx = qc.Context(p)
    if p.check_handles != "none":
        src = _W["handles_all"] if p.check_handles == "all" else _W["handles_sel"]
        for lab, seq in src.items():
            ctx.add_handle(lab, seq)
    for lab, seq in accepted:
        ctx.add_ext(lab, seq)
    return ctx


def _gen_task(args) -> Tuple[List[str], Counter, int]:
    spec, p, accepted, seed, n_target, max_raw = args
    backend, scaffold = _W["backend"], _W["scaffold"]
    ctx = _make_ctx(spec, p, accepted)
    rng = random.Random(seed)
    stats: Counter = Counter()
    seen, out = set(), []
    raw = 0
    while raw < max_raw and len(out) < n_target:
        raw += 1
        cand = qc.generate(spec, p, rng)
        if cand in seen:
            continue
        seen.add(cand)
        if qc.check_basic(cand, spec, p, backend, stats):
            continue
        r = qc.check_pairwise_kmers(cand, spec, ctx)
        if r:
            stats[r] += 1
            continue
        if qc.check_thermo(cand, spec, p, backend, scaffold, stats):
            continue
        out.append(cand)
    return out, stats, raw


def _score_task(args) -> List[Tuple[float, int]]:
    """Worst off-target dG (incl. self-dimers) of each candidate against ``others``.
    ``others`` = list of (idx, seq); pairs listed in ``skip`` are ignored."""
    cands, others, skip = args
    backend = _W["backend"]
    res = []
    for c in cands:
        worst, partner = qc.self_dg(c, backend), -1
        for idx, s in others:
            if idx in skip:
                continue
            d = qc.pair_dg(c, s, backend)
            if d < worst:
                worst, partner = d, idx
        res.append((worst, partner))
    return res


def _row_task(args) -> Tuple[float, np.ndarray]:
    cand, others, skip = args
    backend = _W["backend"]
    row = np.zeros(len(others))
    for j, (idx, s) in enumerate(others):
        row[j] = 0.0 if idx in skip else qc.pair_dg(cand, s, backend)
    return qc.self_dg(cand, backend), row


# ---------------------------------------------------------------------------
@dataclass
class SpecResult:
    spec: ExtSpec
    ext: Optional[str] = None
    status: str = "ok"                       # ok | fixed | FAILED
    reject_summary: str = ""
    raw_tried: int = 0


@dataclass
class DesignResult:
    results: List[SpecResult]
    labels: List[str]
    matrix: np.ndarray                      # off-target dG (kcal/mol); diagonal = self-dimer
    objective_start: float = 0.0
    objective_end: float = 0.0
    seconds: float = 0.0
    backend_name: str = ""
    log: List[str] = field(default_factory=list)


class Designer:
    def __init__(self, specs: List[ExtSpec], handles: Dict[str, str], selected_labels: Sequence[str],
                 params: Params, backend: str = "auto", cond: Optional[Conditions] = None,
                 scaffold: Optional[Dict[str, str]] = None, scaffold_circular: bool = True,
                 existing: Sequence[str] = (), seed: int = 0, jobs: int = 1,
                 log: Optional[Callable[[str], None]] = None):
        self.specs = specs
        n_total = len(specs) + len(existing)
        mean_len = (sum(sp.length for sp in specs) / len(specs)) if specs else 20
        handle_nt = sum(len(v) for v in handles.values()) if params.check_handles == "all" else \
            sum(len(v) for k, v in handles.items() if k in set(selected_labels))
        if params.check_handles == "none":
            handle_nt = 0
        self.p = params.resolve(n_total, mean_len, handle_nt)
        self.cond = cond or Conditions()
        self.seed = seed
        self.jobs = max(1, jobs)
        self._log = log or (lambda m: None)
        self.existing = [(f"existing{i + 1}", s) for i, s in enumerate(existing)]
        self.cfg = dict(
            backend=backend, cond=self.cond,
            handles_all=dict(handles),
            handles_sel={k: v for k, v in handles.items() if k in set(selected_labels)},
            scaffold=(dict(records=scaffold, k=self.p.scaffold_seed_k, circular=scaffold_circular)
                      if scaffold else None),
        )
        self.backend = get_backend(backend, self.cond)   # main-process copy (also used for metrics)
        self.cfg["backend"] = self.backend.name           # workers must use exactly the same one
        self.scaffold = (Scaffold(scaffold, k=self.p.scaffold_seed_k, circular=scaffold_circular)
                         if scaffold else None)
        self._ex: Optional[ProcessPoolExecutor] = None

    # -- plumbing ------------------------------------------------------------
    def _map(self, fn, items):
        items = list(items)
        if self._ex is None:
            return [fn(a) for a in items]
        return list(self._ex.map(fn, items))

    def log(self, msg: str) -> None:
        self._log(msg)

    @staticmethod
    def label(spec: ExtSpec) -> str:
        return f"{spec.name}"

    # -- main entry -----------------------------------------------------------------
    def run(self) -> DesignResult:
        t0 = time.time()
        _init_worker(self.cfg)                      # in-process state (inline mode + main-process helpers)
        if self.jobs > 1:
            self._ex = ProcessPoolExecutor(max_workers=self.jobs, initializer=_init_worker, initargs=(self.cfg,))
        try:
            res = self._run()
        finally:
            if self._ex is not None:
                self._ex.shutdown()
        res.seconds = time.time() - t0
        res.backend_name = self.backend.name
        return res

    # ------------------------------------------------------------------------------
    def _run(self) -> DesignResult:
        specs, p = self.specs, self.p
        results: List[SpecResult] = [SpecResult(s) for s in specs]
        accepted: List[Tuple[str, str]] = list(self.existing)   # (label, seq) incl. background library
        order = sorted(range(len(specs)), key=lambda i: (not specs[i].is_fixed(), i))

        for i in order:
            spec, r = specs[i], results[i]
            if spec.is_fixed():
                r.ext, r.status = spec.template, "fixed"
                accepted.append((self.label(spec), r.ext))
                continue
            sp = _p_for(spec, p)
            ext, summary, raw = self._design_one(i, spec, sp, accepted, results)
            r.raw_tried = raw
            if ext is None:
                r.status, r.reject_summary = "FAILED", summary
                self.log(f"  [{spec.name}] FAILED - {summary}")
                continue
            r.ext = ext
            accepted.append((self.label(spec), ext))
            self.log(f"  [{spec.name}] {ext}")

        done = [(i, r) for i, r in enumerate(results) if r.ext]
        labels = [self.label(r.spec) for _, r in done]
        seqs = [r.ext for _, r in done]
        groups = [_group(r.spec) for _, r in done]
        M = self._full_matrix(seqs, groups)
        obj0 = self._objective(M, groups)
        if p.optimize_rounds > 0 and len(seqs) > 1:
            M, seqs = self._optimize(done, seqs, groups, M)
            for (i, r), s in zip(done, seqs):
                r.ext = s
        return DesignResult(results, labels, M, obj0, self._objective(M, groups), log=[])

    # -- single extension -------------------------------------------------------------
    def _design_one(self, i: int, spec: ExtSpec, sp: Params, accepted, results) -> Tuple[Optional[str], str, int]:
        stats: Counter = Counter()
        raw_total = 0
        others = [(k, s) for k, (_, s) in enumerate(accepted)]
        grp = _group(spec)
        # indices (into `others`) to ignore because both extensions share the same required motif
        skip = set()
        if grp:
            for k, (lab, _) in enumerate(accepted):
                other = next((r.spec for r in results if self.label(r.spec) == lab), None)
                if other is not None and _group(other) == grp:
                    skip.add(k)
        for rnd in range(sp.max_rounds):
            tasks = [(spec, sp, accepted, f"{self.seed}|{i}|{rnd}|{t}",
                      max(1, math.ceil(sp.pool_eval / N_POOL_TASKS)), RAW_PER_TASK)
                     for t in range(N_POOL_TASKS)]
            pool: List[str] = []
            for cands, st, raw in self._map(_gen_task, tasks):
                stats.update(st)
                raw_total += raw
                for c in cands:
                    if c not in pool:
                        pool.append(c)
            if not pool:
                continue
            pool = pool[: max(sp.pool_eval, 1)]
            chunks = [pool[j::self.jobs] for j in range(min(self.jobs, len(pool)))]
            scored = self._map(_score_task, [(c, others, skip) for c in chunks])
            flat: List[Tuple[str, float]] = []
            for c, sc in zip(chunks, scored):
                flat.extend((cand, s[0]) for cand, s in zip(c, sc))
            flat.sort(key=lambda t: (-t[1], pool.index(t[0])))       # least negative worst-dG first, deterministic ties
            if sp.pair_dg_min is not None:
                flat = [t for t in flat if t[1] >= sp.pair_dg_min]
                if not flat:
                    stats["pair_dg"] += len(pool)
                    continue
            return flat[0][0], "", raw_total
        top = ", ".join(f"{k} x{v}" for k, v in stats.most_common(4)) or "no candidate generated"
        return None, f"no candidate survived after {raw_total} tries; most frequent rejections: {top}", raw_total

    # -- interaction matrix ------------------------------------------------------------------
    def _full_matrix(self, seqs: Sequence[str], groups: Sequence[Optional[str]]) -> np.ndarray:
        n = len(seqs)
        M = np.zeros((n, n))
        b = self.backend
        for i in range(n):
            M[i, i] = qc.self_dg(seqs[i], b)
            for j in range(i + 1, n):
                v = qc.pair_dg(seqs[i], seqs[j], b)
                M[i, j] = M[j, i] = v
        return M

    @staticmethod
    def _masked(M: np.ndarray, groups) -> np.ndarray:
        """Matrix with pairs sharing a required motif set to 0 (they cannot be optimised)."""
        X = M.copy()
        n = len(groups)
        for i in range(n):
            for j in range(i + 1, n):
                if groups[i] and groups[i] == groups[j]:
                    X[i, j] = X[j, i] = 0.0
        return X

    def _objective(self, M: np.ndarray, groups=None) -> float:
        X = self._masked(M, groups) if groups is not None else M
        return float(X.min()) if X.size else 0.0

    # -- min-max local search ----------------------------------------------------------------
    def _optimize(self, done, seqs: List[str], groups, M: np.ndarray):
        p = self.p
        rng = random.Random(f"{self.seed}|opt")
        n = len(seqs)
        stall, accepted_moves = 0, 0
        X = self._masked(M, groups)
        start = float(X.min())
        self.log(f"  optimisation start: strongest off-target dG = {start:.2f} kcal/mol")
        for it in range(p.optimize_rounds):
            if stall >= p.optimize_patience:
                break
            # worst entry (random tie-break)
            wmin = X.min()
            ii, jj = np.where(X <= wmin + 1e-9)
            pick = rng.randrange(len(ii))
            a, b = int(ii[pick]), int(jj[pick])
            movable = [k for k in {a, b} if not done[k][1].spec.is_fixed()]
            if not movable:
                break
            k = rng.choice(movable)
            spec = done[k][1].spec
            sp = _p_for(spec, p)
            # context excluding the extension being replaced
            others_acc = [(self.label(done[m][1].spec), seqs[m]) for m in range(n) if m != k] + self.existing
            ctx = _make_ctx(spec, sp, others_acc)
            props: List[str] = []
            tries = 0
            while len(props) < max(2 * self.jobs, 6) and tries < 400:
                tries += 1
                cur = seqs[k]
                cand = (qc.mutate(spec, cur, sp, rng, rng.choice((1, 2, 3))) if rng.random() < 0.7
                        else qc.generate(spec, sp, rng))
                if cand == cur or cand in props:
                    continue
                if qc.check_basic(cand, spec, sp, self.backend) or qc.check_pairwise_kmers(cand, spec, ctx):
                    continue
                if qc.check_thermo(cand, spec, sp, self.backend, self.scaffold):
                    continue
                props.append(cand)
            if not props:
                stall += 1
                continue
            skip = {m for m in range(n) if groups[k] and groups[k] == groups[m]}
            others = [(m, seqs[m]) for m in range(n) if m != k]
            out = self._map(_row_task, [(c, others, skip) for c in props])
            best_c, best_val, best_row, best_self = None, 0.0, None, 0.0
            old_row_min = min(float(X[k].min()), 0.0)
            for c, (sd, row) in zip(props, out):
                val = min(sd, float(row.min()) if len(row) else 0.0)
                if best_c is None or val > best_val:
                    best_c, best_val, best_row, best_self = c, val, row, sd
            if best_c is not None and best_val > old_row_min + 0.05:
                seqs[k] = best_c
                for jn, (m, _) in enumerate(others):
                    M[k, m] = M[m, k] = best_row[jn]
                M[k, k] = best_self
                X = self._masked(M, groups)
                accepted_moves += 1
                stall = 0
                if it % 10 == 0:
                    self.log(f"  optimisation round {it}: strongest off-target = {float(X.min()):.2f}")
            else:
                stall += 1
        self.log(f"  optimisation done: {accepted_moves} replacements; strongest off-target dG "
                 f"{start:.2f} -> {float(X.min()):.2f} kcal/mol")
        return M, seqs
