"""Design parameters and per-extension specifications."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Dict, List, Optional, Tuple

from .seqtools import IUPAC, clean, expand_template_ok

# Sites that are commonly worth keeping out of handles.  Both strands are screened.
FORBID_PRESETS: Dict[str, Tuple[str, ...]] = {
    "restriction": (
        "GAATTC",    # EcoRI
        "GGATCC",    # BamHI
        "AAGCTT",    # HindIII
        "TCTAGA",    # XbaI
        "CTCGAG",    # XhoI
        "GCGGCCGC",  # NotI
        "GGTACC",    # KpnI
        "GAGCTC",    # SacI
        "GTCGAC",    # SalI
        "CCATGG",    # NcoI
        "CATATG",    # NdeI
        "CTGCAG",    # PstI
        "GCATGC",    # SphI
        "CCCGGG",    # SmaI
        "GGTCTC",    # BsaI
        "CGTCTC",    # BsmBI
        "GAAGAC",    # BbsI
    ),
    "nicking": (
        "GCTCTTC",   # SapI / Nt.BspQI site
        "CCTCAGC",   # Nt.BbvCI / Nb.BbvCI site
        "GAATGC",    # Nb.BsmI site
    ),
}


@dataclass
class Params:
    """Global design parameters (any field can be overridden per extension)."""

    # --- alphabet / composition ------------------------------------------------
    alphabet: str = "ACGT"                 # e.g. "ACT" for a three-letter code
    gc_min: float = 0.35
    gc_max: float = 0.65
    gc_target: Optional[float] = None      # if set: |GC - target| <= gc_tol (overrides gc_min/max)
    gc_tol: float = 0.05
    max_homopolymer: int = 3               # longest allowed single-base run (also across the junction)
    min_base_fraction: float = 0.10        # each allowed base must make up at least this fraction
    max_base_fraction: Optional[float] = None   # default: 0.40 (4 letters) or 0.55 (3 letters)
    forbid: Tuple[str, ...] = ()           # forbidden motifs (checked on both strands)

    # --- single-strand structure ----------------------------------------------
    max_hairpin_stem: int = 4              # fast filter: longest perfect stem (loop >= 3) allowed
    max_self_comp_run: int = 4             # fast filter: longest self-complementary run allowed
    hairpin_dg_min: Optional[float] = -2.0     # kcal/mol; reject if dG < this (extension and anti-handle)
    homodimer_dg_min: Optional[float] = -8.0   # kcal/mol
    full_hairpin_ddg_min: Optional[float] = -2.0  # hairpin(handle+ext) may not be this much stronger than hairpin(handle)

    # --- melting temperature -------------------------------------------------------
    tm_target: Optional[float] = None      # deg C, duplex extension:anti-handle
    tm_tol: float = 2.0

    # --- extension vs. extension ------------------------------------------------
    max_ext_complement_run: Optional[int] = None   # longest contiguous complementary run allowed between two
                                           # extensions (None = auto, scaled to the library size; see resolve())
    max_ext_shared_run: Optional[int] = None       # longest identical run allowed between two extensions
                                           # (an identical run means one anti-handle binds the other handle)
    min_hamming: int = 0                   # min Hamming distance between extensions (and to reverse complements)
    pair_dg_min: Optional[float] = None    # kcal/mol hard cap on any off-target pair (None = just minimise)

    # --- extension vs. the handles/staples in the input table ------------------------
    check_handles: str = "all"             # "all", "selected" or "none"
    max_handle_complement_run: Optional[int] = None   # None = auto (scaled to total handle length)
    max_handle_shared_run: Optional[int] = None
    handle_dg_min: Optional[float] = None  # kcal/mol; heterodimer(extension, handle) cap (slower)

    # --- scaffold ---------------------------------------------------------------
    scaffold_seed_k: int = 8
    scaffold_max_run: int = 10             # reject if an exact run >= this is found
    scaffold_dg_min: Optional[float] = -16.0   # kcal/mol

    # --- search effort ------------------------------------------------------------
    pool_eval: int = 8                     # candidates scored thermodynamically per extension
    max_rounds: int = 8
    optimize_rounds: int = 200
    optimize_patience: int = 40

    def merged(self, **overrides) -> "Params":
        known = {f.name for f in fields(self)}
        bad = set(overrides) - known
        if bad:
            raise ValueError(f"unknown parameter override(s): {sorted(bad)}")
        return replace(self, **{k: v for k, v in overrides.items() if v is not None})

    def resolve(self, n_ext: int, mean_len: float, handle_nt: int) -> "Params":
        """Turn the ``None`` (auto) run limits into integers.

        A run limit r means no k-mer (k = r+1) may be shared with, or be complementary to, another
        sequence.  The k-mer space is finite (4**k / 2 orientation classes), so the limit has to relax
        as the library grows.  We take the smallest k (never below 6, i.e. r >= 5 as in the original
        script) for which the fraction of k-mer classes already occupied stays <= 15 %, which keeps the
        chance that a random candidate is clean at a few percent or better."""

        def pick(total, floor):
            k = floor
            while total(k) / (4.0 ** k / 2.0) > 0.15 and k < 14:
                k += 1
            return k - 1

        ext_run = pick(lambda k: n_ext * max(mean_len - k + 1, 1), 6)
        h_run = pick(lambda k: handle_nt, 6)
        return self.merged(
            max_ext_complement_run=self.max_ext_complement_run if self.max_ext_complement_run is not None else ext_run,
            max_ext_shared_run=self.max_ext_shared_run if self.max_ext_shared_run is not None else ext_run,
            max_handle_complement_run=(self.max_handle_complement_run
                                       if self.max_handle_complement_run is not None else h_run),
            max_handle_shared_run=(self.max_handle_shared_run
                                   if self.max_handle_shared_run is not None else h_run),
        )

    # derived ------------------------------------------------------------
    def gc_bounds(self) -> Tuple[float, float]:
        if self.gc_target is not None:
            return self.gc_target - self.gc_tol, self.gc_target + self.gc_tol
        return self.gc_min, self.gc_max

    def base_bounds(self) -> Tuple[float, float]:
        hi = self.max_base_fraction
        if hi is None:
            hi = 0.40 if len(set(self.alphabet)) >= 4 else 0.55
        return self.min_base_fraction, hi


@dataclass
class ExtSpec:
    """One extension to design (or, if fully specified, to just evaluate)."""

    index: int                    # position in the output
    row: int                      # row of the handle in the input table
    name: str
    handle: str
    direction: str                # "3" (handle+ext) or "5" (ext+handle)
    length: int = 0
    template: Optional[str] = None      # IUPAC template, overrides length (e.g. "TTATACNNNNNNNNN")
    require: Optional[str] = None       # motif that must be present
    require_pos: str = "any"            # start | end | junction | distal | any | <int offset from 5' end>
    overrides: Dict[str, object] = field(default_factory=dict)

    # ---------------------------------------------------------------------
    def validate(self) -> None:
        if self.direction not in ("3", "5"):
            raise ValueError(f"row {self.row}: direction must be 3 or 5, got {self.direction!r}")
        if self.template:
            self.template = expand_template_ok(self.template)
            self.length = len(self.template)
        if self.length <= 0:
            raise ValueError(f"row {self.row}: extension length must be positive")
        if self.require:
            self.require = expand_template_ok(self.require)
            if set(self.require) - set("ACGT"):
                raise ValueError(f"row {self.row}: required motif must be plain ACGT, got {self.require!r}")
            if len(self.require) > self.length:
                raise ValueError(f"row {self.row}: required motif ({len(self.require)} nt) is longer than "
                                 f"the extension ({self.length} nt)")
            if self.template:
                raise ValueError(f"row {self.row}: give either a template or a required motif, not both "
                                 "(put the motif into the template instead)")
            self._resolve_positions()  # raises on bad position

    def is_fixed(self) -> bool:
        """True if nothing is left to design."""
        return bool(self.template) and all(c in "ACGT" for c in self.template)

    def _resolve_positions(self) -> List[int]:
        m, L = len(self.require), self.length
        pos = str(self.require_pos).lower()
        alias = {"start": 0, "end": L - m}
        if self.direction == "3":
            alias.update({"junction": 0, "distal": L - m})
        else:
            alias.update({"junction": L - m, "distal": 0})
        if pos in alias:
            return [alias[pos]]
        if pos == "any":
            return list(range(L - m + 1))
        try:
            off = int(pos)
        except ValueError:
            raise ValueError(f"row {self.row}: bad require_pos {self.require_pos!r} "
                             "(use start/end/junction/distal/any or an integer offset)")
        if not (0 <= off <= L - m):
            raise ValueError(f"row {self.row}: require_pos {off} puts the motif outside the extension")
        return [off]

    def templates(self) -> List[str]:
        """All templates compatible with the spec (several for ``require_pos='any'``)."""
        if self.template:
            return [self.template]
        if not self.require:
            return ["N" * self.length]
        out = []
        for off in self._resolve_positions():
            out.append("N" * off + self.require + "N" * (self.length - off - len(self.require)))
        return out

    def motif_text(self) -> str:
        """Fixed (A/C/G/T) runs of the template - used to waive checks inside required motifs."""
        if self.require:
            return self.require
        if self.template and not self.is_fixed():       # a fully fixed sequence is evaluated, never waived
            return "".join(c if c in "ACGT" else " " for c in self.template)
        return ""
