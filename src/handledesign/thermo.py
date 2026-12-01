"""Thermodynamic back-ends.

All back-ends expose the same four calls and report free energies in kcal/mol
(negative = favourable, 0.0 = no stable structure found):

* ``hairpin(seq)``      – best intramolecular structure
* ``homodimer(seq)``    – seq with a second copy of itself
* ``heterodimer(a, b)`` – a with b
* ``tm(seq)``           – melting temperature of the duplex ``seq : revcomp(seq)``

Back-ends
---------
``primer3``  (default when ``primer3-py`` is installed)
    Nearest-neighbour model with explicit mono/divalent salt; fast (~0.1 ms per
    dimer).  Hairpin/homodimer are limited to 60 nt by primer3.
``vienna``   ViennaRNA with the Mathews-2004 DNA parameters; no length limit
    (Mg2+ is folded into an effective monovalent concentration).
``nupack``   NUPACK 4 (needs a separately licensed install).  **Experimental -
    written against the documented API but not tested in this repository's CI.**
``nn``       Pure-Python fallback: best *perfectly matched* helix (no mismatches or
    bulges) scored with SantaLucia-1998 parameters.  Approximate, but has no
    dependencies and is useful for smoke tests.

Energies from different back-ends are **not interchangeable**; thresholds should
be chosen per back-end (the defaults are calibrated for ``primer3``).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Tuple

from .seqtools import revcomp

R_CAL = 1.9872  # cal / (mol K)


@dataclass(frozen=True)
class Conditions:
    """Experimental conditions used for every thermodynamic calculation."""

    temp_c: float = 25.0       # evaluation temperature for free energies
    mv_mM: float = 50.0        # monovalent cations (Na+/K+/Tris+)
    dv_mM: float = 12.5        # Mg2+ (typical origami folding buffer)
    dntp_mM: float = 0.0
    strand_nM: float = 1000.0  # total strand concentration for Tm

    @property
    def na_eq_M(self) -> float:
        """Effective monovalent concentration (von Ahsen et al. 2001), in mol/L."""
        div = max(self.dv_mM - self.dntp_mM, 0.0)
        return (self.mv_mM + 120.0 * math.sqrt(div)) / 1000.0


# SantaLucia 1998 unified nearest-neighbour parameters: dH (kcal/mol), dS (cal/mol/K)
_NN: Dict[str, Tuple[float, float]] = {
    "AA": (-7.9, -22.2), "TT": (-7.9, -22.2),
    "AT": (-7.2, -20.4),
    "TA": (-7.2, -21.3),
    "CA": (-8.5, -22.7), "TG": (-8.5, -22.7),
    "GT": (-8.4, -22.4), "AC": (-8.4, -22.4),
    "CT": (-7.8, -21.0), "AG": (-7.8, -21.0),
    "GA": (-8.2, -22.2), "TC": (-8.2, -22.2),
    "CG": (-10.6, -27.2),
    "GC": (-9.8, -24.4),
    "GG": (-8.0, -19.9), "CC": (-8.0, -19.9),
}
_INIT_GC = (0.1, -2.8)
_INIT_AT = (2.3, 4.1)
_SYM = (0.0, -1.4)


def _duplex_dh_ds(seq: str, self_comp: bool) -> Tuple[float, float]:
    dh = ds = 0.0
    for i in range(len(seq) - 1):
        h, s = _NN[seq[i:i + 2]]
        dh += h
        ds += s
    for end in (seq[0], seq[-1]):
        h, s = _INIT_GC if end in "GC" else _INIT_AT
        dh += h
        ds += s
    if self_comp:
        dh += _SYM[0]
        ds += _SYM[1]
    return dh, ds


def nn_duplex_dg(seq: str, cond: Conditions) -> float:
    """dG (kcal/mol) at ``cond.temp_c`` of the perfect helix ``seq : revcomp(seq)``
    (salt-corrected SantaLucia 1998; helix initiation included)."""
    if len(seq) < 2:
        return 0.0
    dh, ds = _duplex_dh_ds(seq, seq == revcomp(seq))
    ds += 0.368 * (len(seq) - 1) * math.log(cond.na_eq_M)
    return dh - (cond.temp_c + 273.15) * ds / 1000.0


def nn_tm(seq: str, cond: Conditions) -> float:
    """Tm (deg C) of the duplex ``seq : revcomp(seq)`` at ``cond.strand_nM`` total strand."""
    sc = seq == revcomp(seq)
    dh, ds = _duplex_dh_ds(seq, sc)
    ds += 0.368 * (len(seq) - 1) * math.log(cond.na_eq_M)
    ct = cond.strand_nM * 1e-9
    x = 1.0 if sc else 4.0
    return dh * 1000.0 / (ds + R_CAL * math.log(ct / x)) - 273.15


# hairpin-loop initiation dG37 (SantaLucia & Hicks 2004), kcal/mol
_LOOP = {3: 3.5, 4: 3.5, 5: 3.3, 6: 4.0, 7: 4.2, 8: 4.3, 9: 4.5}


def _loop_penalty(n: int) -> float:
    if n in _LOOP:
        return _LOOP[n]
    return 4.5 + 1.75 * R_CAL / 1000.0 * 310.15 * math.log(n / 9.0)


class ThermoBackend:
    name = "base"

    def __init__(self, cond: Conditions | None = None):
        self.cond = cond or Conditions()

    # -- API -----------------------------------------------------------
    def hairpin(self, seq: str) -> float:  # pragma: no cover - interface
        raise NotImplementedError

    def homodimer(self, seq: str) -> float:  # pragma: no cover - interface
        raise NotImplementedError

    def heterodimer(self, a: str, b: str) -> float:  # pragma: no cover - interface
        raise NotImplementedError

    def tm(self, seq: str) -> float:
        return nn_tm(seq, self.cond)

    def target_dg(self, seq: str) -> float:
        """dG of the *intended* duplex seq : revcomp(seq) as seen by this back-end."""
        return self.heterodimer(seq, revcomp(seq))


# --------------------------------------------------------------------------
class NNBackend(ThermoBackend):
    """Dependency-free approximation: best perfectly matched helix / stem."""

    name = "nn"

    def __init__(self, cond=None):
        super().__init__(cond)
        self._het = lru_cache(maxsize=200_000)(self._het_raw)
        self._hp = lru_cache(maxsize=50_000)(self._hp_raw)

    def _het_raw(self, a: str, b: str) -> float:
        rb = revcomp(b)
        la, lb = len(a), len(rb)
        best = 0.0
        # maximal identical runs between a and revcomp(b) == complementary helices
        for off in range(-(lb - 1), la):
            run_start = None
            for i in range(max(0, off), min(la, lb + off) + 1):
                j = i - off
                ok = i < la and j < lb and 0 <= j and a[i] == rb[j]
                if ok and run_start is None:
                    run_start = i
                if (not ok) and run_start is not None:
                    if i - run_start >= 3:
                        dg = nn_duplex_dg(a[run_start:i], self.cond)
                        if dg < best:
                            best = dg
                    run_start = None
        return best

    def _hp_raw(self, seq: str) -> float:
        n = len(seq)
        best = 0.0
        for i in range(n):
            for stem in range(3, 12):
                if i + stem > n:
                    break
                left = seq[i:i + stem]
                rc = revcomp(left)
                for loop in range(3, 10):
                    j = i + stem + loop
                    if j + stem > n:
                        break
                    if seq[j:j + stem] == rc:
                        dg = nn_duplex_dg(left, self.cond) + _loop_penalty(loop)
                        if dg < best:
                            best = dg
        return best

    def hairpin(self, seq):
        return self._hp(seq)

    def homodimer(self, seq):
        return self.heterodimer(seq, seq)

    def heterodimer(self, a, b):
        return self._het(a, b) if a <= b else self._het(b, a)


# --------------------------------------------------------------------------
class Primer3Backend(ThermoBackend):
    name = "primer3"

    def __init__(self, cond=None):
        super().__init__(cond)
        import primer3  # noqa: F401  (raises ImportError if missing)

        self._p3 = primer3
        self._fallback: ThermoBackend | None = None
        self._kw = dict(
            mv_conc=self.cond.mv_mM, dv_conc=self.cond.dv_mM,
            dntp_conc=self.cond.dntp_mM, dna_conc=self.cond.strand_nM,
            temp_c=self.cond.temp_c,
        )
        self._het = lru_cache(maxsize=500_000)(self._het_raw)
        self._hp = lru_cache(maxsize=50_000)(self._hp_raw)

    def _long_fallback(self) -> ThermoBackend:
        if self._fallback is None:
            try:
                self._fallback = ViennaBackend(self.cond)
            except ImportError:
                self._fallback = NNBackend(self.cond)
            warnings.warn(
                "primer3 cannot score sequences >60 nt; falling back to "
                f"'{self._fallback.name}' for those (energies are not directly comparable)",
                stacklevel=3,
            )
        return self._fallback

    def _hp_raw(self, seq):
        if len(seq) > 60:
            return self._long_fallback().hairpin(seq)
        r = self._p3.calc_hairpin(seq, **self._kw)
        return min(0.0, r.dg / 1000.0) if r.structure_found else 0.0

    def _het_raw(self, a, b):
        if len(a) > 60 and len(b) > 60:
            return self._long_fallback().heterodimer(a, b)
        r = self._p3.calc_heterodimer(a, b, **self._kw)
        return min(0.0, r.dg / 1000.0) if r.structure_found else 0.0

    def hairpin(self, seq):
        return self._hp(seq)

    def homodimer(self, seq):
        return self.heterodimer(seq, seq)

    def heterodimer(self, a, b):
        return self._het(a, b) if a <= b else self._het(b, a)


# --------------------------------------------------------------------------
class ViennaBackend(ThermoBackend):
    name = "vienna"

    def __init__(self, cond=None):
        super().__init__(cond)
        import RNA

        self._RNA = RNA
        RNA.params_load_DNA_Mathews2004()
        md = RNA.md()
        md.temperature = self.cond.temp_c
        try:
            md.salt = self.cond.na_eq_M
        except AttributeError:  # ViennaRNA < 2.6
            pass
        self._md = md
        self._mfe = lru_cache(maxsize=50_000)(self._mfe_raw)
        self._het = lru_cache(maxsize=200_000)(self._het_raw)

    def _mfe_raw(self, seq: str) -> float:
        return self._RNA.fold_compound(seq, self._md).mfe()[1]

    def _het_raw(self, a: str, b: str) -> float:
        fc = self._RNA.fold_compound(a + "&" + b, self._md)
        e = fc.mfe_dimer()[1]
        return min(0.0, e - self._mfe(a) - self._mfe(b))

    def hairpin(self, seq):
        return min(0.0, self._mfe(seq))

    def homodimer(self, seq):
        return self.heterodimer(seq, seq)

    def heterodimer(self, a, b):
        return self._het(a, b) if a <= b else self._het(b, a)


# --------------------------------------------------------------------------
class NupackBackend(ThermoBackend):
    """EXPERIMENTAL - requires ``nupack`` (https://nupack.org, free academic licence).

    Interaction energy = MFE(complex) - MFE(monomer a) - MFE(monomer b) using the
    ``dna04`` parameter set.  Written against NUPACK 4's documented ``mfe`` API but
    **not exercised by this repository's tests** - please validate against your
    own NUPACK calls before relying on it.
    """

    name = "nupack"

    def __init__(self, cond=None):
        super().__init__(cond)
        import nupack  # noqa: F401

        self._nu = nupack
        self._model = nupack.Model(
            material="dna", celsius=self.cond.temp_c,
            sodium=self.cond.mv_mM / 1000.0, magnesium=self.cond.dv_mM / 1000.0,
        )
        self._mfe = lru_cache(maxsize=100_000)(self._mfe_raw)

    def _mfe_raw(self, *seqs: str) -> float:
        nu = self._nu
        strands = [nu.Strand(s, name=f"s{i}") for i, s in enumerate(seqs)]
        res = nu.mfe(strands=strands, model=self._model)
        return float(res[0].energy)

    def hairpin(self, seq):
        return min(0.0, self._mfe(seq))

    def homodimer(self, seq):
        return self.heterodimer(seq, seq)

    def heterodimer(self, a, b):
        if a > b:
            a, b = b, a
        return min(0.0, self._mfe(a, b) - self._mfe(a) - self._mfe(b))


# --------------------------------------------------------------------------
_BACKENDS = {"primer3": Primer3Backend, "vienna": ViennaBackend,
             "nupack": NupackBackend, "nn": NNBackend}


def get_backend(name: str = "auto", cond: Conditions | None = None) -> ThermoBackend:
    """Instantiate a back-end; ``auto`` = primer3 -> vienna -> nn."""
    if name == "auto":
        for cand in ("primer3", "vienna"):
            try:
                return _BACKENDS[cand](cond)
            except ImportError:
                continue
        warnings.warn("neither primer3-py nor ViennaRNA found; using the approximate "
                      "pure-Python 'nn' back-end (pip install 'handledesign[thermo]')")
        return NNBackend(cond)
    if name not in _BACKENDS:
        raise ValueError(f"unknown back-end {name!r}; choose from auto, {', '.join(_BACKENDS)}")
    try:
        return _BACKENDS[name](cond)
    except ImportError as e:
        raise SystemExit(f"back-end '{name}' requested but its package is not installed ({e})")
