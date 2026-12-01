"""Seed-and-extend screening of candidate extensions against scaffold sequence(s).

An extension can interact with the scaffold in two ways, and both are screened:

* **extension mode** - the extension is complementary to a scaffold stretch, so the
  extension itself would hybridise to the scaffold;
* **anti-handle mode** - the extension is *identical* to a scaffold stretch, so the
  anti-handle (reverse complement, the partner strand that you order to bind the
  handle) would hybridise to the scaffold.

Exact k-mer seeds are found with a dictionary index (BLAST-like seeding), extended
into exact runs, and the best few windows are scored thermodynamically with the
selected back-end.  Both strands of a *circular* scaffold are covered by the two
modes above because the index holds the forward strand only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .seqtools import clean, revcomp
from .thermo import ThermoBackend


def read_fasta(path: str | Path) -> Dict[str, str]:
    """Minimal FASTA reader (also accepts a bare sequence file)."""
    records: Dict[str, List[str]] = {}
    name = None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            name = line[1:].split()[0] or f"seq{len(records) + 1}"
            records[name] = []
        else:
            if name is None:
                name = Path(path).stem
                records[name] = []
            records[name].append(line)
    out = {}
    for k, v in records.items():
        seq = clean("".join(v)).replace("U", "T")
        bad = set(seq) - set("ACGT")
        if bad:
            # ambiguous bases would silently break k-mer matching; fail loudly
            raise ValueError(f"scaffold record {k!r} contains non-ACGT characters {sorted(bad)}")
        out[k] = seq
    if not out:
        raise ValueError(f"no sequence found in {path}")
    return out


@dataclass
class ScaffoldHit:
    mode: str          # "extension" or "anti-handle"
    record: str
    window_start: int  # 0-based start of the scored scaffold window
    exact_run: int     # longest exact (Watson-Crick) run found by seed extension
    dg: float = 0.0    # filled in by thermodynamic scoring


class Scaffold:
    def __init__(self, records: Dict[str, str], k: int = 8, circular: bool = True, flank: int = 8):
        self.records = records
        self.k = k
        self.circular = circular
        self.flank = flank
        self.index: Dict[str, List[Tuple[str, int]]] = {}
        for name, seq in records.items():
            n = len(seq)
            last = n if circular else n - k + 1
            ext_seq = seq + seq[: k - 1] if circular else seq
            for i in range(last):
                self.index.setdefault(ext_seq[i:i + k], []).append((name, i))

    # ------------------------------------------------------------------
    def _at(self, rec: str, i: int) -> str:
        s = self.records[rec]
        return s[i % len(s)] if self.circular else (s[i] if 0 <= i < len(s) else "")

    def window(self, rec: str, start: int, end: int) -> str:
        s = self.records[rec]
        n = len(s)
        if self.circular:
            if end - start >= n:
                return s
            a, b = start % n, (start % n) + (end - start)
            return (s + s)[a:b]
        return s[max(0, start):min(n, end)]

    def _run(self, ext: str, off: int, rec: str, pos: int, mode: str) -> int:
        """Exact-match run length containing the seed (ext[off:off+k] <-> scaffold pos)."""
        k = self.k
        if mode == "anti-handle":      # identical stretch: ext[off+t] == S[pos+t]
            left = right = 0
            while off - left - 1 >= 0 and ext[off - left - 1] == self._at(rec, pos - left - 1):
                left += 1
            while off + k + right < len(ext) and ext[off + k + right] == self._at(rec, pos + k + right):
                right += 1
            return k + left + right
        # extension mode: ext[off+t] pairs with S[pos+k-1-t] (antiparallel)
        comp = str.maketrans("ACGT", "TGCA")
        left = right = 0
        while off - left - 1 >= 0 and ext[off - left - 1].translate(comp) == self._at(rec, pos + k + left):
            left += 1
        while off + k + right < len(ext) and ext[off + k + right].translate(comp) == self._at(rec, pos - 1 - right):
            right += 1
        return k + left + right

    def hits(self, ext: str) -> List[ScaffoldHit]:
        """All seed hits, extended to exact runs, one entry per (mode, record, window)."""
        k, L = self.k, len(ext)
        found: Dict[Tuple[str, str, int], ScaffoldHit] = {}
        for off in range(L - k + 1):
            u = ext[off:off + k]
            for pos_rec in self.index.get(u, ()):                       # anti-handle mode
                rec, pos = pos_rec
                start = pos - off - self.flank
                key = ("anti-handle", rec, start)
                run = self._run(ext, off, rec, pos, "anti-handle")
                if key not in found or found[key].exact_run < run:
                    found[key] = ScaffoldHit("anti-handle", rec, start, run)
            for rec, pos in self.index.get(revcomp(u), ()):              # extension mode
                start = pos + k + off - L - self.flank
                key = ("extension", rec, start)
                run = self._run(ext, off, rec, pos, "extension")
                if key not in found or found[key].exact_run < run:
                    found[key] = ScaffoldHit("extension", rec, start, run)
        return sorted(found.values(), key=lambda h: -h.exact_run)

    def longest_run(self, ext: str) -> int:
        hs = self.hits(ext)
        return hs[0].exact_run if hs else 0

    def screen(self, ext: str, backend: Optional[ThermoBackend] = None,
               max_windows: int = 4) -> Tuple[int, float, Optional[ScaffoldHit]]:
        """Return (longest exact run, worst dG, worst hit).  dG is 0.0 if no backend given."""
        hs = self.hits(ext)
        if not hs:
            return 0, 0.0, None
        longest = hs[0].exact_run
        worst, worst_hit = 0.0, None
        if backend is not None:
            L = len(ext)
            anti = revcomp(ext)
            for h in hs[:max_windows]:
                w = self.window(h.record, h.window_start, h.window_start + L + 2 * self.flank)
                if not w:
                    continue
                h.dg = backend.heterodimer(ext if h.mode == "extension" else anti, w)
                if h.dg < worst:
                    worst, worst_hit = h.dg, h
        return longest, worst, worst_hit
