"""Plain-Python sequence utilities (no third-party dependencies)."""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Set

DNA = "ACGT"

#: IUPAC nucleotide codes -> allowed bases
IUPAC: Dict[str, str] = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT",
}

_RC = str.maketrans("ACGTRYSWKMBDHVN", "TGCAYRSWMKVHDBN")


def clean(seq: str) -> str:
    """Strip whitespace and upper-case a sequence."""
    return re.sub(r"\s+", "", str(seq)).upper()


def validate_dna(seq: str, what: str = "sequence", alphabet: str = DNA) -> str:
    """Return the cleaned sequence or raise ``ValueError`` naming the bad characters."""
    s = clean(seq)
    bad = sorted(set(s) - set(alphabet))
    if bad:
        raise ValueError(f"{what} contains invalid character(s) {bad}: {s!r}")
    return s


def revcomp(seq: str) -> str:
    """Reverse complement (also understands IUPAC codes)."""
    return seq.translate(_RC)[::-1]


def gc_content(seq: str) -> float:
    return (seq.count("G") + seq.count("C")) / len(seq) if seq else 0.0


def longest_homopolymer(seq: str) -> int:
    """Length of the longest single-base run (0 for the empty string)."""
    best = cur = 0
    prev = ""
    for ch in seq:
        cur = cur + 1 if ch == prev else 1
        prev = ch
        if cur > best:
            best = cur
    return best


def base_fractions(seq: str) -> Dict[str, float]:
    n = len(seq) or 1
    return {b: seq.count(b) / n for b in DNA}


def kmers(seq: str, k: int) -> Set[str]:
    if k <= 0 or len(seq) < k:
        return set()
    return {seq[i:i + k] for i in range(len(seq) - k + 1)}


def longest_common_substring(a: str, b: str) -> int:
    """Length of the longest identical contiguous stretch shared by ``a`` and ``b``."""
    if not a or not b:
        return 0
    best = 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                v = prev[j - 1] + 1
                cur[j] = v
                if v > best:
                    best = v
        prev = cur
    return best


def longest_complement_run(a: str, b: str) -> int:
    """Longest contiguous Watson-Crick complementary stretch between ``a`` and ``b``
    (antiparallel; i.e. longest substring of ``a`` whose reverse complement is in ``b``)."""
    return longest_common_substring(a, revcomp(b))


def self_complement_run(seq: str) -> int:
    return longest_complement_run(seq, seq)


def hamming(a: str, b: str) -> int:
    if len(a) != len(b):
        raise ValueError("hamming() needs equal-length sequences")
    return sum(x != y for x, y in zip(a, b))


def min_hamming(a: str, b: str) -> int:
    """Minimum Hamming distance over all ungapped alignments in which the shorter
    sequence lies fully inside the longer one (plain Hamming for equal length)."""
    if len(a) > len(b):
        a, b = b, a
    if not a:
        return 0
    return min(hamming(a, b[i:i + len(a)]) for i in range(len(b) - len(a) + 1))


def find_motifs(seq: str, motifs: Iterable[str]) -> List[str]:
    """Motifs occurring in ``seq`` on either strand (returned as given)."""
    hits = []
    for m in motifs:
        if m and (m in seq or revcomp(m) in seq):
            hits.append(m)
    return hits


def expand_template_ok(template: str) -> str:
    t = clean(template)
    bad = sorted(set(t) - set(IUPAC))
    if bad:
        raise ValueError(f"template contains non-IUPAC character(s) {bad}: {template!r}")
    return t


def matches_template(seq: str, template: str) -> bool:
    return len(seq) == len(template) and all(s in IUPAC[t] for s, t in zip(seq, template))
