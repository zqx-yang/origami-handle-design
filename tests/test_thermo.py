import random

import pytest

from handledesign.seqtools import revcomp
from handledesign.thermo import Conditions, NNBackend, get_backend, nn_tm


def rs(n, rng):
    return "".join(rng.choice("ACGT") for _ in range(n))


def test_tm_matches_primer3():
    primer3 = pytest.importorskip("primer3")
    c = Conditions()
    rng = random.Random(3)
    for _ in range(40):
        s = rs(rng.randint(12, 30), rng)
        ref = primer3.calc_tm(s, mv_conc=c.mv_mM, dv_conc=c.dv_mM, dntp_conc=c.dntp_mM, dna_conc=c.strand_nM)
        assert abs(nn_tm(s, c) - ref) < 0.5


def test_tm_increases_with_gc_and_length():
    c = Conditions()
    assert nn_tm("GCGCGCGCGCGCGCGC", c) > nn_tm("ATATATATATATATAT", c)
    assert nn_tm("ACGTTGCAAGCTTCGAGCATGC", c) > nn_tm("ACGTTGCAAGCTTCG", c)


@pytest.mark.parametrize("name", ["nn", "primer3", "vienna"])
def test_backends_rank_intended_duplex_above_random(name):
    try:
        b = get_backend(name, Conditions())
    except SystemExit:
        pytest.skip(f"{name} not installed")
    rng = random.Random(4)
    for _ in range(10):
        a, other = rs(20, rng), rs(20, rng)
        intended = b.heterodimer(a, revcomp(a))
        assert intended < -15
        assert b.heterodimer(a, other) > intended + 8
        assert b.hairpin(a) <= 0 and b.homodimer(a) <= 0
        assert b.heterodimer(a, other) == b.heterodimer(other, a)       # symmetric


def test_hairpin_detected():
    b = NNBackend(Conditions())
    assert b.hairpin("GCGCGCAAAAGCGCGC") < b.hairpin("ACTGACTTGACAGTCA") + 0.01
    assert b.hairpin("GCGCGCAAAAGCGCGC") < -1
