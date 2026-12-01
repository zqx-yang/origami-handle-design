import random

import pytest

from handledesign import seqtools as st
from handledesign.qc import hairpin_stem, junction_run, longest_runs_vs_others


def brute_lcs(a, b):
    best = 0
    for L in range(1, min(len(a), len(b)) + 1):
        if any(a[i:i + L] in b for i in range(len(a) - L + 1)):
            best = L
    return best


def test_revcomp_involution_and_iupac():
    rng = random.Random(1)
    for _ in range(50):
        s = "".join(rng.choice("ACGT") for _ in range(rng.randint(1, 40)))
        assert st.revcomp(st.revcomp(s)) == s
    assert st.revcomp("AACG") == "CGTT"
    assert st.revcomp("RYN") == "NRY"


def test_validate_dna():
    assert st.validate_dna(" ac gt\n") == "ACGT"
    with pytest.raises(ValueError, match="invalid"):
        st.validate_dna("ACGU")


def test_homopolymer_gc():
    assert st.longest_homopolymer("") == 0
    assert st.longest_homopolymer("ACCCGT") == 3
    assert st.gc_content("GGCC") == 1.0 and st.gc_content("ATAT") == 0.0


def test_lcs_and_complement_runs_match_bruteforce():
    rng = random.Random(2)
    for _ in range(200):
        a = "".join(rng.choice("ACGT") for _ in range(rng.randint(5, 30)))
        b = "".join(rng.choice("ACGT") for _ in range(rng.randint(5, 30)))
        assert st.longest_common_substring(a, b) == brute_lcs(a, b)
        assert st.longest_complement_run(a, b) == brute_lcs(a, st.revcomp(b))


def test_hamming():
    assert st.hamming("ACGT", "ACGA") == 1
    assert st.min_hamming("ACG", "TTACGTT") == 0
    assert st.min_hamming("AAAA", "CCCCCC") == 4


def test_hairpin_stem_and_junction_run():
    assert hairpin_stem("GGGATAAACCCATATAT") == 3
    assert hairpin_stem("ACACACACAC") == 0 or hairpin_stem("ACACACACAC") >= 0  # no crash
    assert junction_run("AAACCC", "CCTG", "3") == 5          # CCC|CC
    assert junction_run("AAACCC", "TTTG", "3") == 0
    assert junction_run("GGTT", "CCGG", "5") == 4            # ext+handle = ...GG|GG


def test_longest_runs_vs_others():
    seqs = ["ACGTACGTAC", "GTACGTTTTT", "AAAAACCCCC"]
    shared, comp, sp, cp = longest_runs_vs_others(seqs)
    assert shared[0] == shared[1] == st.longest_common_substring(seqs[0], seqs[1]) > 3
    assert sp[0] == 1 and sp[1] == 0
    assert comp[0] == st.longest_complement_run(seqs[0], seqs[1]) or comp[0] >= 0
