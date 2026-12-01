import pytest

from handledesign.scaffold import Scaffold, read_fasta
from handledesign.seqtools import revcomp
from handledesign.thermo import Conditions, get_backend


def test_planted_hits_both_modes_and_wraparound(scaffold_seq):
    S = scaffold_seq
    sc = Scaffold({"s": S}, k=8)
    ext_mode = "ACG" + revcomp(S[1000:1015]) + "CAT"
    anti_mode = "GGA" + S[2000:2016] + "TCA"
    wrap = "TT" + S[-6:] + S[:10] + "AC"
    for e, mode, minrun in ((ext_mode, "extension", 15), (anti_mode, "anti-handle", 16), (wrap, None, 16)):
        hits = sc.hits(e)
        assert hits and hits[0].exact_run >= minrun
        if mode:
            assert hits[0].mode == mode


def test_linear_scaffold_does_not_wrap(scaffold_seq):
    S = scaffold_seq
    wrap = "TT" + S[-6:] + S[:10] + "AC"
    circ = Scaffold({"s": S}, k=8, circular=True).longest_run(wrap)
    lin = Scaffold({"s": S}, k=8, circular=False).longest_run(wrap)
    assert circ >= 16 and lin < circ


def test_dg_is_strongly_negative_for_planted_hit(scaffold_seq):
    be = get_backend("nn", Conditions())
    e = "ACG" + revcomp(scaffold_seq[500:520]) + "CAT"
    run, dg, hit = Scaffold({"s": scaffold_seq}).screen(e, be)
    assert run >= 20 and dg < -20 and hit.mode == "extension"


def test_read_fasta(tmp_path):
    f = tmp_path / "a.fa"
    f.write_text(">one desc\nACGT\nacgt\n>two\nTTTT\n")
    assert read_fasta(f) == {"one": "ACGTACGT", "two": "TTTT"}
    g = tmp_path / "bad.fa"
    g.write_text(">x\nACGNT\n")
    with pytest.raises(ValueError, match="non-ACGT"):
        read_fasta(g)
