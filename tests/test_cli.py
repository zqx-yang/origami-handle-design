import pandas as pd
import pytest

pytest.importorskip("primer3")

from handledesign.cli import main


def test_cli_roundtrip_with_blank_and_invalid_rows(tmp_path, handles, capsys):
    """Regression for the original script, which crashed on any blank/invalid row even if unselected."""
    names, seqs = list(handles), list(handles.values())
    df = pd.DataFrame({"Name": names[:6] + ["blank", "bad"], "Handle": seqs[:6] + ["", "ACGXNN"]})
    inp, out = tmp_path / "in.csv", tmp_path / "out.csv"
    df.to_csv(inp, index=False)
    rc = main(["design", str(inp), "--column", "Handle", "--rows", "1", "3", "4", "--directions", "3'", "5'", "3",
               "--lengths", "20", "--output", str(out), "--seed", "1", "--quiet", "--optimize-rounds", "0"])
    assert rc == 0
    res = pd.read_csv(out)
    assert list(res["row"]) == [1, 3, 4] and list(res["direction"]) == ["3'", "5'", "3'"]
    for _, r in res.iterrows():
        h, e = r["handle"], r["extension"]
        assert r["full_sequence"] == (h + e if r["direction"] == "3'" else e + h)
        assert r["anti_handle"] != e and r["qc_pass"]
    assert "invalid" in capsys.readouterr().err


def test_cli_name_selection_row_base_and_xlsx(tmp_path, handles):
    pytest.importorskip("openpyxl")
    names = list(handles)[:5]
    df = pd.DataFrame({"Name": names, "Handle": [handles[n] for n in names]})
    inp, out = tmp_path / "in.xlsx", tmp_path / "out.xlsx"
    df.to_excel(inp, index=False)
    assert main(["design", str(inp), "--column", "Handle", "--name-column", "Name", "--rows", names[2], names[0],
                 "--directions", "3", "--lengths", "18", "--output", str(out), "--quiet", "--optimize-rounds", "0"]) == 0
    assert list(pd.read_excel(out)["name"]) == [names[2], names[0]]
    out2 = tmp_path / "o2.csv"
    assert main(["design", str(tmp_path / "in.xlsx"), "--column", "Handle", "--rows", "1", "--row-base", "1",
                 "--directions", "5", "--lengths", "18", "--output", str(out2), "--quiet", "--optimize-rounds", "0"]) == 0
    assert pd.read_csv(out2)["handle"][0] == handles[names[0]]


def test_cli_input_errors_are_clean(tmp_path, table, capsys):
    inp, _ = table
    base = ["design", str(inp), "--column", "Handle", "--output", str(tmp_path / "o.csv"), "--quiet"]
    with pytest.raises(SystemExit):
        main(base + ["--rows", "1", "2", "--directions", "3", "5", "3", "--lengths", "20"])      # list mismatch
    with pytest.raises(SystemExit):
        main(base + ["--rows", "999", "--directions", "3", "--lengths", "20"])                    # row bounds
    with pytest.raises(SystemExit):
        main(base + ["--rows", "1", "--directions", "4", "--lengths", "20"])                      # bad direction
    with pytest.raises(SystemExit):
        main(["design", str(inp), "--column", "Nope", "--rows", "1", "--directions", "3", "--lengths", "20",
              "--output", "x.csv"])                                                              # bad column
    assert main(base + ["--rows", "1", "--directions", "3", "--lengths", "20", "--require", "ACGT",
                        "--require-pos", "30"]) == 1                                              # motif outside


def test_cli_failure_exit_code_and_message(tmp_path, table, capsys):
    inp, _ = table
    rc = main(["design", str(inp), "--column", "Handle", "--rows", "1", "--directions", "3", "--lengths", "20",
               "--gc-min", "0.95", "--gc-max", "1", "--output", str(tmp_path / "o.csv"), "--quiet",
               "--optimize-rounds", "0"])
    assert rc == 2 and "FAILED" in pd.read_csv(tmp_path / "o.csv")["status"].tolist()


def test_cli_spec_file_and_qc_subcommand(tmp_path, table):
    inp, df = table
    n = df["Name"].tolist()
    spec = tmp_path / "spec.csv"
    spec.write_text(f"row,direction,length,require,require_pos,tm_target,tm_tol\n"
                    f"{n[0]},3,22,TTATACATCTA,junction,,\n{n[1]},5,20,,,57,2\n")
    out = tmp_path / "o.csv"
    assert main(["design", str(inp), "--column", "Handle", "--name-column", "Name", "--spec", str(spec),
                 "--output", str(out), "--quiet", "--optimize-rounds", "0"]) == 0
    res = pd.read_csv(out)
    assert res["extension"][0].startswith("TTATACATCTA") and abs(res["tm_C"][1] - 57) <= 2

    # qc: feed the designed extensions back in, plus one deliberately bad sequence
    q = pd.DataFrame({"Name": ["a", "b", "bad"], "Ext": [res["extension"][0], res["extension"][1], "AAAAAAAAAAAAAAAAAAAA"]})
    qin, qout = tmp_path / "q.csv", tmp_path / "qout.csv"
    q.to_csv(qin, index=False)
    assert main(["qc", str(qin), "--column", "Ext", "--name-column", "Name", "--output", str(qout), "--quiet"]) == 0
    qr = pd.read_csv(qout).set_index("name")
    assert not qr.loc["bad", "qc_pass"] and "homopolymer" in qr.loc["bad", "qc_notes"]
