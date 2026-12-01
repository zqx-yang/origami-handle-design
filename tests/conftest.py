import random

import pandas as pd
import pytest


def rand_seq(n, rng):
    return "".join(rng.choice("ACGT") for _ in range(n))


@pytest.fixture(scope="session")
def handles():
    rng = random.Random(11)
    return {f"S{i:03d}": rand_seq(32, rng) for i in range(1, 41)}


@pytest.fixture
def table(tmp_path, handles):
    df = pd.DataFrame({"Name": list(handles), "Handle": list(handles.values())})
    p = tmp_path / "in.csv"
    df.to_csv(p, index=False)
    return p, df


@pytest.fixture(scope="session")
def scaffold_seq():
    rng = random.Random(5)
    return rand_seq(3000, rng)
