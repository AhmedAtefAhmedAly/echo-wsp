import io

import numpy as np

from wsp import textfmt


def test_header():
    assert textfmt.header("T0", (2, 3, 4)) == \
        "T0, shape 2 x 3 x 4: 2 lines of 12 values, dims after the first flattened in C order\n"
    assert textfmt.header("T1", (5,)) == "T1, shape 5: one line\n"
    assert textfmt.header("T2", ()) == "T2, shape scalar: one line\n"


def test_write_rounds_and_round_trips():
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 7
    f = io.StringIO()
    textfmt.write(f, {"T0": a}, decimals=2)
    lines = f.getvalue().splitlines()
    assert "rounded to 2 decimals" in lines[0]
    rows = np.loadtxt(lines[3:5])
    assert rows.shape == (2, 12)
    np.testing.assert_allclose(rows, a.reshape(2, 12), atol=0.005)
