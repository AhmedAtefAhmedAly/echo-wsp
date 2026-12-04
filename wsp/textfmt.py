"""Matrix-text format, after the Sparks of Weight-Space Programming logs: per tensor, a header line with
its shape, then one line per row, values rounded to a fixed number of decimals. Tensors with more than
2 dims are written as (first dim, rest flattened in C order)."""
import numpy as np

DEFAULT_DECIMALS = 3


def as_matrix(a):
    return a.reshape(1, -1) if a.ndim <= 1 else a.reshape(a.shape[0], -1)


def header(name, shape):
    dims = " x ".join(map(str, shape)) or "scalar"
    rows, cols = as_matrix(np.empty(shape)).shape
    layout = "one line" if len(shape) <= 1 else f"{rows} lines of {cols} values"
    if len(shape) > 2:
        layout += ", dims after the first flattened in C order"
    return f"{name}, shape {dims}: {layout}\n"


def write(f, arrays, decimals=DEFAULT_DECIMALS):
    """Write {name: ndarray} to an open text file."""
    total = sum(a.size for a in arrays.values())
    f.write(f"Network weights: {len(arrays)} tensors, {total:,} numbers, rounded to {decimals} decimals, "
            f"in the network's storage order.\n\n")
    for name, a in arrays.items():
        f.write(header(name, a.shape))
        np.savetxt(f, as_matrix(a), fmt=f"%.{decimals}f", delimiter=" ")
        f.write("\n")
