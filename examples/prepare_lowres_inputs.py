"""Create low-resolution quick-test inputs from the full demo matrices.

This script is only needed when regenerating files under examples/data.
Run it from the repository root:

    python examples/prepare_lowres_inputs.py
"""

from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parent / "data"

FAA_SOURCE = ROOT / "faa_matrix_22_19_157_160.txt"
SHIP_SOURCE = ROOT / "ship_matrix_22_19_157_160.txt"
FAA_OUTPUT = DATA_DIR / "faa_lowres_45x45.txt"
SHIP_OUTPUT = DATA_DIR / "ship_lowres_45x45.txt"


def block_mean(matrix, row_block, col_block):
    rows, cols = matrix.shape
    if rows % row_block or cols % col_block:
        raise ValueError("Input matrix dimensions must be divisible by block size.")

    return matrix.reshape(
        rows // row_block,
        row_block,
        cols // col_block,
        col_block,
    ).mean(axis=(1, 3))


def nonzero_block_mean(matrix, row_block, col_block):
    rows, cols = matrix.shape
    if rows % row_block or cols % col_block:
        raise ValueError("Input matrix dimensions must be divisible by block size.")

    out_rows = rows // row_block
    out_cols = cols // col_block
    output = np.zeros((out_rows, out_cols), dtype=float)
    blocks = matrix.reshape(out_rows, row_block, out_cols, col_block)

    for row in range(out_rows):
        for col in range(out_cols):
            values = blocks[row, :, col, :].ravel()
            values = values[values != 0]
            if values.size:
                output[row, col] = values.mean()

    return output


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    faa_matrix = np.loadtxt(FAA_SOURCE)
    ship_grid = np.loadtxt(SHIP_SOURCE)

    faa_lowres = block_mean(faa_matrix, row_block=4, col_block=4)
    ship_lowres = nonzero_block_mean(ship_grid, row_block=16, col_block=16)

    np.savetxt(FAA_OUTPUT, faa_lowres, fmt="%.6f")
    np.savetxt(SHIP_OUTPUT, ship_lowres, fmt="%.6f")

    print(f"Saved {FAA_OUTPUT} with shape {faa_lowres.shape}")
    print(
        f"Saved {SHIP_OUTPUT} with shape {ship_lowres.shape} "
        f"and {(ship_lowres != 0).sum()} control cells"
    )


if __name__ == "__main__":
    main()
