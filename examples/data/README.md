# Low-Resolution Example Inputs

These files are derived from the full demo matrices in the repository root:

- `faa_lowres_45x45.txt`: 4 x 4 block average of
  `faa_matrix_22_19_157_160.txt`.
- `ship_lowres_45x45.txt`: 16 x 16 nonzero block mean of
  `ship_matrix_22_19_157_160.txt`, with `0` retained for cells without
  shipborne control observations.

Regenerate them with:

```bash
python examples/prepare_lowres_inputs.py
```
