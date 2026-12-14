# iq2llr

Paired hard-bit (`bool`) and kerneled IQ (`complex128`) syndrome sampling on IBM QPUs using `qiskit_ibm_runtime.Executor` (`QuantumProgram(..., meas_level="both")`) for soft-decoded repetition codes.

![Per-qubit IQ readout on ibm_marrakesh (d=3, r=3, 32 shots)](docs/img/iq.png)

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Inspect the included 32-shot QPU artifact
python viz.py data/marrakesh_d3_r3.npz

# 2. Or re-fetch / generate a new dataset
python qpu_sample.py --fetch dcfldgfamn1s73at2ngg --out data/marrakesh_d3_r3.npz
python qpu_sample.py --d 3 --r 3 --shots 512 --out data/run.npz
```

## `.npz` Schema

For a distance-$d$, $r$-round bit-flip repetition code (`shots` shots):

| Key | Shape | Dtype | Description |
| --- | --- | --- | --- |
| `syn_{t}` | `(shots, d - 1)` | `bool` | Hardware-classified ancilla bits, round `t` (`0 <= t < r`) |
| `syn_{t}_iq` | `(shots, d - 1)` | `complex128` | Kerneled IQ samples, round `t` |
| `readout` | `(shots, d)` | `bool` | Hardware-classified final data bits |
| `readout_iq` | `(shots, d)` | `complex128` | Kerneled IQ samples, final data readout |
| `layout` *(optional)* | `(2d - 1,)` | `int64` | Physical qubit indices `[data..., anc...]` |

*(If `|0...0⟩` / `|1...1⟩` calibration items are included in the `QuantumProgram`, they are stored under `cal0_*` and `cal1_*` with the same shapes.)*

## Sample Run Metadata
* **Backend:** `ibm_marrakesh`
* **Job ID:** `dcfldgfamn1s73at2ngg`
* **Physical layout (`[data..., anc...]`):** `[125, 123, 143, 124, 136]`
* **Circuit:** `d=3`, `r=3`, `shots=32`, mid-circuit ancilla `reset`, `optimization_level=3`

## Next Steps
1. Add `|0...0⟩` and `|1...1⟩` calibration items on the same physical layout to fit per-qubit 2D Gaussians $`(\mu_0, \Sigma_0)`$ and $`(\mu_1, \Sigma_1)`$.
2. Compute per-measurement $\text{LLR}(z)$ and $P(1 \mid z)$ for `512`–`2048` shots (both $`|0_L\rangle`$ and $`|1_L\rangle`$).
3. Benchmark soft-weighted MWPM / BP against hard-threshold decoding.
