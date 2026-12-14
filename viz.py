import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def load(path: str):
    data = np.load(path)
    print("Keys:", list(data.keys()))
    for k, v in data.items():
        print(f"  {k!r}: shape={v.shape}, dtype={v.dtype}, sample[0]={v[0]!r}")

    syn_keys = sorted(
        (k for k in data.files if k.startswith("syn_") and not k.endswith("_iq")),
        key=lambda s: int(s.split("_")[1]),
    )
    syn = np.stack([data[k] for k in syn_keys], axis=1)          # (shots, r, d-1)
    syn_iq = np.stack([data[f"{k}_iq"] for k in syn_keys], axis=1)
    readout = data["readout"]                                    # (shots, d)
    readout_iq = data["readout_iq"]
    return syn, syn_iq, readout, readout_iq


def syndrome(syn: np.ndarray, readout: np.ndarray):
    # Append final Z_i Z_{i+1} parities computed from data readout
    final_par = readout[:, :-1] ^ readout[:, 1:]                 # (shots, d-1)
    meas = np.concatenate([syn, final_par[:, None, :]], axis=1)  # (shots, r+1, d-1)

    # Detection events: compare round 0 against |0...0>, then XOR consecutive rounds
    det = np.empty_like(meas)
    det[:, 0] = meas[:, 0]
    det[:, 1:] = meas[:, 1:] ^ meas[:, :-1]

    def fmt(arr_3d, one_char):
        lines = []
        for shot in arr_3d:
            # Round-by-round groups separated by spaces, e.g. "__ 1_ 1_ 1_"
            rounds = ["".join(one_char if b else "_" for b in rnd) for rnd in shot]
            lines.append(" ".join(rounds))
        return "\n".join(lines)

    print("\nstabilizer measurements (syn_0 ... syn_{r-1} | readout_parity):")
    print(fmt(meas, "1"))
    print("\ndetection events:")
    print(fmt(det, "!"))


def plot_iq(syn: np.ndarray, syn_iq: np.ndarray, readout: np.ndarray, readout_iq: np.ndarray, impath: Path = None):
    shots, r, n_anc = syn.shape
    n_data = readout.shape[1]
    total_plots = n_anc + n_data

    fig, axes = plt.subplots(1, total_plots, figsize=(3.6 * total_plots, 3.6))
    if total_plots == 1:
        axes = [axes]

    def scatter_qubit(ax, iq_1d, bits_1d, title):
        iq_m = iq_1d / 1e6  # scale down ~1e8-1e9 values for cleaner axis ticks
        m0 = ~bits_1d
        m1 = bits_1d
        ax.scatter(iq_m[m0].real, iq_m[m0].imag, s=22, alpha=0.8, label="0")
        ax.scatter(iq_m[m1].real, iq_m[m1].imag, s=22, alpha=0.8, label="1")
        ax.set_title(title)
        ax.set_xlabel("I (x1e6)")
        ax.set_ylabel("Q (x1e6)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    for i in range(n_anc):
        scatter_qubit(
            axes[i],
            syn_iq[:, :, i].ravel(),
            syn[:, :, i].ravel(),
            f"anc[{i}] ({r} rounds)",
        )

    for j in range(n_data):
        scatter_qubit(
            axes[n_anc + j],
            readout_iq[:, j],
            readout[:, j],
            f"data[{j}] (final)",
        )

    fig.tight_layout()
    if impath:
        fig.savefig(impath, bbox_inches="tight")
    else:
        plt.show()


def fit_qubit_iq(iq0: np.ndarray, iq1: np.ndarray, reg: float = 1e-6):
    """Fit 2D Gaussian parameters for one qubit from 1D complex |0> and |1> IQ arrays."""
    def stats(iq):
        xy = np.column_stack([iq.real, iq.imag])
        mu = xy.mean(axis=0)
        cov = np.cov(xy, rowvar=False)
        # Tiny ridge for numerical stability on small shot counts
        cov = cov + reg * np.trace(cov) * np.eye(2)
        return mu, cov

    mu0, cov0 = stats(iq0)
    mu1, cov1 = stats(iq1)
    return (mu0, cov0), (mu1, cov1)


def llr_and_prob(iq: np.ndarray, params0, params1):
    """Compute LLR = log P(z|1)/P(z|0) and P(1|z) for complex IQ array of any shape."""
    shape = iq.shape
    xy = np.column_stack([iq.ravel().real, iq.ravel().imag])

    def log_quad(xy, mu, cov):
        diff = xy - mu
        inv_cov = np.linalg.inv(cov)
        sign, logdet = np.linalg.slogdet(cov)
        maha2 = np.einsum("ni,ij,nj->n", diff, inv_cov, diff)
        return logdet + maha2

    lq0 = log_quad(xy, *params0)
    lq1 = log_quad(xy, *params1)
    llr = 0.5 * (lq0 - lq1)
    p1 = 1.0 / (1.0 + np.exp(-np.clip(llr, -50.0, 50.0)))
    return llr.reshape(shape), p1.reshape(shape)


def _parse_args():
    p = argparse.ArgumentParser(description="Inspect and plot repetition-code .npz data.")
    p.add_argument("path", nargs="?", default="data/rep_d3_r3.npz", help="Path to .npz file")
    p.add_argument("-o", "--out", type=Path, default=None, help="Optional output image path")
    return p.parse_args()


def main():
    args = _parse_args()
    syn, syn_iq, readout, readout_iq = load(args.path)
    syndrome(syn, readout)
    plot_iq(syn, syn_iq, readout, readout_iq, args.out)


if __name__ == "__main__":
    main()
