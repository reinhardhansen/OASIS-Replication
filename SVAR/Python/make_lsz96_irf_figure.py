# make_lsz96_irf_figure.py
# Generates Figures/lsz96_irf_bound.pdf: OASIS and Cholesky monetary-shock IRFs
# with the uniform worst-case band of the exact-minimum result,
# +/- sqrt(2(1 - min_pi [R_pi]_33)) * s_i(h), drawn around the OASIS response.
# The minimum is over all n! = 24 orderings, computed exactly from the
# 2^{n-1} = 8 predecessor sets S (the Cholesky shock labeled j depends on the
# ordering only through S). All eight distinct Cholesky monetary IRFs are
# drawn as thin lines; each lies inside the band by construction.
# Pipeline quantities come from compute_lsz96_bound.py (canonical FRED pipeline).
import io
import contextlib
import itertools
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ns = {"__file__": os.path.join(HERE, "compute_lsz96_bound.py")}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(open(os.path.join(HERE, "compute_lsz96_bound.py")).read(),
                 "lsz", "exec"), ns)

Sigma, C, s = ns["Sigma"], ns["C"], ns["s"]
Astar, Ac = ns["Astar"], ns["Ac"]
A_lags, psi_coeffs, names = ns["A_lags"], ns["psi_coeffs"], ns["names"]
n, j = 4, 2                                   # monetary shock: FFR equation

# ---- exact minimum of [R_pi]_jj over all orderings via predecessor sets S
def sym_sqrt(M):
    w, V = np.linalg.eigh(M)
    return (V * np.sqrt(w)) @ V.T

Ch = sym_sqrt(C)

def R_S(S):
    """[R_S]_jj = corr(u*_j, u^c_{j,S}) from the correlation matrix C."""
    S = list(S)
    if not S:
        return Ch[j, j]
    x = np.linalg.solve(C[np.ix_(S, S)], C[S, j])
    return (Ch[j, j] - Ch[j, S] @ x) / np.sqrt(1.0 - C[j, S] @ x)

others = [k for k in range(n) if k != j]
subsets = [S for r in range(n) for S in itertools.combinations(others, r)]
rmin = min(R_S(S) for S in subsets)
band_coef = np.sqrt(2.0 * (1.0 - rmin))
print(f"min_pi [R_pi]_33 = {rmin:.6f}   band coefficient = {band_coef:.4f}")

# ---- Cholesky rotation for each predecessor set (via one ordering per set)
def chol_A(Sig):
    L = np.linalg.cholesky(Sig)
    return np.linalg.inv(L).T

def A_for_subset(S):
    order = list(S) + [j] + [k for k in others if k not in S]
    Sp = Sigma[np.ix_(order, order)]
    Ap = chol_A(Sp)
    A = np.zeros((n, n))
    A[order, :] = Ap
    A = A[:, np.argsort(order)]
    # sign-normalize the monetary column against the OASIS shock
    Rjj = (np.linalg.inv(Astar) @ A)[j, j]
    A[:, j] *= np.sign(Rjj)
    return A

# ---- impulse responses
H = 20
Psi = psi_coeffs(A_lags, H)
hgrid = np.arange(H + 1)
irf_star = np.array([Psi[h] @ Sigma @ Astar[:, j] for h in hgrid])
irf_low = np.array([Psi[h] @ Sigma @ Ac[:, j] for h in hgrid])
irf_sets = {S: np.array([Psi[h] @ Sigma @ A_for_subset(S)[:, j] for h in hgrid])
            for S in subsets}
s_ih = np.array([np.sqrt(np.diag(Psi[h] @ Sigma @ Psi[h].T)) for h in hgrid])

# ---- figure
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm",
    "font.size": 11, "axes.titlesize": 12,
})
fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.4))
lowerS = tuple(k for k in others if k < j)     # predecessors under (GDP,DEF,FFR,M2)
for i, ax in enumerate(axes.flat):
    ax.fill_between(hgrid, irf_star[:, i] - band_coef * s_ih[:, i],
                    irf_star[:, i] + band_coef * s_ih[:, i],
                    color="0.85", zorder=0,
                    label=("Uniform envelope" if i == 0 else None))
    for S, irf in irf_sets.items():
        if S == lowerS:
            continue
        ax.plot(hgrid, irf[:, i], color="#d9a05b", lw=0.7, ls="--", zorder=1,
                label="Cholesky (other orderings)" if (i == 0 and S == ()) else None)
    ax.plot(hgrid, irf_low[:, i], color="#c55a11", lw=1.3, ls="--", zorder=2,
            label="Cholesky (lower)" if i == 0 else None)
    ax.plot(hgrid, irf_star[:, i], color="#1f4e79", lw=1.4, zorder=3,
            label="OASIS" if i == 0 else None)
    ax.axhline(0.0, color="k", lw=0.5, zorder=1)
    ax.set_title(names[i])
    ax.set_xlim(0, H)
    if i >= 2:
        ax.set_xlabel(r"horizon $h$ (quarters)")
handles, labels = axes[0, 0].get_legend_handles_labels()
order = [labels.index(l) for l in
         ["Uniform envelope", "OASIS",
          "Cholesky (lower)", "Cholesky (other orderings)"]]
axes[0, 1].legend([handles[k] for k in order],
                  [labels[k] for k in order],
                  loc="upper right", fontsize=9, framealpha=0.9)
fig.tight_layout()
out = os.path.join(HERE, "..", "Figures", "lsz96_irf_bound.pdf")
fig.savefig(out, bbox_inches="tight")
print("wrote", os.path.abspath(out))
