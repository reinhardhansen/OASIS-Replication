# lsz96_mbb.py
# Moving-block-bootstrap intervals for the LSZ96 case study (Table 3 quantities).
# Pipeline identical to compute_lsz96_bound.py / the Julia notebook cells:
# VAR(4) with constant, (GDP, DEF, FFR, M2), 1959Q1-2018Q4, FRED data,
# Sigma = res'res/(T-k). MBB: overlapping residual blocks with Jentsch-Lunsford
# centering, series rebuilt from point-estimate coefficients, VAR re-estimated
# per draw. These statistics are smooth functions of the innovation covariance,
# for which the wild bootstrap is invalid (Bruggemann-Jentsch-Trenkler 2016)
# and the MBB is valid (Jentsch-Lunsford 2019, 2022).
import io
import contextlib
import itertools
import numpy as np

NBOOT = 5000
SEED = 19421021               # Christopher Sims's birthday
JMON = 2                       # monetary shock: FFR equation

ns = {"__file__": "compute_lsz96_bound.py"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(open("compute_lsz96_bound.py").read(), "lsz", "exec"), ns)

X, qtr, P = ns["X"], ns["qtr"], ns["P"]
START, END = ns["START"], ns["END"]
in_window = ns["in_window"]

idx = [i for i, q in enumerate(qtr) if in_window(q, START, END)]
idx = [i for i in idx if i - P >= 0]
Y0 = X[idx]
Z0 = np.column_stack([np.ones(len(idx))] +
                     [X[[i - l for i in idx]] for l in range(1, P + 1)])
B0 = np.linalg.lstsq(Z0, Y0, rcond=None)[0]
res0 = Y0 - Z0 @ B0
T, N = Y0.shape
K = Z0.shape[1]
presample = X[idx[0] - P: idx[0]]        # rows t-4..t-1 of the first dependent obs


def stats_from_sigma(Sig):
    sd = np.sqrt(np.diag(Sig))
    C = Sig / np.outer(sd, sd)
    w, Q = np.linalg.eigh(C)
    Ch = (Q * np.sqrt(w)) @ Q.T                           # C^{1/2}
    rho_star = np.diag(Ch)                                # [C^{1/2}]_jj
    L = np.linalg.cholesky(C)
    rho_chol = np.diag(L)
    R = Ch @ np.linalg.inv(L).T                           # R = A*^{-1}A_c = C^{1/2} L^{-T}
    # eight-subset minimum of [R_S]_jj for the monetary shock (Prop. worst case):
    # [R_S]_jj = ((C^{1/2})_jj - (C^{1/2})_{jS} C_SS^{-1} C_Sj) / (1 - C_jS C_SS^{-1} C_Sj)^{1/2}
    n = C.shape[0]
    others = [k for k in range(n) if k != JMON]
    vals = [Ch[JMON, JMON]]                               # S = empty set first
    subsets = [()]
    for r in range(1, n):
        for S in itertools.combinations(others, r):
            S = list(S)
            x = np.linalg.solve(C[np.ix_(S, S)], C[S, JMON])
            vals.append((Ch[JMON, JMON] - Ch[JMON, S] @ x)
                        / np.sqrt(1.0 - C[JMON, S] @ x))
            subsets.append(tuple(S))
    vals = np.array(vals)
    argmin = int(np.argmin(vals))
    return (rho_star.mean(), rho_chol.mean(), R[2, 2], vals.min(),
            rho_star, argmin, subsets, vals)

Sig0 = res0.T @ res0 / (T - K)
ps = stats_from_sigma(Sig0)
assert abs(ps[2] - 0.9783) < 5e-4, f"R33 point {ps[2]:.4f} != paper 0.9783"
assert abs(ps[3] - 0.9782) < 5e-4, f"rmin point {ps[3]:.4f} != paper 0.9782"
print(f"point: rho*_bar={ps[0]:.4f}  rhoC_bar={ps[1]:.4f}  R33={ps[2]:.4f}  "
      f"c={np.sqrt(2*(1-ps[2])):.4f}  rmin3={ps[3]:.4f}  "
      f"cmin={np.sqrt(2*(1-ps[3])):.4f}   (T={T}, k={K})")
v0 = np.sort(ps[7])
print(f"eight candidates for rmin3: spread={v0[-1]-v0[0]:.4f}, "
      f"gap smallest-to-second={v0[1]-v0[0]:.5f}, argmin S={ps[6][ps[5]]}")

import os
rng = np.random.default_rng(SEED)
BLOCK = int(os.environ.get("MBB_BLOCK", round(5.03 * T ** 0.25)))
nPos = T - BLOCK + 1
nBlock = int(np.ceil(T / BLOCK))
blocks = np.stack([res0[j:j + BLOCK, :] for j in range(nPos)])
centering = np.stack([res0[j:T - BLOCK + j + 1, :].mean(axis=0)
                      for j in range(BLOCK)])
centering = np.tile(centering, (nBlock, 1))[:T, :]

A_lag_stack = B0[1:, :]      # (N*P) x N, lag1 block first
const = B0[0, :]

draws = np.full((NBOOT, 4 + N), np.nan)
argmins = []                    # active predecessor set per draw (min for j=3)
for b in range(NBOOT):
    sel = rng.integers(0, nPos, size=nBlock)
    U = blocks[sel].reshape(-1, N)[:T, :] - centering
    ys = np.zeros((P + T, N))
    ys[:P, :] = presample
    for t in range(P, P + T):
        lv = ys[t - P:t, :][::-1].reshape(-1)             # lag1 first
        ys[t, :] = const + lv @ A_lag_stack + U[t - P, :]
    Yb = ys[P:, :]
    Zb = np.column_stack([np.ones(T)] +
                         [ys[P - l: P + T - l, :] for l in range(1, P + 1)])
    Bb = np.linalg.lstsq(Zb, Yb, rcond=None)[0]
    resb = Yb - Zb @ Bb
    Sigb = resb.T @ resb / (T - K)
    try:
        r1, r2, r33, rmin, rst, amin, _, _ = stats_from_sigma(Sigb)
        draws[b, :] = [r1, r2, r33, rmin, *rst]
        argmins.append(amin)
    except np.linalg.LinAlgError:
        pass

ok = ~np.isnan(draws[:, 0])
labels = (["rho*_bar", "rhoC_bar", "R33", "rmin3"] +
          [f"rho*_{v}" for v in ["GDP", "DEF", "FFR", "M2"]])
point = [ps[0], ps[1], ps[2], ps[3], *ps[4]]
# active-set switching across draws (nonsmoothness diagnostic for the min)
from collections import Counter
cnt = Counter(argmins)
tot = sum(cnt.values())
print(f"\nactive predecessor set for rmin3 across {tot} draws "
      f"(block={BLOCK}):")
for a, c in cnt.most_common():
    print(f"  S={str(ps[6][a]):18s} {100*c/tot:6.2f}%")
print(f"\nMBB: {ok.sum()}/{NBOOT} draws, block={BLOCK}, seed={SEED}")
print(f"{'stat':10s} {'point':>7s} {'68% Efron':>19s} {'68% Hall':>19s} {'90% Hall':>19s}")
for i, lab in enumerate(labels):
    d = draws[ok, i]
    q16, q84 = np.percentile(d, [16, 84])
    q5, q95 = np.percentile(d, [5, 95])
    p = point[i]
    print(f"{lab:10s} {p:7.4f}  [{q16:7.4f},{q84:7.4f}]  "
          f"[{2*p-q84:7.4f},{2*p-q16:7.4f}]  [{2*p-q95:7.4f},{2*p-q5:7.4f}]")
for col, pt, lab in [(2, ps[2], "c(R33)"), (3, ps[3], "c(rmin3)")]:
    c = np.sqrt(2 * (1 - draws[ok, col]))
    cp = np.sqrt(2 * (1 - pt))
    q16, q84 = np.percentile(c, [16, 84])
    q5, q95 = np.percentile(c, [5, 95])
    print(f"{lab:10s} {cp:7.4f}  [{q16:7.4f},{q84:7.4f}]  "
          f"[{2*cp-q84:7.4f},{2*cp-q16:7.4f}]  [{2*cp-q95:7.4f},{2*cp-q5:7.4f}]")
