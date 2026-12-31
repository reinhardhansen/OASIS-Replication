# lsz96_functionals.py
# Cumulative responses (h = 0..H) of GDP and the GDP deflator to the monetary
# shock (FFR equation) for each of the 2^{n-1} = 8 predecessor sets S of the FFR,
# i.e., for every recursive ordering (24 orderings, 8 distinct monetary shocks).
# Point estimates from the FRED VAR(4), 1959Q1-2018Q4 (as in compute_lsz96_bound.py),
# plus a moving-block bootstrap with the VAR re-estimated in every draw
# (same design as lsz96_mbb.py): bootstrap standard errors for each S and a
# one-sided 90% simultaneous upper band for the eight cumulative GDP effects.
import io, contextlib, itertools, os
import numpy as np

H, J = 20, 2                       # horizon, monetary shock (FFR equation)
NBOOT = int(os.environ.get("NBOOT", 5000)); SEED = 19421021   # Christopher Sims's birthday
ns = {"__file__": os.path.join(os.path.dirname(os.path.abspath(__file__)), "compute_lsz96_bound.py")}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(open(ns["__file__"]).read(), "lsz", "exec"), ns)
X, qtr, P, START, END, in_window = ns["X"], ns["qtr"], ns["P"], ns["START"], ns["END"], ns["in_window"]
names = ns["names"]
idx = [i for i, q in enumerate(qtr) if in_window(q, START, END)]
idx = [i for i in idx if i - P >= 0]
Y0 = X[idx]
Z0 = np.column_stack([np.ones(len(idx))] + [X[[i - l for i in idx]] for l in range(1, P + 1)])
B0 = np.linalg.lstsq(Z0, Y0, rcond=None)[0]
res0 = Y0 - Z0 @ B0
T, N = Y0.shape; K = Z0.shape[1]
others = [k for k in range(N) if k != J]
SETS = [tuple(S) for r in range(N) for S in itertools.combinations(others, r)]

def cumulative(B, Sig):
    """8 x 2 array: cumulative (h=0..H) GDP and DEF responses for each predecessor set."""
    A = [B[1 + l * N:1 + (l + 1) * N].T for l in range(P)]
    Psi = [np.eye(N)]
    for h in range(1, H + 1):
        Psi.append(sum(A[l - 1] @ Psi[h - l] for l in range(1, min(h, P) + 1)))
    PsiSum = sum(Psi)                                   # sum_h Psi_h
    sd = np.sqrt(np.diag(Sig)); C = Sig / np.outer(sd, sd)
    out = np.zeros((len(SETS), 2))
    for k, S in enumerate(SETS):
        S = list(S); w = np.zeros(N); w[J] = 1.0
        if S:
            x = np.linalg.solve(C[np.ix_(S, S)], C[S, J]); w[S] = -x
            g = np.sqrt(1.0 - C[J, S] @ x)
        else:
            g = 1.0
        a = (w / sd) / g                                # Cholesky column for label J, predecessor set S
        r = PsiSum @ Sig @ a
        out[k] = r[0], r[1]
    return out

Sig0 = res0.T @ res0 / (T - K)
L0 = cumulative(B0, Sig0)
lab = lambda S: "{" + ",".join(names[i] for i in S) + "}"
print(f"T={T}. Cumulative responses through H={H} to the monetary shock, by predecessor set of FFR:")
for S, (g, p) in zip(SETS, L0):
    print(f"  S={lab(S):18s} GDP {g:+.3f}   DEF {p:+.3f}")
print(f"GDP range [{L0[:,0].min():+.3f},{L0[:,0].max():+.3f}]   DEF range [{L0[:,1].min():+.3f},{L0[:,1].max():+.3f}]")

rng = np.random.default_rng(SEED)
BLOCK = int(os.environ.get("MBB_BLOCK", round(5.03 * T ** 0.25)))
nPos = T - BLOCK + 1; nBlock = int(np.ceil(T / BLOCK))
blocks = np.stack([res0[j:j + BLOCK, :] for j in range(nPos)])
cent = np.stack([res0[j:T - BLOCK + j + 1, :].mean(axis=0) for j in range(BLOCK)])
cent = np.tile(cent, (nBlock, 1))[:T, :]
presample = X[idx[0] - P: idx[0]]
Alag = B0[1:, :]; const = B0[0, :]
D = []
for b in range(NBOOT):
    sel = rng.integers(0, nPos, size=nBlock)
    U = blocks[sel].reshape(-1, N)[:T, :] - cent
    ys = np.zeros((P + T, N)); ys[:P] = presample
    for t in range(P, P + T):
        ys[t] = const + ys[t - P:t][::-1].reshape(-1) @ Alag + U[t - P]
    Yb = ys[P:]; Zb = np.column_stack([np.ones(T)] + [ys[P - l:P + T - l] for l in range(1, P + 1)])
    Bb = np.linalg.lstsq(Zb, Yb, rcond=None)[0]; rb = Yb - Zb @ Bb
    D.append(cumulative(Bb, rb.T @ rb / (T - K)))
D = np.array(D)                                         # NBOOT x 8 x 2
se = D.std(axis=0, ddof=1)
print(f"\nMBB: {NBOOT} draws, block {BLOCK}, seed {SEED}")
for k, S in enumerate(SETS):
    print(f"  S={lab(S):18s} GDP {L0[k,0]:+.3f} (se {se[k,0]:.3f})   DEF {L0[k,1]:+.3f} (se {se[k,1]:.3f})")
# one-sided 90% simultaneous upper band for the eight GDP effects (basic bootstrap, studentized max)
tstat = ((L0[None, :, 0] - D[:, :, 0]) / se[None, :, 0]).max(axis=1)
c = np.quantile(tstat, 0.90)
up = L0[:, 0] + c * se[:, 0]
print(f"simultaneous 90% one-sided upper limits for GDP: c={c:.2f}, largest upper limit {up.max():+.3f}, all: {np.round(up,3)}")
