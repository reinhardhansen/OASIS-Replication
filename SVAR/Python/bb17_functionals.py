# bb17_functionals.py
# Basu and Bundick (2017) VAR: response of output to the uncertainty shock (VXO
# equation) for each of the 2^{n-1} = 128 predecessor sets S of log VXO, i.e. for
# every recursive ordering. The published ordering puts VXO first (S empty).
# Data and specification from the authors' replication files (Data/VARData.csv,
# Data/BB17NRF.m): 1986:Q1-2014:Q4, VAR(4) with a constant, variables
# [log VXO, log output, log consumption, log investment, log hours, log GDP deflator,
#  log M2, shadow rate], real quantities per capita. The innovation covariance is
# the authors' MATLAB cov() of the residuals (divides by T-1).
# Moving-block bootstrap with the VAR re-estimated in every draw (same design as
# lsz96_functionals.py): standard errors for each S and a one-sided 90% simultaneous
# upper band for the 128 output responses at horizon HSTAR (h = 0 is the impact quarter).
import csv, io, itertools, os
import numpy as np

H, HSTAR, J, OUT = 20, 3, 0, 1          # horizons (HSTAR = 3: peak of the published response), VXO shock, output
P = 4
NBOOT = int(os.environ.get("NBOOT", 5000)); SEED = 19421021   # Christopher Sims's birthday
HSTAR = int(os.environ.get("HSTAR", HSTAR))
here = os.path.dirname(os.path.abspath(__file__))
raw = open(os.path.join(here, "..", "Data", "VARData.csv"), newline="").read()
rows = list(csv.reader(io.StringIO(raw.replace("\r\n", "\n").replace("\r", "\n"))))
D = np.array([[float(x) for x in r] for r in rows[1:] if r and r[0]])
date = D[:, 0]; pop = D[:, 14] / 1e6
V = np.column_stack([np.log(D[:, 1]), np.log(D[:, 2] / pop), np.log((D[:, 5] + D[:, 6]) / pop),
                     np.log((D[:, 4] + D[:, 7]) / pop), np.log(D[:, 12] / pop), np.log(D[:, 9]),
                     np.log(D[:, 13]), D[:, 18]])
V[:, :7] *= 100.0                        # log levels in percent (responses in percent)
names = ["VXO", "Y", "C", "I", "Hrs", "P", "M2", "R"]
s = int(np.where(np.isclose(date, 1986.0))[0][0]); e = int(np.where(np.isclose(date, 2014.75))[0][0])
X = V[s:e + 1]
Y0 = X[P:]
Z0 = np.column_stack([np.ones(len(Y0))] + [X[P - l:len(X) - l] for l in range(1, P + 1)])
B0 = np.linalg.lstsq(Z0, Y0, rcond=None)[0]
res0 = Y0 - Z0 @ B0
T, N = Y0.shape
others = [k for k in range(N) if k != J]
SETS = [tuple(S) for r in range(N) for S in itertools.combinations(others, r)]

def covar(res):
    r = res - res.mean(axis=0)
    return r.T @ r / (len(r) - 1)

def responses(B, Sig):
    """len(SETS) x (H+1) array: output response at h = 0..H for each predecessor set."""
    A = [B[1 + l * N:1 + (l + 1) * N].T for l in range(P)]
    Psi = [np.eye(N)]
    for h in range(1, H + 1):
        Psi.append(sum(A[l - 1] @ Psi[h - l] for l in range(1, min(h, P) + 1)))
    sd = np.sqrt(np.diag(Sig)); C = Sig / np.outer(sd, sd)
    out = np.zeros((len(SETS), H + 1))
    for k, S in enumerate(SETS):
        S = list(S); w = np.zeros(N); w[J] = 1.0
        if S:
            x = np.linalg.solve(C[np.ix_(S, S)], C[S, J]); w[S] = -x
            g = np.sqrt(1.0 - C[J, S] @ x)
        else:
            g = 1.0
        a = Sig @ ((w / sd) / g)                        # impact column of the VXO shock, predecessor set S
        out[k] = [(Ps @ a)[OUT] for Ps in Psi]
    return out, Psi, C, sd

Sig0 = covar(res0)
R0, Psi0, C0, sd0 = responses(B0, Sig0)
# OASIS reference: column J of Sigma^{1/2}-type impact matrix Lambda C^{1/2}
w, Q = np.linalg.eigh(C0); Chalf = (Q * np.sqrt(w)) @ Q.T
a_oasis = sd0 * Chalf[:, J]
oasis = np.array([(Ps @ a_oasis)[OUT] for Ps in Psi0])
lab = lambda S: "{" + ",".join(names[i] for i in S) + "}"
pub = SETS.index(())
print(f"T={T}, block rule, sample 1987:Q1-2014:Q4 after lags. Output response (percent) to a one-s.d. uncertainty shock.")
print(f"published ordering (VXO first): h=0..8 {np.round(R0[pub,:9],3)}")
print(f"OASIS shock:                    h=0..8 {np.round(oasis[:9],3)}")
print(f"h={HSTAR}: published {R0[pub,HSTAR]:+.3f}, OASIS {oasis[HSTAR]:+.3f}, range over 128 predecessor sets "
      f"[{R0[:,HSTAR].min():+.3f}, {R0[:,HSTAR].max():+.3f}]")
kmin, kmax = R0[:, HSTAR].argmin(), R0[:, HSTAR].argmax()
print(f"  most negative at S={lab(SETS[kmin])}, least negative at S={lab(SETS[kmax])}")
print(f"  number of S with response < 0 at h={HSTAR}: {(R0[:,HSTAR] < 0).sum()} of {len(SETS)}")
print(f"  share of S with negative response, by horizon h=0..12: {np.round((R0[:, :13] < 0).mean(axis=0), 2)}")
# effect of each single variable being placed before VXO
for v in others:
    print(f"  S={{{names[v]}}}: h={HSTAR} {R0[SETS.index((v,)),HSTAR]:+.3f}")
print(f"  S=all others (VXO last): h={HSTAR} {R0[SETS.index(tuple(others)),HSTAR]:+.3f}")
print(f"  VXO position (|S|+1): largest decline {len(SETS[kmin])+1}, smallest decline {len(SETS[kmax])+1}")
# shock-specific radius delta_J = sqrt(2(1 - min_S corr(OASIS shock J, Cholesky shock J with predecessors S)))
Cmh = (Q / np.sqrt(w)) @ Q.T                             # C^{-1/2}
rS = []
for S in SETS:
    S = list(S); v = np.zeros(N); v[J] = 1.0
    if S:
        x = np.linalg.solve(C0[np.ix_(S, S)], C0[S, J]); v[S] = -x; g = np.sqrt(1.0 - C0[J, S] @ x)
    else:
        g = 1.0
    rS.append((Chalf @ v)[J] / g)                       # corr(u*_J, u^c_J(S)) in standardized units
rS = np.array(rS); kr = rS.argmin()
print(f"  delta_VXO = {np.sqrt(2*(1-rS.min())):.3f}, attained at S={lab(SETS[kr])}; "
      f"S=empty gives {np.sqrt(2*(1-rS[pub])):.3f}")
# impact increase in VXO, and output response per unit impact on VXO
imp = lambda k: np.sqrt(1.0 - (C0[J, list(SETS[k])] @ np.linalg.solve(C0[np.ix_(list(SETS[k]), list(SETS[k]))],
                                C0[list(SETS[k]), J]) if SETS[k] else 0.0)) * sd0[J]
kY = SETS.index((OUT,))
print(f"  impact on log VXO (x100): published {imp(pub):.2f}, S={{Y}} {imp(kY):.2f} "
      f"(reduction {100*(1-imp(kY)/imp(pub)):.1f}%); OASIS {a_oasis[J]:.2f}")
print(f"  h={HSTAR} output response scaled to the published impact on VXO: S={{Y}} "
      f"{R0[kY,HSTAR]*imp(pub)/imp(kY):+.3f}, OASIS {oasis[HSTAR]*imp(pub)/a_oasis[J]:+.3f}")

rng = np.random.default_rng(SEED)
BLOCK = int(os.environ.get("MBB_BLOCK", round(5.03 * T ** 0.25)))
nPos = T - BLOCK + 1; nBlock = int(np.ceil(T / BLOCK))
blocks = np.stack([res0[j:j + BLOCK, :] for j in range(nPos)])
cent = np.stack([res0[j:T - BLOCK + j + 1, :].mean(axis=0) for j in range(BLOCK)])
cent = np.tile(cent, (nBlock, 1))[:T, :]
presample = X[:P]
Alag = B0[1:, :]; const = B0[0, :]
Dr, Do = [], []
for b in range(NBOOT):
    sel = rng.integers(0, nPos, size=nBlock)
    U = blocks[sel].reshape(-1, N)[:T, :] - cent
    ys = np.zeros((P + T, N)); ys[:P] = presample
    for t in range(P, P + T):
        ys[t] = const + ys[t - P:t][::-1].reshape(-1) @ Alag + U[t - P]
    Yb = ys[P:]; Zb = np.column_stack([np.ones(T)] + [ys[P - l:P + T - l] for l in range(1, P + 1)])
    Bb = np.linalg.lstsq(Zb, Yb, rcond=None)[0]; rb = Yb - Zb @ Bb
    Rb, Psib, Cb, sdb = responses(Bb, covar(rb))
    Dr.append(Rb[:, HSTAR])
    w, Q = np.linalg.eigh(Cb); ab = sdb * ((Q * np.sqrt(w)) @ Q.T)[:, J]
    Do.append((Psib[HSTAR] @ ab)[OUT])
Dr = np.array(Dr); Do = np.array(Do)
se = Dr.std(axis=0, ddof=1)
print(f"\nMBB: {NBOOT} draws, block {BLOCK}, seed {SEED}")
print(f"  published: {R0[pub,HSTAR]:+.4f} (se {se[pub]:.4f})   OASIS: {oasis[HSTAR]:+.4f} (se {Do.std(ddof=1):.4f})")
print(f"  min over S: {R0[kmin,HSTAR]:+.4f} (se {se[kmin]:.4f})   max over S: {R0[kmax,HSTAR]:+.4f} (se {se[kmax]:.4f})")
c1 = np.quantile((R0[pub, HSTAR] - Dr[:, pub]) / se[pub], 0.90)
print(f"  pointwise one-sided 90% upper limit, published ordering: {R0[pub,HSTAR] + c1*se[pub]:+.3f}")
tstat = ((R0[None, :, HSTAR] - Dr) / se[None, :]).max(axis=1)
c = np.quantile(tstat, 0.90)
up = R0[:, HSTAR] + c * se
print(f"  simultaneous 90% one-sided upper limits over 128 S: c={c:.2f}, largest upper limit {up.max():+.3f} "
      f"(S={lab(SETS[up.argmax()])}), number of S with upper limit < 0: {(up < 0).sum()}")
print("  sets with simultaneous upper limit >= 0:", [lab(SETS[k]) for k in np.where(up >= 0)[0]])
print(f"  pointwise one-sided 90% upper limits >= 0: {(R0[:,HSTAR] + np.quantile((R0[None,:,HSTAR]-Dr)/se[None,:],0.90,axis=0)*se >= 0).sum()} of {len(SETS)}")
