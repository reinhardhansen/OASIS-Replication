"""
compute_lsz96_bound.py
======================
Reproduces the Leeper-Sims-Zha (1996) monetary VAR(4) used in
"OASIS and Ordering Sensitivity in Structural VARs" (Section 5.3) and computes
the OASIS-vs-Cholesky IRF-gap bound of Corollary (OASIS-vs-Cholesky gap).

Data: four quarterly U.S. series, 1959:Q1-2018:Q4, from FRED
      GDPC1   real GDP                (log-diff)
      GDPDEF  GDP deflator            (log-diff)
      FEDFUNDS federal funds rate     (level, quarterly average of monthly)
      M2SL    M2 money stock          (log-diff, quarterly average of monthly)
      ordered (GDP, DEF, FFR, M2) as in the original.

CSV files (DATE,VALUE) live in ./lsz96_data/ and were downloaded from
https://fred.stlouisfed.org/data/<SERIES>.txt .

Outputs:
  - validation of the correlation-matrix eigenvalues, the R and M matrices,
    and the shock-innovation correlations printed in the paper;
  - s_i(h), the bound sqrt(2(1-[R]_33))*s_i(h), the realized OASIS-vs-lower-
    Cholesky monetary-shock IRF gap, and the realized/bound ratio, for selected h.
"""
import numpy as np
import csv, os

np.set_printoptions(precision=4, suppress=True)
_HERE = os.path.dirname(os.path.abspath(__file__))
DATA = next((d for d in (os.path.join(_HERE, "lsz96_data"),
                         os.path.join(_HERE, "..", "lsz96_data"))
             if os.path.isdir(d)), os.path.join(_HERE, "lsz96_data"))

# ---------------------------------------------------------------- data load
def load(series):
    d = {}
    with open(os.path.join(DATA, series + ".csv")) as f:
        r = csv.reader(f); next(r)
        for row in r:
            if row[1] not in ("", "."):
                d[row[0]] = float(row[1])
    return d

gdp  = load("GDPC1")     # quarterly
defl = load("GDPDEF")    # quarterly
ffr  = load("FEDFUNDS")  # monthly
m2   = load("M2SL")      # monthly

# quarters 1959Q1 .. 2019Q4
quarters = []
for y in range(1959, 2020):
    for m in (1, 4, 7, 10):
        quarters.append(f"{y}-{m:02d}-01")

def monthly_to_q_avg(md, q):
    y, mo = int(q[:4]), int(q[5:7])
    months = [f"{y}-{mo+k:02d}-01" for k in range(3)]
    vals = [md[mm] for mm in months if mm in md]
    return sum(vals)/len(vals) if len(vals) == 3 else None

# quarterly levels
GDP  = np.array([gdp[q]  for q in quarters])
DEF  = np.array([defl[q] for q in quarters])
FFR  = np.array([monthly_to_q_avg(ffr, q) for q in quarters], float)
M2   = np.array([monthly_to_q_avg(m2,  q) for q in quarters], float)

# transforms: log-diff (x100) for GDP,DEF,M2 ; level for FFR
g_gdp = 100*np.diff(np.log(GDP))
g_def = 100*np.diff(np.log(DEF))
g_m2  = 100*np.diff(np.log(M2))
lvl_ffr = FFR[1:]                      # align with the differenced series
qtr = quarters[1:]                     # 1959Q2 .. 2019Q4

X = np.column_stack([g_gdp, g_def, lvl_ffr, g_m2])   # order GDP,DEF,FFR,M2
names = ["GDP", "DEF", "FFR", "M2"]

def in_window(q, start, end):
    return start <= q <= end

def estimate_var(X, qtr, p, start, end):
    """OLS VAR(p) with constant; dependent obs t in [start,end]."""
    idx = [i for i, q in enumerate(qtr) if in_window(q, start, end)]
    idx = [i for i in idx if i-p >= 0]
    Y = X[idx]
    Z = np.column_stack([np.ones(len(idx))] +
                         [X[[i-l for i in idx]] for l in range(1, p+1)])
    B = np.linalg.lstsq(Z, Y, rcond=None)[0]     # (1+np) x n
    resid = Y - Z @ B
    T, n = Y.shape
    k = Z.shape[1]
    Sigma = resid.T @ resid / (T - k)            # dof-adjusted
    A_lags = [B[1+l*n:1+(l+1)*n].T for l in range(p)]  # each n x n : X_t = sum A_l X_{t-l}
    return Sigma, A_lags, T

# ------- symmetric matrix helpers
def sym_sqrt(M, inv=False):
    w, V = np.linalg.eigh(M)
    w = np.clip(w, 1e-15, None)
    dw = 1/np.sqrt(w) if inv else np.sqrt(w)
    return (V * dw) @ V.T

def oasis_A(Sigma):
    s = np.sqrt(np.diag(Sigma))
    C = Sigma / np.outer(s, s)
    Astar = np.diag(1/s) @ sym_sqrt(C, inv=True)
    return Astar, C, s

def chol_A(Sigma):
    L = np.linalg.cholesky(Sigma)      # lower
    return np.linalg.inv(L).T          # A_c = (L')^{-1}, columns Sigma-orthonormal

def psi_coeffs(A_lags, H):
    """MA coefficients Psi_h of reduced form, Psi_0=I."""
    n = A_lags[0].shape[0]; p = len(A_lags)
    Psi = [np.eye(n)]
    for h in range(1, H+1):
        S = np.zeros((n, n))
        for l in range(1, min(h, p)+1):
            S += A_lags[l-1] @ Psi[h-l]
        Psi.append(S)
    return Psi

# ---------------------------------------------------------------- estimate
START, END, P = "1959-01-01", "2018-10-01", 4
Sigma, A_lags, T = estimate_var(X, qtr, P, START, END)
print(f"Sample dependent obs: {T},  VAR(4), order {names}\n")

Astar, C, s = oasis_A(Sigma)
Ac = chol_A(Sigma)                       # lower-triangular (order GDP,DEF,FFR,M2)
# upper Cholesky = reverse ordering
rev = [3, 2, 1, 0]
Sig_r = Sigma[np.ix_(rev, rev)]
Ac_up_r = chol_A(Sig_r)
P_ = np.eye(4)[rev]
Ac_up = P_.T @ Ac_up_r @ P_

# eigenvalues of C
lam = np.sort(np.linalg.eigvalsh(C))[::-1]
print("sqrt(eigenvalues) of C   :", np.sqrt(lam), " (old vintage: 0.774 0.947 1.006 1.222)")

# shock-innovation correlations corr(eps_j, u_j) = a_j' Sigma e_j / sigma_j
def shock_innov_corr(A):
    return np.array([ (A[:, j] @ Sigma[:, j]) / s[j] for j in range(4)])
print("OASIS  corr(eps,u*)      :", shock_innov_corr(Astar),
      " (old vintage: 0.9995 0.9908 0.9751 0.9831)")
print("Chol-L corr(eps,u^c)     :", shock_innov_corr(Ac),
      " (old vintage: 1.0000 0.9999 0.9641 0.9343)")
print("Chol-U corr(eps,u^c)     :", shock_innov_corr(Ac_up),
      " (old vintage: 0.9974 0.9652 0.9356 1.0000)")
print(f"rho*_bar = {shock_innov_corr(Astar).mean():.4f} (paper 0.9871),"
      f"  rho_c_bar = {shock_innov_corr(Ac).mean():.4f} (old vintage 0.9745)")

# rotation matrix R = A*^{-1} A_c   (u^c = R' u*)
R = np.linalg.inv(Astar) @ Ac
# sign-normalize so diagonal is positive (shocks defined up to sign)
sgn = np.sign(np.diag(R)); R = R * sgn      # column sign flip
Ac = Ac * sgn
print("\nR = A*^{-1} A_c :\n", R)
print("diag(R)         :", np.diag(R), " (old vintage 0.9995 0.9908 0.9752 0.9836)")

# corr(u*_j, u^c_j) = R_jj
print("corr(u*,u^c)    :", np.diag(R))

# M = Q' R' Q  with C = Q Lam Q'
lam_all, Q = np.linalg.eigh(C)
order = np.argsort(lam_all)[::-1]
lam_all = lam_all[order]; Q = Q[:, order]
Mmat = Q.T @ R.T @ Q
print("\nM = Q' R' Q :\n", Mmat)
print("sqrt(lambda) ordered:", np.sqrt(lam_all))

d_C = (np.sum(C**2) - 4) / 4
print(f"\nd(C) = {d_C:.4f}  (old vintage 0.10)")

# ---------------------------------------------------------------- the bound
H = 20
Psi = psi_coeffs(A_lags, H)
# s_i(h) = sqrt([Psi_h Sigma Psi_h']_ii)
def s_ih(h):
    Mh = Psi[h] @ Sigma @ Psi[h].T
    return np.sqrt(np.diag(Mh))

r3_hat = R[2, 2]                  # monetary shock is 3rd coordinate (FFR), this VAR
# The bound coefficient is computed from THIS VAR's own [R]_33 (self-contained).
# (Old hard-coded vintage used R33_paper=0.9752 -> 0.223; superseded by the FRED pipeline.)
rot_factor = np.sqrt(2*(1 - r3_hat))
print(f"\n[R]_33 (this VAR) = {r3_hat:.4f};"
      f"  bound coefficient sqrt(2(1-[R]_33)) = {rot_factor:.4f}\n")

# IRF: Theta_h(A) = Psi_h Sigma A ; monetary column j=2 (0-based)
j = 2
horizons = [0, 1, 2, 4, 8, 12, 20]
rows = {}
for h in horizons:
    Th_star = Psi[h] @ Sigma @ Astar[:, j]
    Th_c    = Psi[h] @ Sigma @ Ac[:, j]
    gap = np.abs(Th_star - Th_c)
    si  = s_ih(h)
    bound = rot_factor * si
    ratio = gap / bound
    rows[h] = (si, gap, bound, ratio)
    print(f"h={h:>2}: s_i={np.array2string(si,precision=3)}  "
          f"gap={np.array2string(gap,precision=3)}  "
          f"bound={np.array2string(bound,precision=3)}  "
          f"ratio={np.array2string(ratio,precision=3)}")

allratios = np.concatenate([rows[h][3] for h in horizons])
print(f"\nmax realized/bound ratio over reported (i,h): {allratios.max():.4f} (must be <=1)")

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "lsz96_bound_table.txt"), "w") as f:
    f.write(f"h\tvar\ts_i(h)\tbound={rot_factor:.3f} s_i(h)\trealized gap\tratio\n")
    for h in horizons:
        si, gap, bound, ratio = rows[h]
        for i, nm in enumerate(names):
            f.write(f"{h}\t{nm}\t{si[i]:.4f}\t{bound[i]:.4f}\t{gap[i]:.4f}\t{ratio[i]:.4f}\n")
print("\nWrote lsz96_bound_table.txt")
