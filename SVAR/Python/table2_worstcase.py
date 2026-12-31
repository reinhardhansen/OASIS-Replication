# table2_worstcase.py
# Computes the last column of Tables 2 and 6: the worst-case envelope factor
#   max_j sqrt(2(1 - underline{r}_j(C))),
# where underline{r}_j(C) = min over all orderings of [R_pi]_jj, computed
# exactly as a minimum over the 2^{n-1} predecessor sets S (Proposition,
# "Worst case across orderings"). Study covariance matrices are read from the
# hard-coded cells of ../Julia/SVARidentification.ipynb.
import itertools
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "..", "Julia", "SVARidentification.ipynb")

# cell index -> Table 2 / Table 6 row label (verified by matching n, rho*_bar,
# and rhoC_bar against the printed tables)
CELLS = {13: "B86", 16: "B86 (2nd)", 19: "S95", 22: "LSZ96", 43: "CEE99",
         46: "CEE05", 49: "BL09", 61: "BP02", 65: "BP02 (7-var)", 68: "RZ11",
         71: "FG16", 74: "FG16 (2nd)", 79: "B09", 82: "CCG14", 85: "BB17",
         88: "BO23", 93: "GZ12", 96: "FGMS24", 101: "LS04", 104: "LP18",
         107: "LP18 (2nd)", 112: "FGKV25", 119: "EI95", 122: "DP05",
         126: "FHT25"}
# The two Figure 3 cells inserted on 2026-07-21 moved every cell from CEE99 on
# by 2; shift those indices, as in eq_structure.py.
CELLS = {(i + 2 if i >= 43 else i): nm for i, nm in CELLS.items()}
# Cells inserted before the first study move all of them by the same number.
_nb = json.load(open(NB, encoding="utf-8"))
_first = next(i for i, c in enumerate(_nb["cells"]) if "Bernanke (1986) [Trend Level]" in "".join(c["source"])) + 1
CELLS = {i + _first - 13: nm for i, nm in CELLS.items()}


def parse_mat(s):
    s = re.sub(r"#.*", "", s)
    rows = [r.strip() for r in s.split(";") if r.strip()]
    return np.array([[float(v) for v in re.split(r"[\s,]+", r) if v]
                     for r in rows])


def sym_sqrt(M):
    w, V = np.linalg.eigh(M)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def worst_case(Sig):
    sd = np.sqrt(np.diag(Sig))
    C = Sig / np.outer(sd, sd)
    n = C.shape[0]
    lam = np.linalg.eigvalsh(C)
    rho_star = np.sqrt(np.clip(lam, 0, None)).mean()
    rho_c = np.diag(np.linalg.cholesky(C)).mean()
    Ch = sym_sqrt(C)
    rmins = np.empty(n)
    for j in range(n):
        others = [k for k in range(n) if k != j]
        best = Ch[j, j]                              # S = empty set
        for r in range(1, n):
            for S in itertools.combinations(others, r):
                S = list(S)
                x = np.linalg.solve(C[np.ix_(S, S)], C[S, j])
                v = (Ch[j, j] - Ch[j, S] @ x) / np.sqrt(1.0 - C[j, S] @ x)
                best = min(best, v)
        rmins[j] = best
    return n, rho_star, rho_c, rmins


nb = json.load(open(NB))
print(f"{'study':14s} {'n':>3} {'rho*':>7} {'rhoC':>7} {'min_j rmin':>11} "
      f"{'max_j factor':>13}")
for i, cell in enumerate(nb["cells"]):
    if i not in CELLS or cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    m = re.search(r"(?:Σ|Sigma|C)\s*=\s*\[(.*?)\]", src, re.S)
    Sig = parse_mat(m.group(1))
    n, rs, rc, rmins = worst_case(Sig)
    fac = np.sqrt(2 * (1 - rmins)).max()
    print(f"{CELLS[i]:14s} {n:>3} {rs:7.3f} {rc:7.3f} {rmins.min():11.4f} "
          f"{fac:13.4f}")
