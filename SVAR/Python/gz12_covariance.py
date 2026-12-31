# gz12_covariance.py
# Innovation covariance for Gilchrist and Zakrajsek (2012), a cross-check of the estimate in
# Julia/SVARidentification.ipynb. VAR(2) with a constant on the authors' quarterly file
# GZ_quarterly.csv, 1973:Q1-2010:Q3 (estimation from 1973:Q3), in the article's ordering:
# growth of consumption, investment, and GDP, GDP deflator inflation (100 x log differences),
# excess bond premium (ebp), excess stock return, 10-year Treasury yield, federal funds rate.
# Residual cross-products are divided by T - k.
# An earlier version of the notebook used the GZ credit spread (gz_spr) in place of ebp.
import csv, os, sys
import numpy as np

P = 2
SERIES = sys.argv[1] if len(sys.argv) > 1 else "ebp"
here = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(here, "..", "Data", "Gilchrist et al Replication", "GZ_quarterly.csv"))))
dates = [r["date"] for r in rows]
col = lambda h: np.array([float(r[h]) if r[h] else np.nan for r in rows])
growth = [np.concatenate([[np.nan], 100 * np.diff(np.log(col(h)))]) for h in ("cons", "invest_tot", "gdp", "pgdp")]
X = np.column_stack(growth + [col(h) for h in (SERIES, "xmktret", "treas10yr", "ffr_eff")])
X = X[dates.index("1973Q1"):dates.index("2010Q3") + 1]
assert np.isfinite(X).all()
Y = X[P:]
Z = np.column_stack([np.ones(len(Y))] + [X[P - l:len(X) - l] for l in range(1, P + 1)])
U = Y - Z @ np.linalg.lstsq(Z, Y, rcond=None)[0]
T, k = Z.shape
S = U.T @ U / (T - k)
if __name__ == "__main__":
    print(f"# {SERIES}: T = {T}, k = {k}")
    print(";\n".join("\t".join(f"{v:.9f}" for v in r) for r in S))
