# OASIS and Ordering Sensitivity in Structural VARs

Neville Francis, Peter Reinhard Hansen, and Chen Tong

Replication code and data. The companion paper on proxy VARs is in the folder [`Proxy/`](../Proxy). All paths below are relative to the `SVAR/` folder.

## Contents

| Path | What it does |
|---|---|
| `Julia/SVARidentification.ipynb` | Main notebook. Builds Tables 2 and 6, the recursive-rotation radii, the exact extrema over orderings, Table S.2 of the supplement (studentized structural equations), and Figures 1–3. |
| `Figures/` | The three figures of the paper, written by the notebook. |
| `Data/csv/` | Text copies of the data for CEE99, RZ11, BO23, FGMS24, and LP18, and of the macro uncertainty index, made from the original files, so that the notebook needs no Excel package. |
| `Python/` (all scripts below) | Independent cross-checks. The paper is reproduced by the notebook alone. |
| `Python/compute_lsz96_bound.py` | Monetary VAR of Section 5.3: data, VAR(4), OASIS and Cholesky rotations, forecast-revision scales. Used by the scripts below. |
| `Python/lsz96_functionals.py` | Cumulative GDP and deflator responses for every recursive ordering (one per predecessor set of the funds rate), exact ranges, bootstrap standard errors, and the simultaneous upper limit reported in Section 5.3 and Appendix S.9. Output: `lsz96_functionals_output.txt`. |
| `Python/bb17_functionals.py` | Uncertainty-shock application of Section 5.4 (Basu and Bundick 2017): output response to the VXO shock for all 128 predecessor sets, the shock-specific radius, bootstrap standard errors, and the simultaneous upper limits in Table 4. Reads `Data/VARData.csv`. Output: `bb17_functionals_output.txt`. |
| `Data/VARData.csv` | Basu and Bundick (2017) replication data, from the authors. |
| `Data/Gilchrist et al Replication/GZ_quarterly.csv` | Gilchrist and Zakrajšek (2012) quarterly data, from the authors. |
| `Python/gz12_covariance.py` | Innovation covariance for GZ12 (Gilchrist and Zakrajšek 2012), from the authors' quarterly file. |
| `Python/make_lsz96_irf_figure.py` | Python version of Figure 3. It writes to the same file as the notebook, `Figures/lsz96_irf_bound.pdf`. |
| `Python/lsz96_mbb.py` | Moving-block bootstrap for the correlations and the envelope factor in Section 5.3 and Appendix S.9. |
| `Python/table2_worstcase.py`, `Python/eq_structure.py`, `Python/dp_orderings.py` | Independent Python cross-checks of the radii, the studentized structural equations, and the dynamic program. They read the covariance matrices from the notebook. |
| `lsz96_data/` | FRED series GDPC1, GDPDEF, FEDFUNDS, M2SL (CSV, 1959–2019). The files were created on 2026-07-08. |
| `Julia/OASIS_FGKV25best.jld2` | Result of an earlier sampled search over orderings. The notebook loads it, but the paper uses the exact values (see below). |

## Software

- Julia 1.13.4 with IJulia, Plots, LaTeXStrings, Latexify, DataFrames, PrettyTables, JLD2, Combinatorics, BenchmarkTools, DelimitedFiles. The first notebook cell imports `annotate!`, `text`, and `font` explicitly from Plots, because PrettyTables 3 exports a function with the same name.
  The packages can be installed from Julia with

  ```julia
  using Pkg
  Pkg.add(["IJulia", "Plots", "LaTeXStrings", "Latexify", "DataFrames", "PrettyTables", "JLD2", "Combinatorics", "BenchmarkTools", "DelimitedFiles"])
  ```
- Python 3 with NumPy and Matplotlib, only for the optional cross-checks in `Python/`. Run the scripts from the `Python/` folder.

## How to reproduce

1. Open `Julia/SVARidentification.ipynb` with a Julia 1.13 kernel, restart the kernel, and choose Run All. The counter cells that fill the results matrix must each run exactly once, so always start from a fresh kernel. The figure cells save PDFs to `../Figures/`.
2. The notebook estimates the CEE99, RZ11, BO23, GZ12, FGMS24, LP18, and LP18-b covariance matrices from the files in `Data/` and computes the bootstrap and exact-range results of Sections 5.3 and 5.4. It stops with an error if an estimated matrix differs from the stored reference values. The Python scripts are optional.

## Covariance matrices

- The 22 main specifications (Table 2) and the two high-dependence VARs (Table 6) are given in the notebook, one cell per study, with the variable order used for the original ordering. The matrices that the notebook does not estimate are entered as numbers. Table S.3 of the supplement documents variables, lags, samples, and sources. The table under "Source of each covariance matrix" gives the file and program for each row.
- CEE05 is a VAR(4) with a constant estimated from `Data/CEE2005/cee2005data.xlsx` (1964:Q2–1995:Q2), provided by Martin Eichenbaum. The columns of that file are in a different order from the published one, and the notebook matrix is permuted to the published CEE ordering.
- FGMS24 uses seven variables, as in the published article. The authors' replication files contain six series; the federal funds rate is the effective rate through 2008:M8, the Wu–Xia shadow rate for 2008:M9–2016:M8, and the effective rate thereafter, and the VAR is re-estimated.
- GZ12 uses the excess bond premium, as in the published VAR. Earlier versions of the notebook used the GZ credit spread.

### Source of each covariance matrix

The table documents the file and the program behind each covariance matrix. This repository contains the data files that the notebook reads, namely those in `Data/` and `lsz96_data/`. The other files in the table are from the replication packages of the original studies or from the public sources listed in Table S.3, and are not redistributed here. Folder names refer to our working copy.

Every row was checked in December 2026 by re-estimating the VAR from the listed data and comparing it with the matrix in the notebook, except where noted.

| Row | Data | Program |
|---|---|---|
| B86 | `Bernanke/BBQuarterlyData.xlsx`, `MonthlyData.xlsx` | `Bernanke/SRRLevel.m`, full sample 1959:Q1–2024:Q4 (the file as saved keeps only the first 198 observations) |
| B86-b | same files | `Bernanke/SRR.m`, full sample (same remark) |
| S95 | `Strongin 1995/StranginVARdata.xlsx` (FRED: INDPRO, CPIAUCSL, ADJRESSL, BOGNONBR, FEDFUNDS) | `Strongin 1995/SRR.m` |
| LSZ96 | `lsz96_data/` | `Python/compute_lsz96_bound.py` |
| CEE99 | `CEE1999/CEEM1M.LOG`, output of the authors' RATS program for the monthly benchmark VAR with M1. The log prints the data (1959:M1–1995:M6, `csv/cee99.csv`) and the covariance matrix. VAR(12), estimation sample 1965:M10–1995:M6 (T = 357): payroll employment, PCE deflator, commodity prices, federal funds rate, nonborrowed reserves, total reserves, M1. The chapter's Figure 9 and Table 1 give 1965:M1–1994:M12 for the benchmark sample | notebook, which reproduces the matrix printed in the log. As in the authors' program, the residual cross-products are divided by T |
| CEE05 | `CEE2005/cee2005data.xlsx` | VAR(4) with a constant, permuted to the published ordering |
| BL09 | `Bjornland etal/dataBL.xls`, 1984:M1–2003:M12 | `Bjornland etal/SRRtest.m` |
| BP02, BP02-b | `Blanchard and Perotti/fiscaldata_nipa115.xlsx`, sheet PerCapita | `Blanchard and Perotti/NFfiscal3.m` |
| RZ11 | `Rossi and Zubairy/Rossi and Zubairy.xls` (`csv/rz11.csv`) | notebook. The earlier `SRR.m` entered the Ramey variable four quarters late |
| FG16, FG16-b | `Forni and Gambietti/quarterlyUSdata.xlsx` | `Forni and Gambietti/MainProgNewDataNRF.m` |
| B09 | `Bloom Econometrica/bloomdata.xlsx`, 1962:M7–2012:M12 | `Bloom Econometrica/SRRNewTest.m` |
| CCG14 | data block inside the program | `CCG14JME_replicafiles/VAR_OASIS.m` |
| BB17 | `VARData.csv` | `BB17NRF.m`, `estim.m` |
| BO23 | `BoncianiOh/BOdata.xlsx` (`csv/bo23.csv`) and the macro uncertainty index, h = 3 (`csv/macro_uncertainty.csv`), downloaded from sydneyludvigson.com on 2026-12-30 | notebook. Replaces `SRR.m`, which took logs of series already in logs |
| GZ12 | `Gilchrist et al Replication/GZ_quarterly.csv` | notebook |
| FGMS24 | `Forni etal/Forni etal.xlsx` (`csv/fgms24.csv`), 1973:M1–2019:M12 (all seven series, with the effective federal funds rate and the Wu–Xia shadow rate also given in separate columns) | notebook, which reproduces `Forni etal/SRRForni.m`. VAR(5) with log industrial production, CPI inflation, the unemployment rate, the excess bond premium, the NFCI, the log of the S&P 500, and the federal funds rate |
| LS04 | `Leduc and Sill/vardata.xlsx`, `OilprodMonthly.xlsx` | `Leduc and Sill/SRRLevelLStest.m` |
| LP18, LP18-b | `Larusso and Pieroni/VARdata.xlsx` (`csv/lp18.csv`), 1976:M1–2014:M12, with earlier months as initial lags | notebook |
| FGKV25 | `Mckibbin etal/resid_cov_matrix.csv` (compared, not re-estimated) | `Mckibbin etal/Baseline.R` |
| EI95 | `Sectoral Output/Sectoral Output.xlsx` | `Sectoral Output/SRRtestIndOutput.m` |
| FHT25 | `Yields/interateyields.xlsx` | `Yields/SRRtestYields.m` |

- The notebook still contains a cell for Dai and Philippon (2005). That matrix is the covariance of their bond-yield measurement errors, not of VAR innovations, and the paper no longer uses it.

## Exact extrema over orderings

The minimum and maximum of the average Cholesky correlation over all n! orderings are computed exactly by a dynamic program over predecessor sets (Appendix S.7 of the supplement), including the 14-variable FGKV25 VAR, for which 14! ≈ 87 billion orderings would be infeasible to enumerate. Earlier versions of this repository sampled one million permutations and stored the extrema in `OASIS_FGKV25best.jld2`; that procedure is superseded.

## Monetary VAR (Section 5.3)

Quarterly VAR(4) with an intercept, 1959:Q1–2018:Q4, variables ordered (GDP, DEF, FFR, M2): 100 times log differences of real GDP, the GDP deflator, and M2, and the level of the federal funds rate. The monthly funds rate and M2 are averaged within each quarter. The innovation covariance divides the residual cross-products by T − k. Earlier versions of this repository used the first month of each quarter and ended in 2018:Q2.

Bootstrap: moving-block bootstrap with overlapping 20-quarter blocks, recentering, and the VAR re-estimated in every draw; 5,000 draws; seed 19421021. All random seeds in the package (Python scripts and notebook) are 19421021.

## Uncertainty VAR (Section 5.4)

Basu and Bundick (2017): quarterly VAR(4) with a constant, 1986:Q1–2014:Q4, variables (log VXO, log real GDP, consumption, investment, and hours per capita, log GDP deflator, log M2, Wu–Xia shadow rate), built from `Data/VARData.csv` exactly as in the authors' `BB17NRF.m`. The innovation covariance is the authors' MATLAB `cov()` of the residuals (divides by T − 1). Table 4 reports the output response at horizons h = 3 (the peak under the published ordering) and h = 4, where h = 0 is the impact quarter. Moving-block bootstrap with 16-quarter blocks, 5,000 draws, seed 19421021 (`bb17_functionals.py`).

## Mapping to the paper

| Paper item | Source |
|---|---|
| Table 2, Table 6 | notebook: per-study cells, the summary table cell, the radius cell, and the exact-extrema cell |
| Table 3 | notebook: first monetary-VAR section; `Python/compute_lsz96_bound.py` |
| Figure 1, Figure 2 | notebook: figure cells; saved to `Figures/AverageCorrelationsAll.pdf` and `Figures/AverageRhoAgainstNorm.pdf` |
| Figure 3, Table S.1 (gaps by horizon) | notebook: monetary-VAR figure and table cells; `Python/compute_lsz96_bound.py` |
| Section 5.3 cumulative responses and bootstrap | notebook: section "Exact ranges over orderings and the moving-block bootstrap" |
| Section 5.4, Table 4 (uncertainty shock) | notebook: same section |
| Table S.2 (studentized structural equations) | notebook: studentized-equations cell; `Python/eq_structure.py` |

The proxy-VAR material, including the Stock–Watson data, belongs to the companion paper and is in the `Proxy/` folder.
