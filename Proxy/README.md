# Proxy VARs with Cross-Shock Leakage

Neville Francis, Peter Reinhard Hansen, and Chen Tong

Replication code and data. This folder reproduces every table and figure in the paper and the Online Appendix. The companion paper on conventional structural VARs is in the folder [`SVAR/`](../SVAR).

## Requirements

Julia 1.10 or later. The computations use only the standard library. The packages `Plots` (figures) and `XLSX` (check of the Excel file) are installed from `Project.toml`.

## How to reproduce

Run the following in a terminal, from the `Proxy/` folder.

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. run_all.jl
```

The first command installs the two packages and is needed only once. If it reports a conflict with the Julia version, delete `Manifest.toml` and run it again. The second command runs everything, with 10,000 bootstrap draws for each block length. It takes about one to two minutes on a laptop. For a quick test with 1,000 draws, use `julia --project=. run_all.jl --quick`. This gives different intervals from those in the paper.

The random seed is 19421021, used with Julia's `Xoshiro` generator for the bootstrap and the Monte Carlo study. The tables are identical across the machines we have used. The option `--copy` is for the authors. It copies the tables and figures to the parent folder.

## Contents

| File | Purpose |
|---|---|
| `run_all.jl` | Runs all the steps below in order |
| `src/ProxyLib.jl` | VAR estimation, impulse responses, identification schemes, the admissible arc, moving-block bootstrap, Anderson–Rubin statistics |
| `scripts/prepare_data.jl` | Checks that `data/MR2013_quarterly.csv` agrees with `data/MR2013_AER_DATASET.xlsx` |
| `scripts/tax.jl` | Tax application (Sections 2 and 7.1, Online Appendix OA.4) |
| `scripts/sw.jl` | Rank diagnostics for the Stock and Watson (2012) proxies (Section 7.2, Online Appendix OA.5) |
| `scripts/mc.jl` | Monte Carlo study of the rank diagnostics (Online Appendix OA.6) |
| `scripts/figures.jl` | The four figures for the tax application |

The results are written to `output/` (JSON), `tex/` (tables), and `figures/` (PDF). The files in the repository are from the full run.

## Mapping to the paper

| Paper item | File | Script |
|---|---|---|
| Table 1 | `tex/tab_tax_impact.tex` | `scripts/tax.jl` |
| Table 2 | `tex/tab_tax_arc.tex` | `scripts/tax.jl` |
| Table 3 | `tex/tab_sw_rank.tex` | `scripts/sw.jl` |
| Figure 1 | `figures/sensitivity_band.pdf` | `scripts/figures.jl` |
| Figure 2 | `figures/mr_multiplier_paths.pdf` | `scripts/figures.jl` |
| Figure 3 | `figures/ar_set.pdf` | `scripts/figures.jl` |
| Table OA.1 | `tex/tab_tax_influence.tex` | `scripts/tax.jl` |
| Table OA.2 | `tex/tab_tax_blocklength.tex` | `scripts/tax.jl` |
| Table OA.4 | `tex/tab_sw_robust.tex` | `scripts/sw.jl` |
| Table OA.5 | `tex/mc_table.tex` | `scripts/mc.jl` |
| Table OA.6 | `tex/mc_hac.tex` | `scripts/mc.jl` |
| Figure OA.1 | `figures/joint_paths.pdf` | `scripts/figures.jl` |

Table OA.3 lists the proxies in each block and involves no computation. Other numbers in the text are in `output/tax_results.json`, `output/sw_results.json`, and `output/mc_result.json`.

`tex/eq_sw_S.tex` contains the estimated leakage matrix for the Stock and Watson system reported in Online Appendix OA.5.

## Data

| File | Source |
|---|---|
| `data/MR2013_AER_DATASET.xlsx` | Data of Mertens and Ravn (2013), from the replication package of Mertens and Ravn (2019) |
| `data/MR2013_quarterly.csv` | The series used here, 1950:Q1–2006:Q4. The seven VAR variables, the centered proxies `m_PI` and `m_CI`, and the narrative series `T_PI` and `T_CI` from which they are constructed |
| `data/SW2012DATA/Z.csv`, `eps.csv` | The proxies and the innovations to the six factors, from the replication files of Stock and Watson (2012) |

## References

- Mertens, K. and Ravn, M. O. (2013). The dynamic effects of personal and corporate income tax changes in the United States. *American Economic Review*, 103:1212–1247.
- Mertens, K. and Ravn, M. O. (2019). The dynamic effects of personal and corporate income tax changes in the United States: Reply. *American Economic Review*, 109(7):2679–2691.
- Stock, J. H. and Watson, M. W. (2012). Disentangling the channels of the 2007–2009 recession. *Brookings Papers on Economic Activity*, 43:81–135.
