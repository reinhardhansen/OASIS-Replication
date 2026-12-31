# run_all.jl -- single entry point for the replication of
# Francis, Hansen and Tong, "Proxy VARs with Cross-Shock Leakage".
#
#   julia --project=. run_all.jl            full run (10,000 bootstrap draws per block length)
#   julia --project=. run_all.jl --quick    1,000 draws, for a test of the setup
#   julia --project=. run_all.jl --copy     also copy tables and figures into the paper folder
#
# Outputs: output/*.json, output/tax_ar_grid.csv, tex/*.tex, figures/*.pdf

using Printf
const ROOT = @__DIR__
const QUICK = "--quick" in ARGS
const COPY = "--copy" in ARGS
const NB = QUICK ? 1_000 : 10_000

t0 = time()
step(msg) = @printf("[%6.1f s] %s\n", time() - t0, msg)

step("data")
try
    include(joinpath(ROOT, "scripts", "prepare_data.jl"))
    Base.invokelatest(PrepareData.run)
catch e
    @warn "Could not convert the Excel file (is XLSX.jl installed?). Using the shipped data/MR2013_quarterly.csv." exception = e
end

step("tax application")
include(joinpath(ROOT, "scripts", "tax.jl"))
R = Base.invokelatest(TaxApp.run; nboot = NB, nsens = NB)

step("Stock-Watson rank diagnostics")
include(joinpath(ROOT, "scripts", "sw.jl"))
SW = Base.invokelatest(SWApp.run)

step("Monte Carlo for the rank diagnostic")
include(joinpath(ROOT, "scripts", "mc.jl"))
Base.invokelatest(MCRankTest.run, SW)

step("figures")
include(joinpath(ROOT, "scripts", "figures.jl"))
Base.invokelatest(TaxFigures.run, R)

if COPY
    paper = dirname(ROOT)
    for f in readdir(joinpath(ROOT, "tex"))
        cp(joinpath(ROOT, "tex", f), joinpath(paper, f); force = true)
    end
    mkpath(joinpath(paper, "Figures"))
    for f in readdir(joinpath(ROOT, "figures"))
        cp(joinpath(ROOT, "figures", f), joinpath(paper, "Figures", f); force = true)
    end
    step("copied tables to $(paper) and figures to $(joinpath(paper, "Figures"))")
end
step("done")
