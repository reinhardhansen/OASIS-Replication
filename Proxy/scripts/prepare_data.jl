# prepare_data.jl -- converts the Quarterly sheet of the Mertens-Ravn data set
# (data/MR2013_AER_DATASET.xlsx, from the Mertens and Ravn 2019 replication package)
# into data/MR2013_quarterly.csv, which the other scripts read.  Requires XLSX.jl.
# If the CSV already exists, the script only verifies that the two files agree.

module PrepareData

using XLSX

const ROOT = dirname(@__DIR__)
const COLS = ["DATES", "APITR", "ACITR", "PITB", "CITB", "GOV", "RGDP", "DEBT", "m_PI", "m_CI", "T_PI", "T_CI"]

tofloat(x) = (x === missing || x === nothing || x == "") ? NaN : Float64(x)

function run()
    xf = XLSX.readxlsx(joinpath(ROOT, "data", "MR2013_AER_DATASET.xlsx"))
    A = xf["Quarterly"][:]
    hdr = [string(x) for x in A[1, :]]
    idx = [findfirst(==(c), hdr) for c in COLS]
    any(isnothing, idx) && error("missing columns in the Quarterly sheet")
    body = A[2:end, idx]
    keep = [!all(x -> x === missing, body[i, :]) for i in 1:size(body, 1)]
    X = tofloat.(body[keep, :])
    out = joinpath(ROOT, "data", "MR2013_quarterly.csv")
    if isfile(out)
        # The shipped CSV is kept unless the conversion reproduces it, such that a
        # problem with the Excel reader cannot change the input to the analysis.
        oldrows = [split(l, ',') for l in readlines(out)[2:end] if !isempty(l)]
        length(oldrows) == size(X, 1) || error("the Excel sheet has $(size(X, 1)) quarters, the shipped CSV $(length(oldrows))")
        old = [isempty(strip(r[j])) ? NaN : parse(Float64, r[j]) for r in oldrows, j in 1:length(COLS)]
        d = maximum(abs.(filter(!isnan, old .- X)))
        println("Excel sheet and shipped CSV agree; max abs difference ", d)
        d < 1e-12 || error("the Excel sheet differs from the shipped CSV (max abs difference $d); CSV left unchanged")
        return nothing
    end
    open(out, "w") do io
        println(io, join(COLS, ","))
        for i in 1:size(X, 1)
            println(io, join([isnan(x) ? "" : repr(x) for x in X[i, :]], ","))
        end
    end
    println("wrote ", out, " (", size(X, 1), " quarters)")
end

end # module
