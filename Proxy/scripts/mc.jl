# mc.jl -- Monte Carlo for the rank diagnostic (Online Appendix OA.6), ported from
# Julia/mc_ranktest.jl with the seed 19421021 and the chi-square tail from ProxyLib.
# Writes output/mc_result.json and tex/mc_table.tex.

module MCRankTest

include(joinpath(@__DIR__, "..", "src", "ProxyLib.jl"))
include(joinpath(@__DIR__, "sw.jl"))          # block_tests: the projected HAC rank statistic
using .ProxyLib: chi2_sf, write_json
using LinearAlgebra, Random, Statistics, Printf

const n    = 6
const MC   = 2000
const BURN = 500
const SEED = 19421021
const S12  = 0.4
const ROOT = dirname(@__DIR__)
const OUT, TEX = joinpath(ROOT, "output"), joinpath(ROOT, "tex")
const HACLAGS = (0, 2, 4, 8)

# mild contemporaneous mixing of the six innovations; unit diagonal, modest off-diagonals
const Pmix = [1.0 0.3 0.2 0.1 0.2 0.1;
              0.2 1.0 0.1 0.3 0.1 0.2;
              0.1 0.2 1.0 0.2 0.3 0.1;
              0.3 0.1 0.2 1.0 0.1 0.2;
              0.1 0.3 0.1 0.2 1.0 0.2;
              0.2 0.1 0.3 0.1 0.2 1.0]

# Panel A: one design per empirical block, (name, k_i, T_i, alpha_i^2)
const BLOCKS = [("Oil",            3, 135, 0.198),
                ("Monetary",       4,  28, 0.445),
                ("Productivity",   2, 178, 0.237),
                ("Uncertainty",    2, 104, 0.364),
                ("Liq./Financial", 3,  75, 0.320),
                ("Fiscal",         3, 190, 0.041)]

# Panel B: dimension held against a fixed sample size and signal strength
const GENERIC = [(k, 210, a) for k in (2, 3, 4) for a in (0.30, 0.05)]


"Eigenvalues of Szz^{-1/2} Sze See^{-1} Sez Szz^{-1/2}, descending, clipped to [0, 0.999999]."
function eigs_JT(eps, Z)
    t   = size(eps, 1)
    Se  = eps' * eps / t
    Szz = Z' * Z / t
    Sze = Z' * eps / t
    Hn  = Sze * (Symmetric(Se) \ permutedims(Sze))
    w, v  = eigen(Symmetric(Szz))
    iroot = v * Diagonal(w .^ (-0.5)) * v'
    lam   = sort(eigvals(Symmetric(iroot * Hn * iroot)); rev = true)
    clamp.(lam, 0.0, 0.999999)
end

function sigma_eta(phi1, alpha_lvl)
    q = dot(phi1, phi1)
    sqrt(q * (1.0 / alpha_lvl - (1.0 + S12^2)))
end

"""
Standard innovations and the volatility multiplier.  design 0: i.i.d.; design 1: the six
shocks share a common GARCH(1,1) volatility factor; design 2: the same factor also scales the
proxy measurement errors.  Returns (u, v) with u the T x n shocks and v the T-vector sqrt(h_t)
(ones for design 0), which one_rep applies to eta when design == 2.
"""
function draw_u(rng, T, design)
    ut = randn(rng, BURN + T, n)
    design == 0 && return (ut[BURN+1:end, :], ones(T))
    h = Vector{Float64}(undef, BURN + T)
    h[1] = 1.0
    for t in 2:BURN+T
        h[t] = 0.10 + 0.85 * h[t-1] + 0.05 * h[t-1] * ut[t-1, 1]^2
    end
    v = sqrt.(h[BURN+1:end])
    (ut[BURN+1:end, :] .* v, v)
end

"""
One replication. Returns rejections at 5% of the trace statistic (raw and with the Bartlett
multiplier) and of the projected HAC statistic for the bandwidths in HACLAGS, and the HAC statistics.
"""
function one_rep(rng, k, T, alpha_lvl, design, rank2)
    u, v = draw_u(rng, T, design)
    eps  = u * Pmix'
    phi1 = collect(range(1.0, 0.6; length = k))
    Z    = (u[:, 1] .+ S12 .* u[:, 2]) * phi1'
    eta  = randn(rng, T, k)
    design == 2 && (eta = eta .* v)
    Z    = Z .+ sigma_eta(phi1, alpha_lvl) .* eta
    if rank2
        phi2 = zeros(k)
        phi2[end] = 1.2
        Z = Z .+ u[:, 2] * phi2'
    end
    tup  = hcat(eps, Z)
    tup  = tup .- mean(tup, dims = 1)
    lam  = eigs_JT(tup[:, 1:n], tup[:, n+1:end])
    tail = lam[2:end]
    df   = (k - 1) * (n - 1)
    lsum = sum(log.(1 .- tail))
    J    = -T * lsum
    Jb   = -(T - 1 - (k + n + 1) / 2) * lsum
    b = SWApp.block_tests(tup[:, n+1:end], tup[:, 1:n])
    hst = [b["robust"][string(L)]["stat"] for L in HACLAGS]
    hp  = [b["robust"][string(L)]["p"] <= 0.05 for L in HACLAGS]
    (chi2_sf(J, df) <= 0.05, chi2_sf(Jb, df) <= 0.05, hp, hst)
end

# deterministic, collision-free seed per design cell
cell_seed(k, T, a, design, rank2) =
    SEED + 10_000_000 * k + 1_000 * T + round(Int, 1000 * a) + 1_000_000 * design + 500_000 * Int(rank2)

function cell(tag, k, T, a; observed = nothing)
    out = Dict{String,Float64}()
    for design in (0, 1, 2), rank2 in (false, true)
        rng  = Xoshiro(cell_seed(k, T, a, design, rank2))
        rej  = falses(MC)
        rejb = falses(MC)
        hrej = falses(MC, length(HACLAGS))
        hst  = zeros(MC, length(HACLAGS))
        for m in 1:MC
            rej[m], rejb[m], hrej[m, :], hst[m, :] = one_rep(rng, k, T, a, design, rank2)
        end
        key = "$(tag)_garch$(design)_rank2$(Int(rank2))"
        out[key] = mean(rej)
        out[key * "_bartlett"] = mean(rejb)
        for (l, L) in enumerate(HACLAGS)
            out[key * "_hac$L"] = mean(hrej[:, l])
            # share of null draws at least as large as the observed statistic (simulated p-value)
            if design == 0 && !rank2 && observed !== nothing
                out["$(tag)_simp_hac$L"] = mean(hst[:, l] .>= observed["robust"][string(L)]["stat"])
            end
        end
    end
    out
end

fmt3(x) = @sprintf("%.3f", x)

function write_table(res)
    A = String[]
    for (nm, k, T, a) in BLOCKS
        c = [res["A_$(nm)_garch$(g)_rank2$(r)"] for r in (0, 1) for g in (0, 1, 2)]
        push!(A, "        " * rpad(nm, 15) * " & $k & $T & $(fmt3(a)) & " * join(fmt3.(c), " & ") * " \\\\")
    end
    B = String[]
    for (k, T, a) in GENERIC
        c = [res["B_k$(k)_a$(a)_garch$(g)_rank2$(r)"] for r in (0, 1) for g in (0, 1, 2)]
        push!(B, "        " * rpad("", 15) * " & $k & $T & $(fmt3(a)) & " * join(fmt3.(c), " & ") * " \\\\")
    end
    body = replace(TABLE_TEMPLATE, "<<A>>" => join(A, "\n"), "<<B>>" => join(B, "\n"))
    open(joinpath(TEX, "mc_table.tex"), "w") do io
        write(io, body)
    end
    println(join(A, "\n")); println(); println(join(B, "\n"))
    H = String[]
    for (nm, k, T, a) in BLOCKS
        key = "A_$(nm)_garch0_rank20"
        sz = [res[key], res[key * "_bartlett"], res[key * "_hac0"], res[key * "_hac4"], res[key * "_hac8"]]
        sp = haskey(res, "A_$(nm)_simp_hac4") ? fmt3(res["A_$(nm)_simp_hac4"]) : ""
        ap = haskey(res, "A_$(nm)_obsp_hac4") ? fmtp(res["A_$(nm)_obsp_hac4"]) : ""
        push!(H, "        " * rpad(nm, 15) * " & $k & $T & " * join(fmt3.(sz), " & ") * " & $ap & $sp \\\\")
    end
    open(joinpath(TEX, "mc_hac.tex"), "w") do io
        write(io, replace(HAC_TEMPLATE, "<<A>>" => join(H, "\n")))
    end
    println(join(H, "\n"))
end

fmtp(p) = p < 0.001 ? "\$<0.001\$" : @sprintf("%.3f", p)

const HAC_TEMPLATE = raw"""% Generated by julia/scripts/mc.jl. Do not edit by hand.
\begin{table}[htbp]
    \caption{Size of the Rank Statistics Under the Rank-One Null (Nominal $5\%$)}
    \label{tab:mc_hac}
    \centering
    \setlength{\tabcolsep}{4.5pt}
    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l cc cc ccc cc@{}}
        \toprule
        & & & \multicolumn{2}{c}{$\mathcal{J}_i$} & \multicolumn{3}{c}{HAC, bandwidth} & \multicolumn{2}{c}{$p$, HAC, $4$ lags} \\
        \cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}
        Design & $k_i$ & $T_i$ & $\chi^2$ & Bartlett & $0$ & $4$ & $8$ & Asympt. & Simul. \\
        \midrule
<<A>>
        \bottomrule
    \end{tabular*}
    \begin{minipage}{\textwidth}
    \vspace{0.5em}
    \footnotesize\textit{Notes:} Rejection rates at the nominal $5\%$ level over $2{,}000$ replications of the i.i.d.\ designs of Panel A of Table~\ref{tab:mc_ranktest}, under the rank-one null. $\mathcal{J}_i$ is the trace statistic~(\ref{eq:J_trace}) with the $\chi^2$ reference and with the Bartlett-type multiplier. ``HAC'' is the projected rank statistic of Section~\ref{sec:ranktest} with a Bartlett covariance estimator and the stated bandwidth, referred to $\chi^2_{(k_i-1)(n-1)}$. The last two columns give the $p$-value of the observed HAC statistic with four lags in Table~\ref{tab:sw_robust} from the $\chi^2$ reference and as the share of simulated null statistics that exceed it. The simulated $p$-values describe these designs and are not a general correction.
    \end{minipage}
\end{table}
"""

const TABLE_TEMPLATE = raw"""% Generated by julia/scripts/mc.jl. Do not edit by hand.
\begin{table}[htbp]
    \caption{Size and Power of the Rank Diagnostic Under Its $\chi^2$ Reference (Nominal $5\%$)}
    \label{tab:mc_ranktest}
    \centering
    \setlength{\tabcolsep}{4.5pt}
    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l ccc ccc ccc@{}}
        \toprule
        & & & & \multicolumn{3}{c}{Size (rank one)} & \multicolumn{3}{c}{Power (rank two)} \\
        \cmidrule(lr){5-7} \cmidrule(lr){8-10}
        Design & $k_i$ & $T_i$ & $\alpha_i^2$ & i.i.d. & GARCH & shared & i.i.d. & GARCH & shared \\
        \midrule
        \multicolumn{10}{@{}l}{\textit{A. Calibrated to the six Stock--Watson blocks}} \\
<<A>>
        \addlinespace
        \multicolumn{10}{@{}l}{\textit{B. Block dimension at fixed sample size and signal strength}} \\
<<B>>
        \bottomrule
    \end{tabular*}
    \begin{minipage}{\textwidth}
    \vspace{0.5em}
    \footnotesize\textit{Notes:} Rejection rates over $2{,}000$ replications with $n=6$ innovations, using the $\chi^2_{(k_i-1)(n-1)}$ reference for the statistic~(\ref{eq:J_trace}). In panel A, $k_i$, $T_i$, and $\alpha_i^2$ are those of the corresponding block in Table~\ref{tab:rank_tests}. In panel B, $T=210$. The signal strengths are those under the rank-one null. In the GARCH design the six shocks share a volatility factor, which in the shared design also scales the measurement errors. Rejection rates with the Bartlett-type multiplier are stored in \texttt{mc\_result.json} in the replication package.
    \end{minipage}
\end{table}
"""

function run(sw = nothing)
    mkpath(OUT); mkpath(TEX)
    res = Dict{String,Any}("MC" => MC, "n" => n, "seed" => SEED)
    t0  = time()
    for (i, (nm, k, T, a)) in enumerate(BLOCKS)
        obs = sw === nothing ? nothing : sw["blocks"][SWApp.NAMES[i]]
        merge!(res, cell("A_$nm", k, T, a; observed = obs))
        obs === nothing || (res["A_$(nm)_obsp_hac4"] = obs["robust"]["4"]["p"])
        println("A ", rpad(nm, 15), " k=", k, " T=", T, " a2=", a, "   ", round(time() - t0, digits = 1), "s")
        flush(stdout)
    end
    for (k, T, a) in GENERIC
        merge!(res, cell("B_k$(k)_a$(a)", k, T, a))
        println("B ", rpad("", 15), " k=", k, " T=", T, " a2=", a, "   ", round(time() - t0, digits = 1), "s")
        flush(stdout)
    end
    write_json(joinpath(OUT, "mc_result.json"), res)
    write_table(res)
    println("DONE ", round(time() - t0, digits = 1), "s")
    res
end

end # module

