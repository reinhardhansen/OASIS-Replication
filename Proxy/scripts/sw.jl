# sw.jl -- rank diagnostics for the Stock and Watson (2012) proxy system.
# Writes output/sw_results.json, tex/tab_sw_rank.tex, tex/tab_sw_robust.tex, tex/eq_sw_S.tex.

module SWApp

include(joinpath(@__DIR__, "..", "src", "ProxyLib.jl"))
using .ProxyLib
using LinearAlgebra, Statistics, Printf

const KS = [3, 4, 2, 2, 3, 3]
const NAMES = ["Oil", "Monetary", "Productivity", "Uncertainty", "Liquidity/Financial", "Fiscal"]
const LAGS = (0, 2, 4, 8)
const ROOT = dirname(@__DIR__)
const OUT, TEX = joinpath(ROOT, "output"), joinpath(ROOT, "tex")

symfun(M, f) = (F = eigen(Symmetric((M + M') / 2)); F.vectors * Diagonal(f.(F.values)) * F.vectors')

function pairwise_cov(X, Y)
    C = fill(NaN, size(X, 2), size(Y, 2))
    for i in 1:size(X, 2), j in 1:size(Y, 2)
        v = .!isnan.(X[:, i]) .& .!isnan.(Y[:, j])
        m = count(v)
        if m > 1
            xi, yj = X[v, i], Y[v, j]
            C[i, j] = dot(xi .- mean(xi), yj .- mean(yj)) / (m - 1)
        end
    end
    C
end

function block_tests(Zi, e)
    T, k = size(Zi)
    n = size(e, 2)
    Zc, ec = Zi .- mean(Zi, dims = 1), e .- mean(e, dims = 1)
    Szz, See, Sze = Zc' * Zc / T, ec' * ec / T, Zc' * ec / T
    G = symfun(Szz, w -> 1 / sqrt(w))
    F = symfun(See, w -> 1 / sqrt(w))
    Th = G * Sze * F
    U, sv, V = svd(Th; full = true)
    lam = clamp.(sv .^ 2, 0.0, 0.999999)
    tail = lam[2:end]
    df = (k - 1) * (n - 1)
    J = -T * sum(log.(1 .- tail))
    Jb = -(T - 1 - (k + n + 1) / 2) * sum(log.(1 .- tail))
    Aperp, Bperp = U[:, 2:end], V[:, 2:end]
    L = Aperp' * G * Zc'                 # (k-1) x T
    R = Bperp' * F * ec'                 # (n-1) x T
    S = zeros(T, (k - 1) * (n - 1))
    for t in 1:T
        S[t, :] = vec(L[:, t] * R[:, t]')     # vec of (k-1) x (n-1), column-major
    end
    lamhat = vec(mean(S, dims = 1))
    rob = Dict{String,Any}()
    for Lg in LAGS
        Om = bartlett_hac(S, Lg)
        stat = T * dot(lamhat, Om \ lamhat)
        rob[string(Lg)] = Dict("stat" => stat, "p" => chi2_sf(stat, df))
    end
    Dict("T" => T, "k" => k, "df" => df, "lam1" => lam[1], "J" => J, "p" => chi2_sf(J, df),
         "J_bartlett" => Jb, "p_bartlett" => chi2_sf(Jb, df), "robust" => rob)
end

function log_contraction(H; tol = 1e-12, mx = 5000)
    v = zeros(size(H, 1))
    for _ in 1:mx
        om = exp.(v)
        d = diag(symfun(H .* (om * om'), sqrt))
        maximum(abs.(d .- 1)) < tol && return exp.(v)
        v .-= log.(d)
    end
    error("log contraction did not converge")
end

function descriptive(Z, eps)
    See, Szz, SZe = pairwise_cov(eps, eps), pairwise_cov(Z, Z), pairwise_cov(Z, eps)
    Fi = inv(See)
    B = zeros(size(Z, 2), length(KS))
    lam1 = Float64[]
    i0 = 0
    for (i, k) in enumerate(KS)
        idx = i0+1:i0+k
        Sb = Szz[idx, idx]
        ish = symfun(Sb, w -> 1 / sqrt(w)); sh = symfun(Sb, sqrt)
        Gi = ish * SZe[idx, :] * Fi * SZe[idx, :]' * ish
        F = eigen(Symmetric((Gi + Gi') / 2))
        q = F.vectors[:, end]
        push!(lam1, F.values[end])
        tau = sign((sh * q)[1]); tau == 0 && (tau = 1.0)
        B[idx, i] = tau .* (ish * q)
        i0 += k
    end
    H = B' * SZe * Fi * SZe' * B
    H = (H + H') / 2
    om = log_contraction(H)
    alpha = 1 ./ om
    S = symfun(Diagonal(om) * H * Diagonal(om), sqrt)
    Dict("H" => H, "S" => S, "alpha2" => alpha .^ 2, "s2dot" => lam1 ./ alpha .^ 2, "lam1_pairwise" => lam1,
         "minH" => minimum(eigvals(Symmetric(H))))
end

fmtp(p) = p < 0.001 ? "\$<0.001\$" : @sprintf("%.3f", p)

function run()
    mkpath(OUT); mkpath(TEX)
    _, Z = read_simple_csv(joinpath(ROOT, "data", "SW2012DATA", "Z.csv"); dropcols = 1)
    _, eps = read_simple_csv(joinpath(ROOT, "data", "SW2012DATA", "eps.csv"); dropcols = 1)
    T = min(size(Z, 1), size(eps, 1))
    Z, eps = Z[1:T, :], eps[1:T, :]
    res = Dict{String,Any}("n" => size(eps, 2), "bonferroni" => 0.05 / length(KS), "blocks" => Dict{String,Any}())
    i0 = 0
    for (nm, k) in zip(NAMES, KS)
        cols = i0+1:i0+k; i0 += k
        ok = vec(.!any(isnan.(Z[:, cols]), dims = 2)) .& vec(.!any(isnan.(eps), dims = 2))
        res["blocks"][nm] = block_tests(Z[ok, cols], eps[ok, :])
    end
    See, Szz, Sze = pairwise_cov(eps, eps), pairwise_cov(Z, Z), pairwise_cov(Z, eps)
    i0 = 0
    for (nm, k) in zip(NAMES, KS)
        idx = i0+1:i0+k; i0 += k
        ish = symfun(Szz[idx, idx], w -> 1 / sqrt(w))
        G = ish * Sze[idx, :] * (See \ Sze[idx, :]') * ish
        lam = sort(eigvals(Symmetric((G + G') / 2)); rev = true)
        b = res["blocks"][nm]
        b["lam1_pairwise"] = lam[1]
        b["J_pairwise"] = -b["T"] * sum(log.(1 .- clamp.(lam[2:end], 0, 0.999999)))
        b["p_pairwise"] = chi2_sf(b["J_pairwise"], b["df"])
    end
    d = descriptive(Z, eps)
    res["descriptive"] = d
    write_json(joinpath(OUT, "sw_results.json"), res)

    rows = String[]
    for (i, nm) in enumerate(NAMES)
        b = res["blocks"][nm]
        push!(rows, @sprintf("        %-20s & %d & %d & %.3f & %.3f & %5.2f & %d & %s & %s \\\\", nm, b["k"], b["T"],
              d["alpha2"][i], b["lam1"], b["J"], b["df"], fmtp(b["p"]), fmtp(b["p_bartlett"])))
    end
    write(joinpath(TEX, "tab_sw_rank.tex"), replace(RANK_TEMPLATE, "<<ROWS>>" => join(rows, "\n")))
    rows = String[]
    for nm in NAMES
        b = res["blocks"][nm]
        push!(rows, @sprintf("        %-20s & %d & %5.2f & %5.2f & %s & %s & %s & %s \\\\", nm, b["T"], b["J"], b["J_pairwise"],
              [fmtp(b["robust"][string(L)]["p"]) for L in LAGS]...))
    end
    write(joinpath(TEX, "tab_sw_robust.tex"), replace(ROBUST_TEMPLATE, "<<ROWS>>" => join(rows, "\n")))
    S = d["S"]
    lines = [join([i == j ? "1" : @sprintf("%.3f", S[i, j]) for j in 1:6], " & ") * " \\\\" for i in 1:6]
    write(joinpath(TEX, "eq_sw_S.tex"), "% Generated by julia/scripts/sw.jl\n" * join(lines, "\n") * "\n")
    for nm in NAMES
        b = res["blocks"][nm]
        @printf("%-20s T=%3d J=%6.2f p=%.4f pB=%.4f pHAC4=%.4f\n", nm, b["T"], b["J"], b["p"], b["p_bartlett"], b["robust"]["4"]["p"])
    end
    res
end

const RANK_TEMPLATE = raw"""% Generated by julia/scripts/sw.jl. Do not edit by hand.
\begin{table}[htbp]
    \caption{Rank Diagnostics for the Stock and Watson (2012) Proxy Blocks}
    \label{tab:rank_tests}
    \centering
    \setlength{\tabcolsep}{4.5pt}
    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l cc cc cccc@{}}
        \toprule
        & & & & & \multicolumn{4}{c}{Rank-one null} \\
        \cmidrule(lr){6-9}
        Shock category & $k_i$ & $T_i$ & $\hat\alpha_i^2$ & $\hat\lambda_{i,1}$ & $\mathcal{J}_i$ & df & $p$ & $p_{\mathrm{B}}$ \\
        \midrule
<<ROWS>>
        \bottomrule
    \end{tabular*}
    \begin{minipage}{\textwidth}
    \vspace{0.5em}
    \footnotesize\textit{Notes:} $k_i$ is the number of proxies in block $i$ and $T_i$ the number of quarters in which they and the six factor innovations are all observed. $\hat\alpha_i^2$ is the signal strength in the six-block system with pairwise-complete covariances, and $\hat\lambda_{i,1}$ the largest squared canonical correlation on the block-complete sample. $\mathcal{J}_i$ is the statistic~(\ref{eq:J_trace}) with $(k_i-1)(n-1)$ degrees of freedom. $p$ uses the $\chi^2$ reference, and $p_{\mathrm{B}}$ uses the Bartlett-type multiplier $T_i-1-(k_i+n+1)/2$ in place of $T_i$. The Bonferroni threshold for six blocks is $0.05/6\approx0.0083$.
    \end{minipage}
\end{table}
"""

const ROBUST_TEMPLATE = raw"""% Generated by julia/scripts/sw.jl. Do not edit by hand.
\begin{table}[htbp]
    \caption{Construction and Robustness of the Rank Diagnostics}
    \label{tab:sw_robust}
    \centering
    \setlength{\tabcolsep}{4.5pt}
    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l c cc cccc@{}}
        \toprule
        & & \multicolumn{2}{c}{$\mathcal{J}_i$} & \multicolumn{4}{c}{$p_{\mathrm{HAC}}$, Bartlett bandwidth} \\
        \cmidrule(lr){3-4}\cmidrule(lr){5-8}
        Shock category & $T_i$ & Block-complete & Pairwise & $0$ & $2$ & $4$ & $8$ \\
        \midrule
<<ROWS>>
        \bottomrule
    \end{tabular*}
    \begin{minipage}{\textwidth}
    \vspace{0.5em}
    \footnotesize\textit{Notes:} $\mathcal{J}_i$ is the statistic~(\ref{eq:J_trace}) computed from the block-complete sample and from pairwise-complete second moments, both using $T_i$ as the multiplier. $p_{\mathrm{HAC}}$ is the $p$-value of the projected rank statistic with a Bartlett covariance estimator and the stated bandwidth, referred to $\chi^2_{(k_i-1)(n-1)}$. Table~\ref{tab:mc_hac} reports its simulated size.
    \end{minipage}
\end{table}
"""

end # module
