"""
    ProxyLib

Routines for the applications in Francis, Hansen and Tong, "Proxy VARs with
Cross-Shock Leakage". Only the Julia standard library is used.

Conventions
* Reduced-form VAR(p) with an intercept, estimated by least squares; Sigma = e'e/T.
* Proxy moments use centred proxies: Szz = cov(z), SeZ = cov(e, z).
* Standardised proxies zbar = D z with D = diag(Szz)^(-1/2); SeZbar = SeZ D.
* Cross-moment matrix H = SeZbar' inv(Sigma) SeZbar.
* Impact columns are normalised to a cut of one unit in the own policy variable:
  column j = -B0[:, j] / B0[j, j].
"""
module ProxyLib

using LinearAlgebra, Random, Statistics, Printf

export lagmat, var_ols, companion_paths, companion_radius, moments, symsqrt, rot,
       normalise_cut, joint_intervention, symmetric_point, impact_from_Phibar,
       own_proxy, mertens_ravn, leakage_of_impact, bisect, Arc, at_psi, at_theta,
       MBB, draw, hall, efron, bartlett_hac, AR, arstat, arstat_means, arlimit, armin_limit, arstat_grid,
       chi2_sf, write_json, read_simple_csv, mr_adjustment, fixed_combination_intervention,
       record_feasibility, centre_nonzero

# ------------------------------------------------------------------ VAR
"Regressors [y_{t-1}, ..., y_{t-p}, 1] for t = p+1, ..., T."
function lagmat(Y::AbstractMatrix, p::Int)
    Tf = size(Y, 1)
    X = hcat([Y[(p-l):(Tf-1-l), :] for l in 0:p-1]...)
    hcat(X, ones(Tf - p))
end

function var_ols(Y::AbstractMatrix, p::Int)
    X = lagmat(Y, p)
    Yt = Y[p+1:end, :]
    B = X \ Yt
    (B, Yt - X * B, X)
end

"Responses h = 0, ..., H-1 to an impact column, from coefficients B (lag blocks, then intercept)."
function companion_paths(B::AbstractMatrix, impact::AbstractVector, p::Int, H::Int)
    n = length(impact)
    A = [Matrix(B[(l-1)*n+1:l*n, :]') for l in 1:p]
    out = zeros(H, n)
    out[1, :] = impact
    for h in 1:H-1
        acc = zeros(n)
        for l in 1:p
            h - l >= 0 && (acc .+= A[l] * out[h-l+1, :])
        end
        out[h+1, :] = acc
    end
    out
end

function companion_radius(B::AbstractMatrix, p::Int)
    n = size(B, 2)
    top = hcat([Matrix(B[(l-1)*n+1:l*n, :]') for l in 1:p]...)
    C = vcat(top, hcat(Matrix(1.0I, n * (p - 1), n * (p - 1)), zeros(n * (p - 1), n)))
    maximum(abs.(eigvals(C)))
end

# ------------------------------------------------------------ moments
function moments(res::AbstractMatrix, z::AbstractMatrix)
    T = size(res, 1)
    Sigma = res' * res / T
    zc = z .- mean(z, dims = 1)
    Szz = zc' * zc / T
    SeZ = res' * zc / T
    D = Diagonal(1 ./ sqrt.(diag(Szz)))
    SeZbar = SeZ * D
    H = SeZbar' * (Sigma \ SeZbar)
    H = (H + H') / 2
    (Sigma = Sigma, SeZ = SeZ, SeZbar = SeZbar, H = H, T = T)
end

function symsqrt(M::AbstractMatrix)
    F = eigen(Symmetric((M + M') / 2))
    F.vectors * Diagonal(sqrt.(max.(F.values, 0.0))) * F.vectors'
end

rot(psi) = [cos(psi) -sin(psi); sin(psi) cos(psi)]

# ------------------------------------------------- identification (r = 2)
normalise_cut(B0::AbstractMatrix) = hcat([-B0[:, j] ./ B0[j, j] for j in 1:size(B0, 2)]...)

"Responses to a cut of one unit in each policy variable with the others held fixed on impact."
joint_intervention(SeZ::AbstractMatrix; policy = [1, 2]) = -(SeZ / SeZ[policy, :])

function symmetric_point(H::AbstractMatrix)
    rho = H[1, 2] / sqrt(H[1, 1] * H[2, 2])
    s = abs(rho) > 1e-14 ? (1 - sqrt(1 - rho^2)) / rho : 0.0
    a = sqrt.(diag(H) ./ (1 + s^2))
    Phib = Diagonal(a) * [1.0 s; s 1.0]
    (rho = rho, s = s, alpha = a, Phibar = Phib)
end

"Sigma_{e,zbar} = B0 Phibar'  =>  B0 = SeZbar inv(Phibar')."
impact_from_Phibar(SeZbar, Phib) = SeZbar / Phib'

own_proxy(SeZ) = normalise_cut(SeZ)

nsqrt(x) = x >= 0 ? sqrt(x) : NaN

"""
The rotation-free part of doIRFs.m: b11iSig maps the K adjusted tax-rate innovations into
the observed tax-rate innovations, b21iSig maps them into the other innovations, and STSTp is
their covariance. None of these depends on how the two tax shocks are separated.
"""
function mr_adjustment(Sigma::AbstractMatrix, SeZ::AbstractMatrix; K = 2)
    G1 = SeZ[1:K, 1:K]'
    G2 = SeZ[K+1:end, 1:K]'
    b21ib11 = Matrix((G1 \ G2)')
    S11, S21, S22 = Sigma[1:K, 1:K], Sigma[K+1:end, 1:K], Sigma[K+1:end, K+1:end]
    ZZp = b21ib11 * S11 * b21ib11' - (S21 * b21ib11' + b21ib11 * S21') + S22
    Dm = S21 - b21ib11 * S11
    b12b12p = Dm' * (ZZp \ Dm)
    b11b11p = S11 - b12b12p
    b22b22p = S22 + b21ib11 * (b12b12p - S11) * b21ib11'
    b12ib22 = Matrix((b22b22p' \ (Dm + b21ib11 * b12b12p'))')
    b11iSig = inv(Matrix(1.0I, K, K) - b12ib22 * b21ib11)
    b21iSig = b21ib11 * b11iSig
    STSTp = b11iSig \ Matrix((b11iSig \ Matrix(b11b11p'))')
    (b11iSig = b11iSig, b21iSig = b21iSig, STSTp = STSTp)
end

"""
Port of doIRFs.m (Mertens and Ravn 2019 replication code) for k = 2. Returns the impact
columns, normalised to cuts, for the personal income tax shock (upper-triangular Sigma_T)
and the corporate income tax shock (lower-triangular), and the two unnormalised impact pairs.
"""
function mertens_ravn(Sigma::AbstractMatrix, SeZ::AbstractMatrix; K = 2)
    m = mr_adjustment(Sigma, SeZ; K = K)
    STSTp = m.STSTp
    stack = vcat(m.b11iSig, m.b21iSig)
    s2u = nsqrt(STSTp[2, 2]); bu = STSTp[1, 2] / s2u; s1u = nsqrt(STSTp[1, 1] - bu^2)
    Du = stack * [s1u bu; 0.0 s2u]
    s1l = nsqrt(STSTp[1, 1]); al = STSTp[2, 1] / s1l; s2l = nsqrt(STSTp[2, 2] - al^2)
    Dl = stack * [s1l 0.0; al s2l]
    cols = hcat(-Du[:, 1] ./ Du[1, 1], -Dl[:, 2] ./ Dl[2, 2])
    (cols, Du, Dl)
end

"""
Impact responses to a one-unit cut in policy variable j that hold the other rows of L*eps_P
fixed, where L (r x r) is a fixed linear map of the policy innovations. Column j solves
x = SeZ*c with x[policy[j]] = -1 and (L*x[policy])[i] = 0 for i != j. With L = I this is
joint_intervention. The result does not depend on the selection from the identified set.
"""
function fixed_combination_intervention(SeZ::AbstractMatrix, L::AbstractMatrix; policy = [1, 2])
    r = length(policy)
    SP = SeZ[policy, :]
    out = zeros(size(SeZ, 1), r)
    for j in 1:r
        M = vcat(reshape(Matrix(1.0I, r, r)[j, :], 1, r), L[setdiff(1:r, j), :])
        c = (M * SP) \ vcat(-1.0, zeros(r - 1))
        out[:, j] = SeZ * c
    end
    out
end

"""
Feasibility of an admissible point under the strong common-record interpretation, in which the
composite proxies are functions of the record: Phibar' Czz^{-1} Phibar <= Gamma <= I, with
Gamma = c * diag(s21, s12) * S for some c > 0 (r = 2). Returns lambda_max(G^{-1}A) * lambda_max(G),
which is at most one exactly when a feasible scale c exists.
"""
function record_feasibility(Phibar::AbstractMatrix, Czz::AbstractMatrix)
    S = Phibar ./ diag(Phibar)
    G = Diagonal(abs.([S[2, 1], S[1, 2]])) * S
    G = Symmetric((G + G') / 2)
    A = Symmetric(Phibar' * (Czz \ Phibar))
    w, V = eigen(G)
    minimum(w) <= 0 && return Inf
    Gih = V * Diagonal(w .^ -0.5) * V'
    maximum(eigvals(Symmetric(Gih * A * Gih))) * maximum(w)
end

"Narrative proxy from raw liabilities: nonzero entries minus the mean of the nonzero entries."
centre_nonzero(x::AbstractVector) = (nz = x .!= 0; any(nz) ? ifelse.(nz, x .- sum(x[nz]) / count(nz), 0.0) : zero(x))

"Map an impact pair into (s12, s21) by GLS projection: Phibar' = (D'S^-1 D)^-1 D'S^-1 SeZbar."
function leakage_of_impact(Sigma, SeZbar, Dpair)
    A = Dpair' * (Sigma \ Dpair)
    Phib = Matrix((A \ (Dpair' * (Sigma \ SeZbar)))')
    (Phib[1, 2] / Phib[1, 1], Phib[2, 1] / Phib[2, 2], Phib)
end

# ------------------------------------------------------------ the arc
function bisect(f, lo, hi; n = 200)
    flo = f(lo)
    for _ in 1:n
        mid = (lo + hi) / 2
        fm = f(mid)
        if flo * fm <= 0
            hi = mid
        else
            lo, flo = mid, fm
        end
    end
    (lo + hi) / 2
end

"Low-branch same-sign arc, Phibar(psi) = H^{1/2} R(psi), indexed by theta = (s21-s12)/(s21+s12)."
struct Arc
    H::Matrix{Float64}
    SeZbar::Matrix{Float64}
    Hh::Matrix{Float64}
    psi_s12zero::Float64
    psi_s21zero::Float64
end

function Arc(H::AbstractMatrix, SeZbar::AbstractMatrix)
    Hh = symsqrt(H)
    p12 = bisect(p -> (Hh*rot(p))[1, 2], -0.9, 0.9)
    p21 = bisect(p -> (Hh*rot(p))[2, 1], -0.9, 0.9)
    Arc(Matrix(H), Matrix(SeZbar), Hh, p12, p21)
end

function at_psi(arc::Arc, psi)
    Pb = arc.Hh * rot(psi)
    a1, a2 = Pb[1, 1], Pb[2, 2]
    s12, s21 = Pb[1, 2] / a1, Pb[2, 1] / a2
    B0 = impact_from_Phibar(arc.SeZbar, Pb)
    th = (s21 + s12) != 0 ? (s21 - s12) / (s21 + s12) : NaN
    (psi = psi, a1 = a1, a2 = a2, s12 = s12, s21 = s21, theta = th, cols = normalise_cut(B0), Phibar = Pb)
end

function at_theta(arc::Arc, theta)
    theta >= 1 && return at_psi(arc, arc.psi_s12zero)
    theta <= -1 && return at_psi(arc, arc.psi_s21zero)
    psi = bisect(p -> at_psi(arc, p).theta - theta, arc.psi_s21zero, arc.psi_s12zero)
    at_psi(arc, psi)
end

# ------------------------------------------------ moving-block bootstrap
"""
Residual-based moving-block bootstrap (Jentsch and Lunsford 2019; Mertens and Ravn 2019 code).
Blocks of (e_t, z_t) are drawn jointly. Residuals are centred by their block-position means
and nonzero proxy entries by the block-position means of the nonzero entries, computed once
from the original sample. Data are regenerated from the estimated VAR with the observed
initial conditions.
"""
struct MBB
    Y::Matrix{Float64}
    Z::Matrix{Float64}
    p::Int
    ell::Int
    B::Matrix{Float64}
    res::Matrix{Float64}
    z::Matrix{Float64}
    nblock::Int
    npos::Int
    rcen::Matrix{Float64}
    zcen::Matrix{Float64}
end

function MBB(Y::AbstractMatrix, Z::AbstractMatrix, p::Int, ell::Int)
    B, res, _ = var_ols(Y, p)
    z = Z[p+1:end, :]
    T, n = size(res)
    k = size(z, 2)
    nblock = ceil(Int, T / ell)
    npos = T - ell + 1
    cen = zeros(ell, n)
    zc = zeros(ell, k)
    for j in 1:ell
        rows = j:(T-ell+j)
        cen[j, :] = vec(mean(res[rows, :], dims = 1))
        for c in 1:k
            sub = z[rows, c]
            nz = sub .!= 0
            zc[j, c] = any(nz) ? mean(sub[nz]) : 0.0
        end
    end
    rcen = repeat(cen, nblock)[1:T, :]
    zcen = repeat(zc, nblock)[1:T, :]
    MBB(Matrix(Y), Matrix(Z), p, ell, B, res, z, nblock, npos, rcen, zcen)
end

"""
One bootstrap sample. By default the centred proxies are resampled. If `raw` holds the raw
narrative series (all rows, including the initial conditions), these are resampled instead, and
the means of their nonzero entries are recomputed from the bootstrap sample.
"""
function draw(m::MBB, rng::AbstractRNG; raw = nothing)
    T, n = size(m.res)
    k = size(m.z, 2)
    starts = rand(rng, 1:m.npos, m.nblock)
    rows = vcat([s:s+m.ell-1 for s in starts]...)[1:T]
    U = m.res[rows, :] .- m.rcen
    p = m.p
    if raw === nothing
        M = m.z[rows, :]
        nz = M .!= 0
        M[nz] .-= m.zcen[nz]
    else
        W = raw[p+1:end, :][rows, :]
        M = hcat([centre_nonzero(W[:, c]) for c in 1:k]...)
    end
    Yb = zeros(p + T, n)
    Yb[1:p, :] = m.Y[1:p, :]
    A = m.B[1:end-1, :]
    c = m.B[end, :]
    x = zeros(n * p)
    for t in p+1:p+T
        for l in 1:p
            x[(l-1)*n+1:l*n] = Yb[t-l, :]
        end
        Yb[t, :] = A' * x .+ c .+ U[t-p, :]
    end
    Zb = vcat(m.Z[1:p, :], M)
    (Yb, Zb)
end

"Quantiles over the first dimension, ignoring NaN."
function nanquantile(D::AbstractArray, q)
    sz = size(D)[2:end]
    out = Array{Float64}(undef, sz...)
    for I in CartesianIndices(sz)
        v = filter(!isnan, D[:, Tuple(I)...])
        out[I] = isempty(v) ? NaN : quantile(v, q)
    end
    out
end
nanquantile(D::AbstractVector, q) = (v = filter(!isnan, D); isempty(v) ? NaN : quantile(v, q))

function hall(point, draws, level)
    a = (1 - level) / 2
    qlo, qhi = nanquantile(draws, a), nanquantile(draws, 1 - a)
    (2 .* point .- qhi, 2 .* point .- qlo)
end

function efron(draws, level)
    a = (1 - level) / 2
    (nanquantile(draws, a), nanquantile(draws, 1 - a))
end

# ------------------------------------------- Anderson-Rubin inference
"Centred Bartlett HAC covariance of the rows of G."
function bartlett_hac(G::AbstractMatrix, L::Int)
    T = size(G, 1)
    Gc = G .- mean(G, dims = 1)
    S = Gc' * Gc / T
    for l in 1:L
        Gl = Gc[l+1:end, :]' * Gc[1:end-l, :] / T
        S .+= (1 - l / (L + 1)) .* (Gl + Gl')
    end
    S
end

struct AR
    zt::Matrix{Float64}
    y::Vector{Float64}
    x::Matrix{Float64}
    L::Int
    T::Int
end

"b in E[z_t (y_t - x_t'b)] = 0 collects responses to one-unit increases; instruments residualised on X."
function AR(res, z, X, yidx::Int, Pidx, L::Int)
    zt = z - X * (X \ z)
    AR(zt, res[:, yidx], res[:, Pidx], L, size(res, 1))
end

function arstat(a::AR, b::AbstractVector)
    u = a.y - a.x * b
    G = a.zt .* u
    g = vec(mean(G, dims = 1))
    S = bartlett_hac(G, a.L)
    a.T * dot(g, S \ g)
end

function arlimit(a::AR, d::AbstractVector)
    G = a.zt .* (a.x * d)
    g = vec(mean(G, dims = 1))
    S = bartlett_hac(G, a.L)
    a.T * dot(g, S \ g)
end

"""
Anderson-Rubin statistic for the moments mean(zt .* u) when the long-run covariance accounts for
the estimated means of the nonzero proxy entries. `z` holds the centred proxies and `nzobs` marks
the nonzero raw entries. u = y - x'b gives the statistic at b, and u = x'd its limit along d.
"""
function arstat_means(a::AR, z::AbstractMatrix, nzobs::AbstractMatrix, u::AbstractVector)
    G = a.zt .* u
    g = vec(mean(G, dims = 1))
    kappa = mean(nzobs .* u, dims = 1)
    Psi = G .- z .* (kappa ./ mean(nzobs, dims = 1))
    a.T * dot(g, bartlett_hac(Psi, a.L) \ g)
end

function armin_limit(a::AR; ngrid = 3600)
    phis = range(0, pi; length = ngrid + 1)[1:end-1]
    vals = [arlimit(a, [cos(f), sin(f)]) for f in phis]
    i = argmin(vals)
    (vals[i], phis[i])
end

"Statistic on the grid b1 x b2 (responses to increases), using the quadratic form of the HAC matrix."
function arstat_grid(a::AR, b1::AbstractVector, b2::AbstractVector)
    G6 = hcat(a.zt .* a.y, a.zt .* a.x[:, 1], a.zt .* a.x[:, 2])
    m6 = vec(mean(G6, dims = 1))
    O6 = bartlett_hac(G6, a.L)
    blk(i, j) = O6[2i-1:2i, 2j-1:2j]
    out = zeros(length(b1), length(b2))
    for (i, x1) in enumerate(b1), (j, x2) in enumerate(b2)
        c = (1.0, -x1, -x2)
        g = m6[1:2] .- x1 .* m6[3:4] .- x2 .* m6[5:6]
        Om = zeros(2, 2)
        for r in 1:3, s in 1:3
            Om .+= (c[r] * c[s]) .* blk(r, s)
        end
        out[i, j] = a.T * dot(g, Om \ g)
    end
    out
end

# ------------------------------------------------ chi-square tail
"Regularised upper incomplete gamma Q(a, x) (series and continued fraction)."
function gammaq(a::Float64, x::Float64)
    x <= 0 && return 1.0
    lg = lgammaf(a)
    if x < a + 1
        ap, s, d = a, 1 / a, 1 / a
        for _ in 1:10_000
            ap += 1; d *= x / ap; s += d
            abs(d) < abs(s) * 1e-16 && break
        end
        return 1 - s * exp(-x + a * log(x) - lg)
    else
        b = x + 1 - a; c = 1 / 1e-300; d = 1 / b; h = d
        for i in 1:10_000
            an = -i * (i - a); b += 2
            d = an * d + b; abs(d) < 1e-300 && (d = 1e-300)
            c = b + an / c; abs(c) < 1e-300 && (c = 1e-300)
            d = 1 / d; del = d * c; h *= del
            abs(del - 1) < 1e-16 && break
        end
        return exp(-x + a * log(x) - lg) * h
    end
end

"log Gamma by the Lanczos approximation (g = 7, n = 9), accurate to about 1e-15."
function lgammaf(z::Float64)
    if z < 0.5
        return log(pi / abs(sin(pi * z))) - lgammaf(1 - z)
    end
    g = 7.0
    c = (0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
         -176.61502916214059, 12.507343278686905, -0.13857109526572012,
         9.9843695780195716e-6, 1.5056327351493116e-7)
    z -= 1
    x = c[1]
    for i in 1:8
        x += c[i+1] / (z + i)
    end
    t = z + g + 0.5
    0.5 * log(2pi) + (z + 0.5) * log(t) - t + log(x)
end

"Survival function of the chi-square distribution with df degrees of freedom."
chi2_sf(x::Real, df::Real) = gammaq(df / 2, x / 2)

# ------------------------------------------------------------- JSON
jsonval(io, x::AbstractString) = print(io, '"', escape_string(x), '"')
jsonval(io, x::Bool) = print(io, x ? "true" : "false")
jsonval(io, ::Nothing) = print(io, "null")
jsonval(io, x::Integer) = print(io, x)
function jsonval(io, x::Real)
    isfinite(x) ? print(io, repr(Float64(x))) : print(io, "null")
end
function jsonval(io, v::AbstractVector)
    print(io, "[")
    for (i, x) in enumerate(v)
        i > 1 && print(io, ",")
        jsonval(io, x)
    end
    print(io, "]")
end
jsonval(io, M::AbstractMatrix) = jsonval(io, [M[i, :] for i in 1:size(M, 1)])
jsonval(io, t::Tuple) = jsonval(io, collect(t))
jsonval(io, nt::NamedTuple) = jsonval(io, Dict(string(k) => v for (k, v) in pairs(nt)))
function jsonval(io, d::AbstractDict)
    print(io, "{")
    ks = sort(collect(keys(d)); by = string)
    for (i, k) in enumerate(ks)
        i > 1 && print(io, ",\n")
        jsonval(io, string(k)); print(io, ": "); jsonval(io, d[k])
    end
    print(io, "}")
end
write_json(path, d) = open(io -> (jsonval(io, d); println(io)), path, "w")

# -------------------------------------------------------- CSV reader
"Read a comma-separated file with one header row; empty fields and NA become NaN."
function read_simple_csv(path; dropcols = 0)
    lines = filter(!isempty, strip.(readlines(path)))
    hdr = split(lines[1], ',')[dropcols+1:end]
    rows = [split(l, ',')[dropcols+1:end] for l in lines[2:end]]
    X = zeros(length(rows), length(hdr))
    for (i, r) in enumerate(rows), j in 1:length(hdr)
        s = j <= length(r) ? strip(r[j]) : ""
        X[i, j] = (isempty(s) || uppercase(s) in ("NA", "NAN")) ? NaN : parse(Float64, s)
    end
    (String.(strip.(hdr)), X)
end

end # module
