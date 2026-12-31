# tax.jl -- the Mertens and Ravn (2013) application.
# Writes output/tax_results.json, output/tax_ar_grid.csv, and the TeX tables
# tex/tab_tax_impact.tex, tex/tab_tax_arc.tex, tex/tab_tax_influence.tex,
# tex/tab_tax_blocklength.tex.  All random draws use the seed 19421021.

module TaxApp

include(joinpath(@__DIR__, "..", "src", "ProxyLib.jl"))
using .ProxyLib
using LinearAlgebra, Random, Statistics, Printf

const SEED = 19421021
const P, HOR, ELL = 4, 21, 19
const LEVELS = (0.68, 0.90, 0.95)
const VARS = ["APITR", "ACITR", "PITB", "CITB", "GOV", "RGDP", "DEBT"]
const iPI, iCI, iGDP, iDEBT = 1, 2, 6, 7
const SCHEMES = ["MR", "OWN", "SYM", "JNT"]
const ROOT = dirname(@__DIR__)
const OUT, TEX = joinpath(ROOT, "output"), joinpath(ROOT, "tex")

function load()
    hdr, X = read_simple_csv(joinpath(ROOT, "data", "MR2013_quarterly.csv"))
    col(nm) = X[:, findfirst(==(nm), hdr)]
    Y = hcat([col(v) for v in VARS]...)
    Z = hcat(col("m_PI"), col("m_CI"))
    Traw = hcat(col("T_PI"), col("T_CI"))
    # the published proxies are the raw narrative series centred on their nonzero entries
    maximum(abs.(hcat(centre_nonzero(Traw[:, 1]), centre_nonzero(Traw[:, 2])) .- Z)) < 1e-12 ||
        error("m_PI, m_CI do not match the centred raw series T_PI, T_CI")
    (Y, Z, col("DATES"), Traw)
end

function objects(Y, Z; paths = true)
    B, res, X = var_ols(Y, P)
    z = Z[P+1:end, :]
    mo = moments(res, z)
    sp = symmetric_point(mo.H)
    imp = Dict{String,Matrix{Float64}}()
    imp["MR"], Du, Dl = mertens_ravn(mo.Sigma, mo.SeZ)
    imp["OWN"] = own_proxy(mo.SeZ)
    imp["SYM"] = normalise_cut(impact_from_Phibar(mo.SeZbar, sp.Phibar))
    imp["JNT"] = joint_intervention(mo.SeZ)
    pths = paths ? Dict(k => [companion_paths(B, imp[k][:, j], P, HOR) for j in 1:2] for k in SCHEMES) : nothing
    (H = mo.H, rho = sp.rho, s = sp.s, alpha = sp.alpha, detDP = det(mo.SeZ[1:2, :]), imp = imp,
     B = B, res = res, X = X, Sigma = mo.Sigma, SeZ = mo.SeZ, SeZbar = mo.SeZbar, Du = Du, Dl = Dl, paths = pths)
end

# With `raw` the narrative series are resampled and the means of the nonzero entries are
# recomputed in every draw; otherwise the centred proxies are resampled.
function bootstrap(Y, Z, nboot, ell, seed; raw = nothing)
    mbb = MBB(Y, Z, P, ell)
    rng = Xoshiro(seed)
    n = size(Y, 2)
    paths = Dict(k => fill(NaN, nboot, 2, HOR, n) for k in SCHEMES)
    scal = Dict(k => fill(NaN, nboot) for k in ("H11", "H12", "H22", "rho", "s", "detDP"))
    fails = Dict("exception" => 0, "MR_nan" => 0)
    for b in 1:nboot
        Yb, Zb = draw(mbb, rng; raw = raw)
        o = try
            objects(Yb, Zb)
        catch e
            e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException || rethrow()
            fails["exception"] += 1
            continue
        end
        for k in SCHEMES, j in 1:2
            paths[k][b, j, :, :] = o.paths[k][j]
        end
        all(isfinite, o.imp["MR"]) || (fails["MR_nan"] += 1)
        scal["H11"][b], scal["H12"][b], scal["H22"][b] = o.H[1, 1], o.H[1, 2], o.H[2, 2]
        scal["rho"][b], scal["s"][b], scal["detDP"][b] = o.rho, o.s, o.detDP
    end
    (paths, scal, fails)
end

function intervals(point, draws)
    out = Dict{String,Any}()
    for lv in LEVELS
        tag = string(round(Int, 100lv))
        lo, hi = hall(point, draws, lv)
        elo, ehi = efron(draws, lv)
        out["hall"*tag] = [lo, hi]
        out["efron"*tag] = [elo, ehi]
    end
    out
end

signflip(d, ref) = mean(sign.(filter(!isnan, d)) .!= sign(ref))

function run(; nboot = 10_000, nsens = 10_000)
    t0 = time()
    mkpath(OUT); mkpath(TEX)
    Y, Z, dates, Traw = load()
    o = objects(Y, Z)
    R = Dict{String,Any}("seed" => SEED, "nboot" => nboot, "nsens" => nsens, "ell" => ELL, "p" => P,
                         "T" => size(o.res, 1), "sample" => [dates[P+1], dates[end]])
    R["H"] = o.H; R["rho"] = o.rho; R["s"] = o.s; R["alpha"] = o.alpha; R["alpha2"] = o.alpha .^ 2
    R["s_high"] = 1 / o.s
    R["alpha2_high"] = diag(o.H) ./ (1 + R["s_high"]^2)
    R["detDP"] = o.detDP
    R["companion_radius"] = companion_radius(o.B, P)
    R["impact"] = Dict(k => Dict("PI" => o.imp[k][:, 1], "CI" => o.imp[k][:, 2]) for k in SCHEMES)
    jgpi, jgci = o.imp["JNT"][iGDP, 1], o.imp["JNT"][iGDP, 2]
    R["decomp"] = Dict(k => Dict("ci_move" => o.imp[k][iCI, 1], "gdp" => o.imp[k][iGDP, 1],
                                 "gdp_from_decomp" => jgpi - jgci * o.imp[k][iCI, 1]) for k in ("MR", "OWN", "SYM"))
    R["MR_leakage"] = Dict{String,Any}()
    for (nm, Dp) in (("PI", o.Du), ("CI", o.Dl))
        s12, s21, _ = leakage_of_impact(o.Sigma, o.SeZbar, Dp)
        R["MR_leakage"][nm] = Dict("s12" => s12, "s21" => s21, "theta" => (s21 - s12) / (s21 + s12))
    end
    R["paths"] = Dict(k => o.paths[k] for k in SCHEMES)

    # ---- interventions that hold the other adjusted tax rate fixed. The adjustment map of
    # Mertens and Ravn is identified before the two shocks are separated, so these responses
    # do not depend on the selection from the identified set. They reproduce the published columns.
    adj = mr_adjustment(o.Sigma, o.SeZ)
    Lca = inv(adj.b11iSig)
    ca = fixed_combination_intervention(o.SeZ, Lca)
    R["adjusted_rate_fixed"] = Dict("PI" => ca[:, 1], "CI" => ca[:, 2], "L" => Lca,
                                    "max_abs_diff_from_published" => maximum(abs.(ca .- o.imp["MR"])))

    # ---- the admissible arc
    arc = Arc(o.H, o.SeZbar)
    grid = range(-1, 1; length = 801)
    rows = zeros(length(grid), 11)
    for (i, th) in enumerate(grid)
        d = at_theta(arc, th); c = d.cols
        rows[i, :] = [th, d.s12, d.s21, d.a1^2, d.a2^2, c[iCI, 1], c[iGDP, 1], c[iDEBT, 1], c[iPI, 2], c[iGDP, 2], c[iDEBT, 2]]
    end
    R["arc_grid"] = rows
    tab = Dict{String,Any}()
    for th in (-1.0, -0.5, 0.0, 0.5, 1.0)
        d = at_theta(arc, th); c = d.cols
        tab[@sprintf("%+.1f", th)] = Dict("theta" => th, "s12" => d.s12, "s21" => d.s21, "a1sq" => d.a1^2, "a2sq" => d.a2^2,
            "PI" => [c[iCI, 1], c[iGDP, 1], c[iDEBT, 1]], "CI" => [c[iPI, 2], c[iGDP, 2], c[iDEBT, 2]])
    end
    R["arc_table"] = tab
    thsw = bisect(th -> (c = at_theta(arc, th).cols; c[iGDP, 1] - c[iGDP, 2]), -0.99, 0.99)
    R["arc_switch"] = Dict("theta" => thsw, "ratio" => (1 + thsw) / (1 - thsw), "gdp" => at_theta(arc, thsw).cols[iGDP, 1])
    R["arc_range"] = Dict(nm => [minimum(rows[:, j]), maximum(rows[:, j])] for (nm, j) in
        (("ci_move_PI", 6), ("gdp_PI", 7), ("debt_PI", 8), ("pi_move_CI", 9), ("gdp_CI", 10), ("debt_CI", 11)))

    # ---- the arc when the proxies are themselves functions of the record:
    # Phibar' Czz^{-1} Phibar <= Gamma <= I restricts the relative informativeness
    zc = Z[P+1:end, :] .- mean(Z[P+1:end, :], dims = 1)
    Szz = zc' * zc / size(zc, 1)
    Czz = Szz ./ sqrt.(diag(Szz) * diag(Szz)')
    feas(th) = record_feasibility(at_theta(arc, th).Phibar, Czz) - 1
    feas(0.0) <= 0 || @warn "symmetric point violates the record bound"
    thlo = bisect(feas, -1 + 1e-9, 0.0)
    thhi = bisect(feas, 0.0, 1 - 1e-9)
    inb = (rows[:, 1] .>= thlo) .& (rows[:, 1] .<= thhi)
    ends = [at_theta(arc, thlo).cols, at_theta(arc, thhi).cols]
    rng(j, i, v) = (x = vcat(rows[inb, j], [c[i, v] for c in ends]); [minimum(x), maximum(x)])
    R["record_bound"] = Dict("theta" => [thlo, thhi], "ratio" => [(1 + thlo) / (1 - thlo), (1 + thhi) / (1 - thhi)],
        "gdp_PI" => rng(7, iGDP, 1), "gdp_CI" => rng(10, iGDP, 2), "ci_move_PI" => rng(6, iCI, 1),
        "proxy_corr" => Czz[1, 2], "switch_inside" => thlo < thsw < thhi)

    # ---- an unrestricted point of the identified set
    Hh = symsqrt(o.H)
    N = o.SeZbar / Hh
    q1 = [-N[iPI, 2], N[iPI, 1]]; q1 ./= norm(q1)
    Q = hcat(q1, [-q1[2], q1[1]])
    Pb = Hh * Q
    Pb = Pb * Diagonal(sign.(diag(Pb)))
    R["counterexample"] = Dict("s12" => Pb[1, 2] / Pb[1, 1], "s21" => Pb[2, 1] / Pb[2, 2], "diag" => diag(Pb))

    # ---- bootstrap, main block length
    paths, scal, fails = bootstrap(Y, Z, nboot, ELL, SEED)
    R["fails"] = fails
    R["boot_ok"] = count(isfinite, paths["SYM"][:, 1, 1, 1])
    R["detDP_signflip"] = signflip(scal["detDP"], o.detDP)
    CI = Dict{String,Any}()
    for k in SCHEMES, (j, sh) in enumerate(("PI", "CI"))
        CI["$(k)_$(sh)"] = intervals(o.paths[k][j], paths[k][:, j, :, :])
    end
    CI["MRminusSYM_PI"] = intervals(o.paths["MR"][1] - o.paths["SYM"][1], paths["MR"][:, 1, :, :] - paths["SYM"][:, 1, :, :])
    CI["OWNminusSYM_PI"] = intervals(o.paths["OWN"][1] - o.paths["SYM"][1], paths["OWN"][:, 1, :, :] - paths["SYM"][:, 1, :, :])
    CI["H12"] = intervals(o.H[1, 2], scal["H12"])
    CI["s"] = intervals(o.s, scal["s"])
    gridp = range(0.001, 0.999; length = 999)
    cover = [(lohi = hall(o.H[1, 2], scal["H12"], 1 - a); lohi[1] <= 0 <= lohi[2]) for a in gridp]
    R["H12_pvalue"] = any(cover) ? maximum(gridp[cover]) : 0.0
    R["intervals"] = CI
    R["boot_median_MR_PI_GDP"] = median(filter(!isnan, paths["MR"][:, 1, 1, iGDP]))

    # ---- block-length sensitivity
    function sens_entry(pb, sb, fb)
        e = Dict{String,Any}()
        for k in SCHEMES, (j, sh) in enumerate(("PI", "CI"))
            e["$(k)_$(sh)_GDP"] = collect(hall(o.imp[k][iGDP, j], pb[k][:, j, 1, iGDP], 0.68))
        end
        e["MRminusSYM_PI_GDP"] = collect(hall(o.imp["MR"][iGDP, 1] - o.imp["SYM"][iGDP, 1],
                                              pb["MR"][:, 1, 1, iGDP] - pb["SYM"][:, 1, 1, iGDP], 0.68))
        e["H12_95"] = collect(hall(o.H[1, 2], sb["H12"], 0.95))
        e["detDP_signflip"] = signflip(sb["detDP"], o.detDP)
        e["fails"] = fb
        e
    end
    sens = Dict{String,Any}()
    for ell in (12, 19, 26)
        sens[string(ell)] = sens_entry((ell == ELL ? (paths, scal, fails) : bootstrap(Y, Z, nsens, ell, SEED))...)
    end
    R["blocklength"] = sens

    # ---- the means of the nonzero narrative observations recomputed in every draw (same block draws)
    pr, sr, fr = bootstrap(Y, Z, nsens, ELL, SEED; raw = Traw)
    rec = sens_entry(pr, sr, fr)
    for lv in LEVELS
        tag = string(round(Int, 100lv))
        for k in SCHEMES, (j, sh) in enumerate(("PI", "CI"))
            rec["$(k)_$(sh)_GDP_hall$(tag)"] = collect(hall(o.imp[k][iGDP, j], pr[k][:, j, 1, iGDP], lv))
        end
        rec["MRminusSYM_PI_GDP_hall$(tag)"] = collect(hall(o.imp["MR"][iGDP, 1] - o.imp["SYM"][iGDP, 1],
                                                          pr["MR"][:, 1, 1, iGDP] - pr["SYM"][:, 1, 1, iGDP], lv))
    end
    coverr = [(lohi = hall(o.H[1, 2], sr["H12"], 1 - a); lohi[1] <= 0 <= lohi[2]) for a in gridp]
    rec["H12_pvalue"] = any(coverr) ? maximum(gridp[coverr]) : 0.0
    R["recomputed_means"] = rec

    # ---- Anderson-Rubin inference for the joint intervention
    ar_out = Dict{String,Any}()
    zz = Z[P+1:end, :]
    nzobs = Traw[P+1:end, :] .!= 0
    for L in (0, 4, 8, 19)
        a = AR(o.res, zz, o.X, iGDP, [iPI, iCI], L)
        zero = arstat(a, zeros(2))
        mn, phi = armin_limit(a)
        bhat = -o.imp["JNT"][iGDP, :]
        ar_out[string(L)] = Dict("stat_zero" => zero, "p_zero" => exp(-zero / 2), "stat_at_estimate" => arstat(a, bhat),
            "limit_PIdir" => arlimit(a, [1.0, 0.0]), "limit_CIdir" => arlimit(a, [0.0, 1.0]),
            "min_limit" => mn, "min_limit_phi" => phi, "p_min_limit" => exp(-mn / 2), "p_min_limit_chi1" => chi2_sf(mn, 1))
        # the same statistics when the long-run covariance accounts for the estimated means
        zm = arstat_means(a, zz, nzobs, a.y)
        merge!(ar_out[string(L)], Dict("stat_zero_means" => zm, "p_zero_means" => exp(-zm / 2),
            "limit_PIdir_means" => arstat_means(a, zz, nzobs, a.x[:, 1]), "limit_CIdir_means" => arstat_means(a, zz, nzobs, a.x[:, 2])))
    end
    R["AR"] = ar_out
    a = AR(o.res, zz, o.X, iGDP, [iPI, iCI], 4)
    gpi = collect(range(-10, 10; length = 1001)); gci = collect(range(-10, 10; length = 1001))
    S = arstat_grid(a, -gpi, -gci)
    open(joinpath(OUT, "tax_ar_grid.csv"), "w") do io
        println(io, "# rows: GDP response to a PI cut (CI fixed) from -10 to 10; columns: GDP response to a CI cut (PI fixed) from -10 to 10; 1001 points each")
        for i in 1:size(S, 1)
            println(io, join((@sprintf("%.6g", x) for x in S[i, :]), ","))
        end
    end

    # ---- influence of narrative quarters (VAR held fixed), measured in two ways: the centred
    # proxy entries of a quarter are set to zero, or the quarter is removed from the raw narrative
    # series and the series are centred again on their remaining nonzero entries
    function drop_stats(zi)
        mo = moments(o.res, zi)
        J = joint_intervention(mo.SeZ)
        sp = symmetric_point(mo.H)
        sym = normalise_cut(impact_from_Phibar(mo.SeZbar, sp.Phibar))
        mr, _, _ = mertens_ravn(mo.Sigma, mo.SeZ)
        (jnt_PI = J[iGDP, 1], jnt_CI = J[iGDP, 2], sym_PI = sym[iGDP, 1], sym_CI_move = sym[iCI, 1], mr_PI = mr[iGDP, 1],
         s = sp.s, detDP = det(mo.SeZ[1:2, :]))
    end
    function raw_drop(idx)              # idx: rows of the full sample
        T2 = copy(Traw); T2[idx, :] .= 0
        hcat(centre_nonzero(T2[:, 1]), centre_nonzero(T2[:, 2]))[P+1:end, :]
    end
    nzq = findall(vec(any(zz .!= 0, dims = 2)))
    infl = Any[]
    for i in nzq
        zi = copy(zz); zi[i, :] .= 0
        c, r = drop_stats(zi), drop_stats(raw_drop([P + i]))
        push!(infl, Dict("date" => dates[P+i], "zPI" => zz[i, 1], "zCI" => zz[i, 2], "jnt_PI" => c.jnt_PI,
            "jnt_CI" => c.jnt_CI, "sym_PI" => c.sym_PI, "sym_CI_move" => c.sym_CI_move, "mr_PI" => c.mr_PI,
            "s" => c.s, "detDP" => c.detDP, "raw_jnt_PI" => r.jnt_PI, "raw_jnt_CI" => r.jnt_CI,
            "raw_sym_PI" => r.sym_PI, "raw_mr_PI" => r.mr_PI))
    end
    R["influence"] = infl
    # the two narrative observations attributed to the Tax Reform Act of 1986
    tra = [findfirst(d -> abs(d - q) < 1e-6, dates) for q in (1986.75, 1987.0)]
    zi = copy(zz); zi[tra .- P, :] .= 0
    c, r = drop_stats(zi), drop_stats(raw_drop(tra))
    R["influence_TRA86"] = Dict("dates" => dates[tra], "jnt_PI" => c.jnt_PI, "jnt_CI" => c.jnt_CI, "sym_PI" => c.sym_PI,
        "mr_PI" => c.mr_PI, "raw_jnt_PI" => r.jnt_PI, "raw_jnt_CI" => r.jnt_CI, "raw_sym_PI" => r.sym_PI, "raw_mr_PI" => r.mr_PI)
    R["runtime_sec"] = time() - t0
    write_json(joinpath(OUT, "tax_results.json"), R)
    write_tables(R)
    @printf("tax application done in %.1f s (%d + 2x%d bootstrap draws)\n", R["runtime_sec"], nboot, nsens)
    R
end

# ------------------------------------------------------------------ tables
thousands(n) = replace(string(n), r"(?<=\d)(?=(\d{3})+$)" => "{,}")
num(x, d) = (v = round(x; digits = d); v == 0 ? (x < 0 ? "-" : "") * @sprintf("%.*f", d, 0.0) : @sprintf("%.*f", d, v))
iv(lo, hi; d = 2) = "\$[" * num(lo, d) * "," * num(hi, d) * "]\$"
sgn3(x) = (v = round(x; digits = 3); v == 0 ? "\$0.000\$" : "\$" * (v > 0 ? "+" : "-") * @sprintf("%.3f", abs(v)) * "\$")
f3(x) = "\$" * @sprintf("%.3f", x) * "\$"
ci1(R, key, j) = (I = R["intervals"][key]["hall68"]; (I[1][1, j], I[2][1, j]))

function header(R)
    "% Generated by julia/scripts/tax.jl (seed $(R["seed"]), $(R["nboot"]) draws, block length $(R["ell"])). Do not edit by hand.\n"
end

function write_tables(R)
    imp = R["impact"]
    lab = Dict("MR" => "Published", "OWN" => "Own proxy", "SYM" => "Symmetric leakage", "JNT" => "Other rate fixed")

    # Table: impact responses, one panel per tax cut
    rows = String[]
    for (j, sh, other, title) in ((1, "PI", iCI, "A. Personal income tax cut"), (2, "CI", iPI, "B. Corporate income tax cut"))
        j == 2 && push!(rows, "        \\addlinespace")
        push!(rows, "        \\multicolumn{4}{@{}l}{\\textit{$title}} \\\\")
        for k in SCHEMES
            v = imp[k][sh]
            key = k * "_" * sh
            mv = k == "JNT" ? "\$0\$" : sgn3(v[other])
            push!(rows, "        $(lab[k]) & $mv & $(f3(v[iGDP])) & $(f3(v[iDEBT])) \\\\")
            civ = k == "JNT" ? "" : iv(ci1(R, key, other)...)
            push!(rows, "        & $civ & $(iv(ci1(R, key, iGDP)...)) & $(iv(ci1(R, key, iDEBT)...)) \\\\")
        end
    end
    tex = header(R) * replace(IMPACT_TEMPLATE, "<<BODY>>" => join(rows, "\n"), "<<NB>>" => thousands(R["nboot"]), "<<ELL>>" => string(R["ell"]))
    write(joinpath(TEX, "tab_tax_impact.tex"), tex)

    # Table: the arc, leakage in panel A and responses in panel B
    rowsA, rowsB = String[], String[]
    names = Dict("-1.0" => "\$-1\$", "-0.5" => "\$-0.5\$", "+0.0" => "\$0\$", "+0.5" => "\$0.5\$", "+1.0" => "\$1\$")
    z(x) = abs(x) < 5e-4 ? abs(x) : x
    for key in ("-1.0", "-0.5", "+0.0", "+0.5", "+1.0")
        d = R["arc_table"][key]; th = d["theta"]
        ratio = th >= 1 ? "\$\\infty\$" : @sprintf("%.2f", (1 + th) / (1 - th))
        push!(rowsA, "        $(names[key]) & $ratio & $(f3(z(d["s12"]))) & $(f3(z(d["s21"]))) & $(f3(d["a1sq"])) & $(f3(d["a2sq"])) \\\\")
        push!(rowsB, "        $(names[key]) & $(sgn3(d["PI"][1])) & $(f3(d["PI"][2])) & $(f3(d["PI"][3])) & $(sgn3(d["CI"][1])) & $(f3(d["CI"][2])) & $(f3(d["CI"][3])) \\\\")
    end
    rb = R["record_bound"]
    tex = replace(ARC_TEMPLATE, "<<A>>" => join(rowsA, "\n"), "<<B>>" => join(rowsB, "\n"),
                  "<<THLO>>" => num(rb["theta"][1], 3), "<<THHI>>" => num(rb["theta"][2], 3))
    write(joinpath(TEX, "tab_tax_arc.tex"), header(R) * tex)

    # Table: influence of narrative quarters
    quarter(d) = (y = floor(Int, d + 1e-9); "$(y):Q$(round(Int, (d - y) * 4) + 1)")
    f2(x) = "\$" * num(x, 2) * "\$"
    s2(x) = (v = round(x; digits = 2); v == 0 ? "\$0.00\$" : "\$" * (v > 0 ? "+" : "-") * @sprintf("%.2f", abs(v)) * "\$")
    rows = ["        None & & & $(f2(imp["JNT"]["PI"][iGDP])) & $(f2(imp["JNT"]["CI"][iGDP])) & $(f2(imp["SYM"]["PI"][iGDP])) & $(f2(imp["MR"]["PI"][iGDP])) & $(f2(imp["JNT"]["PI"][iGDP])) & $(f2(imp["JNT"]["CI"][iGDP])) \\\\\n        \\midrule"]
    for e in R["influence"]
        push!(rows, "        $(quarter(e["date"])) & $(s2(e["zPI"])) & $(s2(e["zCI"])) & $(f2(e["jnt_PI"])) & $(f2(e["jnt_CI"])) & $(f2(e["sym_PI"])) & $(f2(e["mr_PI"])) & $(f2(e["raw_jnt_PI"])) & $(f2(e["raw_jnt_CI"])) \\\\")
    end
    t = R["influence_TRA86"]
    push!(rows, "        \\midrule")
    push!(rows, "        $(join(quarter.(t["dates"]), ", ")) & & & $(f2(t["jnt_PI"])) & $(f2(t["jnt_CI"])) & $(f2(t["sym_PI"])) & $(f2(t["mr_PI"])) & $(f2(t["raw_jnt_PI"])) & $(f2(t["raw_jnt_CI"])) \\\\")
    write(joinpath(TEX, "tab_tax_influence.tex"), header(R) * replace(INFL_TEMPLATE, "<<BODY>>" => join(rows, "\n")))

    # Table: block-length sensitivity
    B = merge(R["blocklength"], Dict("rec" => R["recomputed_means"]))
    items = (("Published PI shock", "MR_PI_GDP"), ("Own-proxy PI shock", "OWN_PI_GDP"), ("Symmetric PI shock", "SYM_PI_GDP"),
             ("PI cut, CI rate fixed", "JNT_PI_GDP"), ("Published CI shock", "MR_CI_GDP"), ("Own-proxy CI shock", "OWN_CI_GDP"),
             ("Symmetric CI shock", "SYM_CI_GDP"), ("CI cut, PI rate fixed", "JNT_CI_GDP"), ("Published minus symmetric", "MRminusSYM_PI_GDP"))
    rows = ["        $lab & $(iv(B["12"][key]...)) & $(iv(B["19"][key]...)) & $(iv(B["26"][key]...)) & $(iv(B["rec"][key]...)) \\\\" for (lab, key) in items]
    push!(rows, "        \\midrule")
    push!(rows, "        \$H_{12}\$, \$95\\%\$ interval & $(iv(B["12"]["H12_95"]...; d = 3)) & $(iv(B["19"]["H12_95"]...; d = 3)) & $(iv(B["26"]["H12_95"]...; d = 3)) & $(iv(B["rec"]["H12_95"]...; d = 3)) \\\\")
    push!(rows, "        Sign change of \$\\det\$ & $(f3(B["12"]["detDP_signflip"])) & $(f3(B["19"]["detDP_signflip"])) & $(f3(B["26"]["detDP_signflip"])) & $(f3(B["rec"]["detDP_signflip"])) \\\\")
    write(joinpath(TEX, "tab_tax_blocklength.tex"), header(R) * replace(BL_TEMPLATE, "<<BODY>>" => join(rows, "\n"), "<<NS>>" => thousands(R["nsens"])))
end

const IMPACT_TEMPLATE = raw"""\begin{table}[htbp]
    \caption{Impact Responses to a One-Percentage-Point Tax Cut}
    \label{tab:tax_impact}
    \centering
    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l ccc@{}}
        \toprule
        & Other tax rate & GDP & Debt \\
        \midrule
<<BODY>>
        \bottomrule
    \end{tabular*}
    \begin{minipage}{\textwidth}
    \vspace{0.5em}
    \footnotesize\textit{Notes:} Impact responses to a cut of one percentage point in the average personal income (PI) tax rate (panel A) or corporate income (CI) tax rate (panel B). ``Other tax rate'' is the change in the CI rate (panel A) or the PI rate (panel B), in percentage points. GDP and Debt are the responses of real GDP and federal debt, in percent. The first three rows of each panel give the named tax shock under the restriction of \citet{MertensRavn:2013}, the own-proxy restriction, and symmetric leakage. The first two use a different rotation in each panel. The last row holds the other tax rate fixed on impact. Brackets contain $68\%$ Hall intervals from the moving-block bootstrap, $<<NB>>$ replications with block length equal to $<<ELL>>$.
    \end{minipage}
\end{table}
"""

const ARC_TEMPLATE = raw"""\begin{table}[htbp]
    \caption{The Admissible Arc for the Two Tax Proxies}
    \label{tab:sensitivity_band}
    \centering
    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}cc cc cc@{}}
        \toprule
        \multicolumn{6}{@{}l}{\textit{A. Leakage and signal strength}} \\
        \addlinespace
        $\theta$ & $\Gamma_{11}/\Gamma_{22}$ & $s_{\mathrm{PI,CI}}$ & $s_{\mathrm{CI,PI}}$ & $\alpha_{\mathrm{PI}}^2$ & $\alpha_{\mathrm{CI}}^2$ \\
        \midrule
<<A>>
        \bottomrule
    \end{tabular*}

    \bigskip
    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}c ccc ccc@{}}
        \toprule
        \multicolumn{7}{@{}l}{\textit{B. Impact responses}} \\
        \addlinespace
        & \multicolumn{3}{c}{PI tax cut} & \multicolumn{3}{c}{CI tax cut} \\
        \cmidrule(lr){2-4}\cmidrule(lr){5-7}
        $\theta$ & CI rate & GDP & Debt & PI rate & GDP & Debt \\
        \midrule
<<B>>
        \bottomrule
    \end{tabular*}
    \begin{minipage}{\textwidth}
    \vspace{0.5em}
    \footnotesize\textit{Notes:} Points of the low-leakage arc~(\ref{eq:leakcurve}) indexed by $\theta$ in~(\ref{eq:thetadef}). The PI shock is the first shock. $\theta=0$ is symmetric leakage. The first and last rows are limiting cases, in which the CI proxy and the PI proxy, respectively, have zero leakage. $\Gamma_{11}/\Gamma_{22}=(1+\theta)/(1-\theta)$ is the relative informativeness of a common information set that rationalizes the point (Theorem~\ref{thm:extraction}). When the proxies are themselves functions of this information, the restriction~(\ref{eq:recordbound}) holds at the fitted moments for $\theta$ between $<<THLO>>$ and $<<THHI>>$. Units as in Table~\ref{tab:tax_impact}. Point estimates.
    \end{minipage}
\end{table}
"""

const INFL_TEMPLATE = raw"""\begin{table}[htbp]
    \caption{Influence of Narrative Quarters on the Impact GDP Responses}
    \label{tab:tax_influence}
    \centering
    \setlength{\tabcolsep}{3.5pt}
    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l cc cccc cc@{}}
        \toprule
        & \multicolumn{2}{c}{Proxy values} & \multicolumn{4}{c}{Centered entries set to zero} & \multicolumn{2}{c}{Raw entries removed} \\
        \cmidrule(lr){2-3}\cmidrule(lr){4-7}\cmidrule(lr){8-9}
        & & & \multicolumn{2}{c}{Other rate fixed} & \multicolumn{2}{c}{Named PI shock} & \multicolumn{2}{c}{Other rate fixed} \\
        \cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
        Quarter & $z_{\mathrm{PI}}$ & $z_{\mathrm{CI}}$ & PI cut & CI cut & Symm. & Publ. & PI cut & CI cut \\
        \midrule
<<BODY>>
        \bottomrule
    \end{tabular*}
    \begin{minipage}{\textwidth}
    \vspace{0.5em}
    \footnotesize\textit{Notes:} Impact responses of real GDP, in percent, to a one-point tax cut when the narrative information in the stated quarter is omitted. The proxies are the narrative series of \citet{MertensRavn:2013} after subtracting the mean of their nonzero observations, and $z_{\mathrm{PI}}$ and $z_{\mathrm{CI}}$ are their values in the quarter. These values are centered and rounded, such that their signs and zeros need not coincide with those of the raw narrative changes. In the columns headed ``Centered entries set to zero'' both proxy entries in the quarter are set to zero. In the columns headed ``Raw entries removed'' the quarter is removed from the raw narrative series, which are then centered again on their remaining nonzero observations. ``Symm.'' and ``Publ.'' are the named personal income tax shocks under symmetric leakage and under the published restriction. The VAR coefficients and residuals are held at their full-sample values. The last row omits the two narrative observations attributed to the Tax Reform Act of 1986.
    \end{minipage}
\end{table}
"""

const BL_TEMPLATE = raw"""\begin{table}[htbp]
    \caption{Sensitivity of the Bootstrap Intervals}
    \label{tab:tax_blocklength}
    \centering
    \setlength{\tabcolsep}{3pt}
    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l ccc c@{}}
        \toprule
        & \multicolumn{3}{c}{Centering fixed} & Recomputed \\
        \cmidrule(lr){2-4}\cmidrule(l){5-5}
        Impact GDP response & $\ell=12$ & $\ell=19$ & $\ell=26$ & $\ell=19$ \\
        \midrule
<<BODY>>
        \bottomrule
    \end{tabular*}
    \begin{minipage}{\textwidth}
    \vspace{0.5em}
    \footnotesize\textit{Notes:} $68\%$ moving-block bootstrap intervals in the Hall form for the impact response of real GDP, in percent, to a one-point tax cut, with <<NS>> replications for each block length $\ell$ and the same seed. The first three columns treat the means of the nonzero narrative observations as fixed. In the last column we resample the raw narrative series and recompute the means in each bootstrap sample. ``Published minus symmetric'' is the difference between the two named personal income tax shocks, computed from the same draws. The last two rows report the $95\%$ interval for $H_{12}$ and the share of draws in which the determinant of the policy block $[\Sigma_{\varepsilon\bar z}]_{\mathcal P}$ has the opposite sign of its full-sample value.
    \end{minipage}
\end{table}
"""

end # module
