# figures.jl -- figures for the tax application, drawn with Plots.jl (GR backend).
# Uses the results Dict returned by TaxApp.run() and output/tax_ar_grid.csv.
# Writes figures/sensitivity_band.pdf, figures/mr_multiplier_paths.pdf,
# figures/joint_paths.pdf, figures/ar_set.pdf.

module TaxFigures

using Plots
gr()

const ROOT = dirname(@__DIR__)
const FIG = joinpath(ROOT, "figures")
const iPI, iCI, iGDP, iDEBT = 1, 2, 6, 7
const C_SYM, C_MR, C_OWN, C_JNT, C_DEBT = :navy, :darkred, :gray35, :darkgreen, :sienna
const THETA = "\$\\theta\$"

default(fontfamily = "Computer Modern", framestyle = :axes, grid = false, foreground_color_legend = nothing,
        background_color_legend = nothing)

# Font sizes are set such that the printed lettering is about 9-10 pt once a figure of width W
# (in canvas units) is scaled to `printwidth` points in the paper. GR draws a font of size f at
# about 1.57f canvas units (measured from the cap height of the PDF output).
const TEXTWIDTH = 468.0
function setfonts(W, printwidth)
    k = W / (1.57 * printwidth)
    default(titlefontsize = round(Int, 10k), guidefontsize = round(Int, 10k), tickfontsize = round(Int, 9k),
            legendfontsize = round(Int, 9k))
end

band(R, key) = (R["intervals"][key]["hall68"][1], R["intervals"][key]["hall68"][2])

# A frameless subplot that holds only a legend. The series are drawn outside the
# axis limits, such that only their legend entries are visible. A thick translucent
# line stands in for a shaded band.
function legend_panel(entries; columns)
    p = plot(; xlims = (0, 1), ylims = (0, 1), framestyle = :none, showaxis = false, ticks = false,
             legend = :top, legend_column = columns)
    for (lab, kw) in entries
        plot!(p, [2.0, 3.0], [2.0, 3.0]; label = lab, kw...)
    end
    p
end

function arc_figure(R)
    W = 720
    setfonts(W, TEXTWIDTH)
    A = R["arc_grid"]
    th = A[:, 1]
    mid = (size(A, 1) + 1) ÷ 2
    sw = R["arc_switch"]["theta"]
    p1 = plot(th, A[:, 7]; color = C_SYM, lw = 1.8, label = "")
    plot!(p1, th, A[:, 10]; color = C_SYM, lw = 1.8, ls = :dash, label = "")
    plot!(p1, th, A[:, 8]; color = C_DEBT, lw = 1.8, label = "")
    plot!(p1, th, A[:, 11]; color = C_DEBT, lw = 1.8, ls = :dash, label = "")
    vline!(p1, [0.0]; color = :gray50, lw = 0.8, ls = :dot, label = "")
    vline!(p1, [sw]; color = :gray50, lw = 0.8, ls = :dashdot, label = "")
    scatter!(p1, zeros(4), A[mid, [7, 10, 8, 11]]; color = :black, ms = 3, msw = 0, label = "")
    lo, hi = extrema(A[:, [7, 8, 10, 11]])
    plot!(p1; xlims = (-1, 1), ylims = (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)), xlabel = THETA,
          ylabel = "Percent", legend = false, title = "(a) Impact responses")
    p2 = plot(th, A[:, 2]; color = :purple, lw = 1.8, label = "")
    plot!(p2, th, A[:, 3]; color = :green, lw = 1.8, ls = :dash, label = "")
    vline!(p2, [0.0]; color = :gray50, lw = 0.8, ls = :dot, label = "")
    hline!(p2, [0.0]; color = :gray50, lw = 0.6, label = "")
    hline!(p2, [1.0]; color = :gray50, lw = 0.8, ls = :dash, label = "")
    scatter!(p2, [0.0, 0.0], A[mid, [2, 3]]; color = :black, ms = 3, msw = 0, label = "")
    for (nm, mk) in (("PI", :circle), ("CI", :rect))
        d = R["MR_leakage"][nm]
        scatter!(p2, [d["theta"]], [d["s12"]]; marker = mk, mc = :white, msc = :purple, ms = 4, label = "")
        scatter!(p2, [d["theta"]], [d["s21"]]; marker = mk, mc = :white, msc = :green, ms = 4, label = "")
    end
    plot!(p2; xlims = (-1, 2.4), ylims = (-0.5, 1.3), xlabel = THETA, ylabel = "Leakage coefficient",
          legend = false, title = "(b) Leakage")
    # one legend row below both panels; the entries fill the rows from left to right
    lp = legend_panel([("GDP, PI cut", (color = C_SYM, lw = 1.8)),
                       ("Debt, PI cut", (color = C_DEBT, lw = 1.8)),
                       ("\$s_{\\mathrm{PI,CI}}\$", (color = :purple, lw = 1.8)),
                       ("GDP, CI cut", (color = C_SYM, lw = 1.8, ls = :dash)),
                       ("Debt, CI cut", (color = C_DEBT, lw = 1.8, ls = :dash)),
                       ("\$s_{\\mathrm{CI,PI}}\$", (color = :green, lw = 1.8, ls = :dash))]; columns = 3)
    p = plot(p1, p2, lp; layout = @layout([a b; c{0.16h}]), size = (W, 340), left_margin = 3Plots.mm,
             bottom_margin = 2Plots.mm)
    savefig(p, joinpath(FIG, "sensitivity_band.pdf"))
end

function paths_figure(R)
    W = 700
    setfonts(W, TEXTWIDTH)
    P = R["paths"]
    H = size(P["SYM"][1], 1)
    h = 0:H-1
    panels = ((1, iGDP, "Real GDP, PI tax cut"), (2, iGDP, "Real GDP, CI tax cut"),
              (1, iDEBT, "Federal debt, PI tax cut"), (2, iDEBT, "Federal debt, CI tax cut"))
    plts = []
    for (k, (j, v, title)) in enumerate(panels)
        sh = j == 1 ? "PI" : "CI"
        sL, sH = band(R, "SYM_" * sh)
        mL, mH = band(R, "MR_" * sh)
        sym, mr, own = P["SYM"][j][:, v], P["MR"][j][:, v], P["OWN"][j][:, v]
        p = plot(h, sym; ribbon = (sym .- sL[:, v], sH[:, v] .- sym), fillalpha = 0.18, color = C_SYM, lw = 1.8, label = "")
        plot!(p, h, mL[:, v]; color = C_MR, lw = 0.7, ls = :dot, label = "")
        plot!(p, h, mH[:, v]; color = C_MR, lw = 0.7, ls = :dot, label = "")
        plot!(p, h, mr; color = C_MR, lw = 1.4, ls = :dash, label = "")
        plot!(p, h, own; color = C_OWN, lw = 1.1, ls = :dashdot, label = "")
        hline!(p, [0.0]; color = :black, lw = 0.6, label = "")
        plot!(p; title = title, xlims = (0, H - 1), xticks = 0:4:H-1, legend = false,
              xlabel = k > 2 ? "Quarters" : "", ylabel = isodd(k) ? "Percent" : "")
        push!(plts, p)
    end
    lp = legend_panel([("Symmetric leakage", (color = C_SYM, lw = 1.8)),
                       ("Published", (color = C_MR, lw = 1.4, ls = :dash)),
                       ("Own proxy", (color = C_OWN, lw = 1.1, ls = :dashdot)),
                       ("Symmetric, 68% band", (color = C_SYM, lw = 7, linealpha = 0.18)),
                       ("Published, 68% band", (color = C_MR, lw = 0.7, ls = :dot))]; columns = 3)
    p = plot(plts..., lp; layout = @layout([grid(2, 2); a{0.09h}]), size = (W, 560))
    savefig(p, joinpath(FIG, "mr_multiplier_paths.pdf"))
end

function joint_figure(R)
    W = 700
    setfonts(W, TEXTWIDTH)
    P = R["paths"]["JNT"]
    H = size(P[1], 1)
    h = 0:H-1
    panels = ((1, iGDP, "Real GDP, PI cut, CI rate fixed"), (2, iGDP, "Real GDP, CI cut, PI rate fixed"),
              (1, iDEBT, "Federal debt, PI cut, CI rate fixed"), (2, iDEBT, "Federal debt, CI cut, PI rate fixed"))
    plts = []
    for (k, (j, v, title)) in enumerate(panels)
        L, U = band(R, "JNT_" * (j == 1 ? "PI" : "CI"))
        y = P[j][:, v]
        p = plot(h, y; ribbon = (y .- L[:, v], U[:, v] .- y), fillalpha = 0.18, color = C_JNT, lw = 1.8, label = "")
        hline!(p, [0.0]; color = :black, lw = 0.6, label = "")
        plot!(p; title = title, xlims = (0, H - 1), xticks = 0:4:H-1, legend = false,
              xlabel = k > 2 ? "Quarters" : "", ylabel = isodd(k) ? "Percent" : "")
        push!(plts, p)
    end
    lp = legend_panel([("Point estimate", (color = C_JNT, lw = 1.8)),
                       ("68% band", (color = C_JNT, lw = 7, linealpha = 0.18))]; columns = 2)
    p = plot(plts..., lp; layout = @layout([grid(2, 2); a{0.08h}]), size = (W, 520))
    savefig(p, joinpath(FIG, "joint_paths.pdf"))
end

function ar_figure(R)
    W = 430
    setfonts(W, 0.65 * TEXTWIDTH)
    lines = filter(l -> !startswith(l, "#") && !isempty(l), readlines(joinpath(ROOT, "output", "tax_ar_grid.csv")))
    S = permutedims(hcat([parse.(Float64, split(l, ',')) for l in lines]...))
    g = collect(range(-10, 10; length = size(S, 1)))
    c68, c95 = -2log(0.32), -2log(0.05)          # chi-square(2) quantiles
    Zc = [s <= c68 ? 2.0 : (s <= c95 ? 1.0 : 0.0) for s in S]
    p = heatmap(g, g, Zc; color = cgrad([:white, :lightblue, :steelblue], 3; categorical = true), colorbar = false,
                xlabel = "\$\\gamma_{\\mathrm{CI}}\$", ylabel = "\$\\gamma_{\\mathrm{PI}}\$", size = (W, 370))
    J = R["impact"]["JNT"]
    scatter!(p, [J["CI"][iGDP]], [J["PI"][iGDP]]; color = :black, ms = 3, msw = 0, label = "")
    vline!(p, [0.0]; color = :black, lw = 0.6, ls = :dash, label = "")
    hline!(p, [0.0]; color = :black, lw = 0.6, ls = :dash, label = "")
    savefig(p, joinpath(FIG, "ar_set.pdf"))
end

function run(R)
    mkpath(FIG)
    for f in (arc_figure, paths_figure, joint_figure, ar_figure)
        try
            f(R)
        catch e
            @warn "figure step $(f) failed" exception = (e, catch_backtrace())
        end
    end
    println("figures written to ", FIG)
end

end # module
