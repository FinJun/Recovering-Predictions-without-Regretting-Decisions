import argparse
import csv
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.ticker import MaxNLocator

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

FIGSIZE = (6.4, 3.9)
LEGEND_FS = 14.0

AX_LEFT, AX_RIGHT = 0.118, 0.985
AX_BOTTOM, AX_TOP = 0.130, 0.975

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.size"] = 15
plt.rcParams["axes.labelsize"] = 17
plt.rcParams["axes.titlesize"] = 17
plt.rcParams["xtick.labelsize"] = 14.5
plt.rcParams["ytick.labelsize"] = 14.5

COLORS = {"mse": "#888888", "spo": "#1f77b4", "pfyl": "#ff7f0e",
          "dbb": "#2ca02c", "lava": "#9467bd", "projection": "#d62728"}
LABELS = {"mse": "MSE", "spo": "SPO+", "pfyl": "PFYL", "dbb": "DBB",
          "lava": "LAVA", "projection": "PEAR"}
ORDER = ["mse", "spo", "pfyl", "dbb", "lava", "projection"]
NO_CPR_BAR = {"mse"}
ENERGY_ALIAS = {"pear": "projection"}
ENERGY_ORDER = ["mse", "spo", "pfyl", "dbb", "lava", "projection"]
DDOF = 1
WIDTH = 0.27

STYLES = {
    "outline": [dict(alpha=0.75),
                dict(alpha=0.30, hatch="//"),
                dict(alpha=0.75, edgecolor="black", linewidth=1.1)],
    "pair": [dict(alpha=0.80),
             dict(alpha=0.28, hatch="//", edgecolor="black", linewidth=0.8),
             dict(alpha=0.85, hatch="//", edgecolor="black", linewidth=0.8)],
    "hollow": [dict(facecolor="none", edgecolor=None, linewidth=1.4),
               dict(alpha=0.30, hatch="//", edgecolor="black", linewidth=0.8),
               dict(alpha=0.90)],
    "hatch3": [dict(alpha=0.75),
               dict(alpha=0.35, hatch="//", edgecolor="black", linewidth=0.8),
               dict(alpha=0.75, hatch="xx", edgecolor="black", linewidth=0.8)],
}


def load(results_dir):
    rows = {}
    for f in glob.glob(os.path.join(results_dir, "cprshift_*.json")):
        d = json.load(open(f))
        rows.setdefault((d["prob"], d["base_method"], d["deg"]), []).append(d)
    return rows


def series(rows, prob, deg, train_key, shift_key, ddof=DDOF):
    methods, out = [], {"orig": [], "shift": [], "cpr": []}
    for m in ORDER:
        cells = rows.get((prob, m, deg))
        if not cells:
            continue
        methods.append(m)
        o = [100 * c["shifts"][train_key]["regret_base"] for c in cells]
        s = [100 * c["shifts"][shift_key]["regret_base"] for c in cells]
        u = [100 * c["shifts"][shift_key]["regret_cpr"] for c in cells]
        for k, v in (("orig", o), ("shift", s), ("cpr", u)):
            out[k].append((np.mean(v), np.std(v, ddof=ddof)))
    return methods, out


def series_energy(path, load, mse_path=None, ddof=DDOF):
    rows = [r for r in csv.DictReader(open(path)) if int(r["load"]) == load]
    by = {}
    for r in rows:
        key = ENERGY_ALIAS.get(r["method"], r["method"])
        by.setdefault((key, r["variant"]), []).append(float(r["regret_pct"]))

    agg = {}
    if mse_path and os.path.exists(mse_path):
        for r in csv.DictReader(open(mse_path)):
            if int(r["load"]) != load:
                continue
            key = ENERGY_ALIAS.get(r["method"], r["method"])
            agg[(key, r["variant"])] = (float(r["regret_mean_pct"]),
                                        float(r["regret_std_pct"]))

    methods, out = [], {"orig": [], "shift": [], "cpr": []}
    for m in ENERGY_ORDER:
        base, cpr = by.get((m, "base")), by.get((m, "cpr"))
        if base and cpr:
            shift_pt = (np.mean(base), np.std(base, ddof=ddof))
            cpr_pt = (np.mean(cpr), np.std(cpr, ddof=ddof))
        elif (m, "base") in agg:
            shift_pt = agg[(m, "base")]
            cpr_pt = agg.get((m, "cpr"), (np.nan, np.nan))
        else:
            continue
        methods.append(m)
        out["shift"].append(shift_pt)
        out["cpr"].append(cpr_pt)
        out["orig"].append((np.nan, np.nan))
    return methods, out


def _apply(st, colours):
    st = dict(st)
    if st.get("facecolor") == "none":
        st["edgecolor"] = colours
        return st
    st["color"] = colours
    return st


def _legend_swatch(st, base="#9A9A9A"):
    st = dict(st)
    alpha = st.pop("alpha", 1.0)
    st.pop("color", None)
    st["facecolor"] = to_rgba(base, alpha)
    if st.get("hatch"):
        st["edgecolor"] = "black"
        st["linewidth"] = 0.0
        st["hatch"] = st["hatch"] + st["hatch"][0]
    else:
        st["edgecolor"] = "black"
        st["linewidth"] = 1.3
    return st


def legend_strip(out, labels, style="outline", fontsize=LEGEND_FS,
                 height=0.5, per_entry=1.9, dpi=400, hatch_lw=1.1):
    styles = STYLES[style][1:]
    plt.rcParams["hatch.linewidth"] = hatch_lw
    fig = plt.figure(figsize=(per_entry * len(labels), height))
    handles = [plt.Rectangle((0, 0), 1, 1, **_legend_swatch(st))
               for st in styles]
    fig.legend(handles=handles, labels=list(labels), loc="center",
               ncol=len(labels), frameon=False, handletextpad=0.4,
               columnspacing=1.6, borderpad=0.0, borderaxespad=0.0,
               fontsize=fontsize)
    for ext in ("pdf", "png"):
        path = f"{out}.{ext}"
        fig.savefig(path, transparent=True, dpi=dpi,
                    bbox_inches="tight", pad_inches=0.02)
        print(f"  wrote {path}")
    plt.close(fig)


def draw(methods, data, ylabel, shift_label, out_stem, figsize=FIGSIZE,
         with_original=True, style="outline", legend=True, axis_labels=True,
         fixed_canvas=False, font_scale=1.0, dpi=300, headroom=None,
         bar_width=None, integer_yticks=False):
    keys = (["orig", "shift", "cpr"] if with_original else ["shift", "cpr"])
    names = ([f"Original", shift_label, f"{shift_label} + CPR"]
             if with_original else [shift_label, f"{shift_label} + CPR"])
    if bar_width is None:
        bar_width = WIDTH if with_original else 0.36
    width = bar_width
    styles = STYLES[style]
    if not with_original:
        styles = styles[1:]

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(methods))
    for i, m in enumerate(methods):
        mkeys = [k for k in keys if not (k == "cpr" and m in NO_CPR_BAR)]
        if not mkeys:
            continue
        span = (len(mkeys) - 1) / 2.0
        for j, key in enumerate(mkeys):
            mean, std = data[key][i]
            ax.bar(x[i] + (j - span) * width, mean, width, yerr=std,
                   capsize=3, **_apply(styles[keys.index(key)], COLORS[m]))

    if axis_labels:
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Method")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in methods])
    if legend:
        handles = [plt.Rectangle((0, 0), 1, 1, **_apply(st, "#777777"))
                   for st in styles]
        ax.legend(handles, names, loc="upper left",
                  fontsize=LEGEND_FS * font_scale)
    top = max(v[0] + v[1] for v in data["shift"])
    if headroom is None:
        headroom = 1.28 if legend else 1.06
    ax.set_ylim(0, top * headroom)
    if integer_yticks:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))

    save_kw = {}
    if fixed_canvas:
        plt.rcParams["savefig.bbox"] = "standard"
        fig.subplots_adjust(left=AX_LEFT, right=AX_RIGHT,
                            bottom=AX_BOTTOM, top=AX_TOP)
    else:
        plt.tight_layout()
        save_kw["bbox_inches"] = "tight"

    for ext in ("pdf", "png"):
        plt.savefig(f"{out_stem}.{ext}", dpi=dpi, **save_kw)
    plt.close(fig)
    print(f"saved {out_stem}.png / .pdf")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--deg", type=int, default=8)
    p.add_argument("--ks-ratio", default="0.9",
                   help="shifted capacity ratio (train is 0.5)")
    p.add_argument("--results-dir",
                   default=os.path.join(_ROOT, "results", "constraint_shift"))
    p.add_argument("--fig-dir", default=os.path.join(_ROOT, "figures"))
    p.add_argument("--no-original", action="store_true",
                   help="drop the in-distribution bar (writes a _noorig stem)")
    p.add_argument("--style", default="outline", choices=sorted(STYLES),
                   help="encoding of the three bars")
    p.add_argument("--energy", action="store_true",
                   help="plot the energy server-state shift instead of the LP one")
    p.add_argument("--energy-csv",
                   default=os.path.join(_ROOT, "results", "paper_energy",
                                        "server_state_shift_seed.csv"))
    p.add_argument("--energy-loads", nargs="+", type=int, default=[1, 2])
    p.add_argument("--energy-mse-csv",
                   default=os.path.join(_ROOT, "results", "paper_energy",
                                        "server_state_shift_mse.csv"),
                   help="pre-aggregated MSE control for the energy shift")
    p.add_argument("--no-legend", action="store_true",
                   help="drop the in-axes key; use when the caption carries "
                        "the hatched/solid encoding")
    p.add_argument("--no-axis-labels", action="store_true",
                   help="omit the axis labels; use when a grid supplies them")
    p.add_argument("--fixed-canvas", action="store_true",
                   help="save the full figsize with fixed margins instead of "
                        "cropping to content; use for a multi-panel grid")
    p.add_argument("--font-scale", type=float, default=1.0,
                   help="multiply every font size. A grid panel is placed at "
                        "its natural size, so this sets the type size on the "
                        "printed page directly")
    p.add_argument("--xtick-scale", type=float, default=1.0,
                   help="extra multiplier on the x tick labels only, applied "
                        "after --font-scale")
    p.add_argument("--bar-width", type=float, default=None,
                   help="bar width with groups one unit apart; defaults to "
                        "0.27 with the original bar and 0.36 without it")
    p.add_argument("--integer-yticks", action="store_true",
                   help="force integer y ticks, so panels of the same "
                        "experiment do not label their axes in different "
                        "number formats")
    p.add_argument("--legend-only", action="store_true",
                   help="write just the legend, one horizontal row, and exit; "
                        "for setting above a panel grid")
    p.add_argument("--legend-labels", nargs=2,
                   default=["Shifted", "Shifted + CPR"],
                   metavar=("HATCHED", "SOLID"),
                   help="text for the two entries of the standalone strip. The "
                        "per-panel wording differs (\"Shifted OD\" against "
                        "\"Shifted rho=0.5\"), so a shared strip needs one "
                        "name for both and the caption supplies the rest")
    p.add_argument("--figsize", nargs=2, type=float, default=list(FIGSIZE),
                   metavar=("W", "H"), help="inches")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--stem-prefix", default="constraint_shift",
                   help="leading component of the output filenames; give the "
                        "grid panels their own so they do not overwrite the "
                        "standalone figures")
    args = p.parse_args()
    os.makedirs(args.fig_dir, exist_ok=True)

    if args.font_scale != 1.0:
        for k in ("font.size", "axes.labelsize", "axes.titlesize",
                  "xtick.labelsize", "ytick.labelsize"):
            plt.rcParams[k] = plt.rcParams[k] * args.font_scale
    if args.xtick_scale != 1.0:
        plt.rcParams["xtick.labelsize"] *= args.xtick_scale

    if args.legend_only:
        legend_strip(os.path.join(args.fig_dir, "fig_shift_grid_legend"),
                     args.legend_labels, style=args.style,
                     fontsize=LEGEND_FS * args.font_scale, dpi=args.dpi)
        return

    common = dict(figsize=tuple(args.figsize), style=args.style,
                  legend=not args.no_legend,
                  axis_labels=not args.no_axis_labels,
                  fixed_canvas=args.fixed_canvas, font_scale=args.font_scale,
                  dpi=args.dpi, bar_width=args.bar_width,
                  integer_yticks=args.integer_yticks)

    if args.energy:
        for load_id in args.energy_loads:
            m, d = series_energy(args.energy_csv, load_id,
                                 mse_path=args.energy_mse_csv)
            if not m:
                print(f"no rows for load {load_id} in {args.energy_csv}")
                continue
            draw(m, d, "Regret (%)", r"Shifted $\rho{=}0.5$",
                 os.path.join(args.fig_dir,
                              f"{args.stem_prefix}_energy_load{load_id}"),
                 with_original=False, **common)
        return

    rows = load(args.results_dir)
    suffix = "_noorig" if args.no_original else ""
    if args.style != "outline":
        suffix += f"_{args.style}"
    keep = not args.no_original

    m, d = series(rows, "sp", args.deg, "forward", "cross")
    if m:
        draw(m, d, "Regret (%)", "Shifted OD",
             os.path.join(args.fig_dir,
                          f"{args.stem_prefix}_sp_d{args.deg}{suffix}"),
             with_original=keep, **common)

    m, d = series(rows, "ks", args.deg, "0.5", args.ks_ratio)
    if m:
        ratio_tag = args.ks_ratio.replace(".", "")
        draw(m, d, "Regret (%)", f"Capacity {args.ks_ratio}",
             os.path.join(args.fig_dir,
                          f"{args.stem_prefix}_ks_d{args.deg}"
                          f"_cap{ratio_tag}{suffix}"),
             with_original=keep, **common)


if __name__ == "__main__":
    main()
