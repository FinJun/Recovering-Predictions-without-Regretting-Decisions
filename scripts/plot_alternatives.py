import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

_ROOT = Path(__file__).resolve().parents[1]

HASH_DTYPE = {c: str for c in
              ("config_id", "checkpoint_sha256", "data_cache_sha256",
               "saved_model_sha256")}

FIGSIZE = (3.5, 2.85)
LABEL_FS = 10.0

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11.5, "axes.labelsize": 11.5, "axes.titlesize": 11.5,
    "xtick.labelsize": 10.5, "ytick.labelsize": 10.5, "legend.fontsize": 10.5,
    "axes.linewidth": 0.9, "xtick.major.width": 0.9, "ytick.major.width": 0.9,
    "xtick.major.size": 3.0, "ytick.major.size": 3.0,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 400, "savefig.dpi": 400,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

CPRC, HYB, UNC, BASE, FLOORC = "#1F5FA0", "#C2562C", "#4A3AA7", "#3F3B36", "#C9C5BF"
WIDE_CPRC, WIDE_HYB, WIDE_UNC = "#2A78D6", "#EB6834", "#4A3AA7"
LABELC = "#6E6A63"

SURGERY_LABEL = {"cagrad": "CAGrad"}
SURGERY_COLOR = {"cagrad": "#8E3B6B"}
SURGERY_MARKER = {"cagrad": "v"}
SURGERY_MS = {"cagrad": 8.6}
MARK_SCALE = 1.0
SURGERY_ZORDER = {"cagrad": 6}
SURGERY_FACE = {"cagrad": "white"}


LEGEND_TEXT = {
    "lower": {"base": "trained base ($\\gamma\\!=\\!0$)",
              "hybrid": "hybrid objective",
              "nocone": "unconstrained"},
    "title": {"base": "Trained Base ($\\gamma\\!=\\!0$)",
              "hybrid": "Hybrid Objective",
              "nocone": "Unconstrained"},
}
LEGEND_CASE = "lower"


def legend_handles(keys):
    m = MARK_SCALE
    txt = LEGEND_TEXT[LEGEND_CASE]
    spec = {
        "base": dict(marker="o", ms=7.8 * m, mfc="white", mec=BASE, mew=1.7,
                     label=txt["base"]),
        "hybrid": dict(marker="s", ms=6.6 * m, mfc="white", mec=HYB, mew=1.6,
                       label=txt["hybrid"]),
        "nocone": dict(marker="X", ms=8.6 * m, mfc=UNC, mec="white", mew=1.1,
                       label=txt["nocone"]),
        "cpr": dict(marker="*", ms=17.0 * m, mfc=CPRC, mec="white", mew=1.2,
                    label="CPR"),
    }
    for k in SURGERY_LABEL:
        spec[k] = dict(marker=SURGERY_MARKER[k], ms=(SURGERY_MS[k] - 0.4) * m,
                       mfc=SURGERY_FACE[k], mec=SURGERY_COLOR[k], mew=1.6,
                       label=SURGERY_LABEL[k])
    return [Line2D([], [], ls="none", **spec[k]) for k in keys]


def legend_strip(keys, out, height=0.40, per_entry=1.55):
    fig = plt.figure(figsize=(per_entry * len(keys), height))
    fig.legend(handles=legend_handles(keys), loc="center", ncol=len(keys),
               frameon=False, handletextpad=0.4, columnspacing=1.6,
               borderpad=0.0, borderaxespad=0.0)
    for ext in ("pdf", "png"):
        path = _ROOT / f"{out}.{ext}"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, transparent=True)
        print(f"  wrote {path}")
    plt.close(fig)


def mean_point(pattern, label):
    files = sorted(glob.glob(str(_ROOT / pattern)))
    if not files:
        raise SystemExit(
            f"No data for '{label}'.\n  looked for: {pattern}\n"
            "Run the corresponding sweep first (scripts/reproduce.sh).")
    rows = [pd.read_csv(f, dtype=HASH_DTYPE).iloc[-1] for f in files]
    return (float(np.mean([r["mse"] for r in rows])),
            100.0 * float(np.mean([r["regret"] for r in rows])),
            len(files))


def paired_delta(pattern_a, pattern_b, key):
    def by_seed(pattern):
        return {int(r["seed"]): float(r[key]) for r in
                (pd.read_csv(f, dtype=HASH_DTYPE).iloc[-1]
                 for f in sorted(glob.glob(str(_ROOT / pattern))))}
    a, b = by_seed(pattern_a), by_seed(pattern_b)
    seeds = sorted(set(a) & set(b))
    return np.array([a[s] - b[s] for s in seeds]), seeds


def collect(prob, deg, base, gammas, nocone=False, reference=False,
            combined_root="results/combined", surgery=None,
            surgery_gamma="1.0"):
    d = {
        "base": mean_point(f"results/lp/{prob}_{base}_d{deg}_seed*.csv",
                           "trained base"),
        "cpr": mean_point(f"results/lp/{prob}_cpr_{base}_d{deg}_seed*_cfg*.csv",
                          "CPR"),
        "nocone": None,
        "floor": None,
        "cagrad": None,
        "gamma": [(g, *mean_point(
            f"{combined_root}/{base}_a{g}/{prob}_{base}_d{deg}_seed*.csv",
            f"hybrid gamma={g}")) for g in gammas],
    }
    if nocone:
        d["nocone"] = mean_point(
            f"results/lp/{prob}_mseft_{base}_d{deg}_seed*_cfg*.csv",
            "unconstrained correction")
    for key, root in (surgery or {}).items():
        d[key] = mean_point(
            f"{root}/{base}_a{surgery_gamma}/{prob}_{base}_d{deg}_seed*.csv",
            f"{key} gamma={surgery_gamma}")
    if reference:
        d["floor"] = mean_point(f"results/lp/{prob}_mse_d{deg}_seed*.csv",
                                "MSE-trained reference")
    return d


ENERGY_DIR = "results/paper_energy"


def collect_energy(load, base="spo", gammas=None, reference=False,
                   surgery=True, root=ENERGY_DIR):
    seed = pd.read_csv(_ROOT / root / "main_comparison_seed.csv")
    s = seed[(seed.load == load) & (seed.method == base)]
    if s.empty:
        raise SystemExit(f"no energy rows for load={load} base={base!r} in "
                         f"{root}/main_comparison_seed.csv")
    n = len(s)

    def pt(mse, reg):
        return float(mse.mean()), float(reg.mean()), n

    def sd(mse, reg):
        return float(mse.std(ddof=1)), float(reg.std(ddof=1))

    d = {"base": pt(s.mse_base, s.regret_base_pct),
         "cpr": pt(s.mse_cpr, s.regret_cpr_pct),
         "nocone": None, "floor": None, "cagrad": None,
         "gamma": []}
    err = {"base": sd(s.mse_base, s.regret_base_pct),
           "cpr": sd(s.mse_cpr, s.regret_cpr_pct)}

    hyb = pd.read_csv(_ROOT / root / "hybrid_summary.csv")
    hyb = hyb[(hyb.load == load) & (hyb.method == base)]

    def supplied(variant, gamma=None):
        q = hyb[hyb.variant == variant]
        if gamma is not None:
            q = q[np.isclose(q.gamma, float(gamma))]
        return None if q.empty else q.iloc[0]

    for g in (gammas or []):
        r = supplied("hybrid", g)
        if r is None:
            raise SystemExit(f"no energy hybrid row for load={load} gamma={g}")
        d["gamma"].append((g, float(r.mse_mean), float(r.regret_mean_pct),
                           int(r.n_seeds)))
        err[f"gamma:{g}"] = (float(r.mse_std), float(r.regret_std_pct))

    if surgery:
        r = supplied("cagrad")
        if r is not None:
            d["cagrad"] = (float(r.mse_mean), float(r.regret_mean_pct),
                           int(r.n_seeds))
            err["cagrad"] = (float(r.mse_std), float(r.regret_std_pct))

    if reference:
        ref = pd.read_csv(_ROOT / root / "prediction_references_seed.csv")
        m = ref[(ref.load == load) & (ref.reference == "MSE-100ep")]
        d["floor"] = (float(m.test_mse.mean()),
                      float(m.test_regret_pct.mean()), len(m))
    return d, err


def energy_paired(load, base="spo", root=ENERGY_DIR):
    seed = pd.read_csv(_ROOT / root / "main_comparison_seed.csv")
    s = seed[(seed.load == load) & (seed.method == base)].sort_values("seed")
    return (s.regret_cpr_pct - s.regret_base_pct).to_numpy(), \
        (s.mse_cpr - s.mse_base).to_numpy()


def gamma_label(g):
    return f"$\\gamma\\!=\\!{_gamma_value(g)}$"


def _gamma_value(g):
    v = float(g)
    if v > 0:
        k = np.log10(v)
        if abs(k - round(k)) < 1e-9:
            return f"10^{{{round(k)}}}"
    return f"{g}"


def gamma_group_label(gs):
    if len(gs) == 1:
        return gamma_label(gs[0])
    ordered = sorted(gs, key=float)
    return ("$\\gamma\\!=\\!"
            + ",\\;".join(_gamma_value(g) for g in ordered) + "$")


def cluster_break(values, ratio):
    v = sorted(values)
    cut = min(v) * ratio
    below = [y for y in v if y <= cut]
    above = [y for y in v if y > cut]
    if not below or not above:
        return None
    return max(below), min(above)


ERR_COLOR = {"base": BASE, "cpr": CPRC, "cagrad": SURGERY_COLOR["cagrad"]}


def error_points(d, err):
    gam = {f"gamma:{g}": (m, r) for g, m, r, _ in d["gamma"]}
    out = []
    for key, (xe, ye) in (err or {}).items():
        if key in gam:
            out.append((*gam[key], xe, ye, HYB))
        elif d.get(key) is not None:
            out.append((d[key][0], d[key][1], xe, ye,
                        ERR_COLOR.get(key, LABELC)))
    return out


def draw_error_bars(ax, d, err):
    for x, y, xe, ye, colour in error_points(d, err):
        ax.errorbar(x, y, xerr=xe, yerr=ye, fmt="none", ecolor=colour,
                    elinewidth=0.9, capsize=2.4, capthick=0.9, alpha=0.7,
                    zorder=2)


def draw_series(ax, d, curve, draw_nocone=True, err=None):
    if d["floor"] is not None:
        ax.axvline(d["floor"][0], color=FLOORC, lw=1.0, dashes=(4, 3), zorder=1)
    draw_error_bars(ax, d, err)
    gx, gy = zip(*curve)
    ax.plot(gx[1:], gy[1:], "s", ms=6.6 * MARK_SCALE, mfc="white", mec=HYB, mew=1.6,
            ls="none", zorder=3)
    if draw_nocone and d["nocone"] is not None:
        ax.plot(d["nocone"][0], d["nocone"][1], "X", ms=9.2 * MARK_SCALE,
                mfc=UNC, mec="white", mew=1.1, zorder=6)
    for key in ("cagrad",):
        if d.get(key) is not None:
            ax.plot(d[key][0], d[key][1], SURGERY_MARKER[key],
                    ms=SURGERY_MS[key] * MARK_SCALE,
                    mfc=SURGERY_FACE[key],
                    mec=SURGERY_COLOR[key], mew=1.6, ls="none",
                    zorder=SURGERY_ZORDER[key])
    ax.plot(d["base"][0], d["base"][1], "o", ms=8.4 * MARK_SCALE,
            mfc="white",
            mec=BASE, mew=1.7, zorder=7)
    ax.plot(d["cpr"][0], d["cpr"][1], "*", ms=20.0 * MARK_SCALE,
            mfc=CPRC,
            mec="white", mew=1.2, zorder=8)
    ax.set_axisbelow(True)
    ax.grid(color="#E8E5E0", lw=0.45)


_GAP = 0.013


def _placements(px, py, dx, dy, hx, hy):
    return ((px + hx + _GAP * dx, py + 0.008 * dy, "left", "bottom"),
            (px - hx - _GAP * dx, py + 0.008 * dy, "right", "bottom"),
            (px, py + hy + _GAP * dy, "center", "bottom"),
            (px, py - hy - _GAP * dy, "center", "top"))


def _mark_boxes(ax, marks):
    scale = ax.figure.dpi / 72.0
    out = []
    for x, y, ms in marks:
        px, py = ax.transData.transform((x, y))
        h = 0.5 * ms * scale
        out.append((px - h, py - h, px + h, py + h))
    return out


def _clamp_x(t, renderer, abox, dx):
    box = t.get_window_extent(renderer).extents
    shift = 0.0
    if box[2] > abox.x1:
        shift = abox.x1 - box[2]
    elif box[0] < abox.x0:
        shift = abox.x0 - box[0]
    if shift:
        t.set_x(t.get_position()[0] + shift * dx / max(abox.width, 1.0))
        box = t.get_window_extent(renderer).extents
    return box


def _overlaps(a, b, pad):
    return not (a[2] + pad < b[0] or b[2] + pad < a[0]
                or a[3] + pad < b[1] or b[3] + pad < a[1])


def place_labels(ax, points, labels, xlim, ylim, marks=()):
    dx, dy = xlim[1] - xlim[0], ylim[1] - ylim[0]
    boxes = _mark_boxes(ax, marks)
    renderer = ax.figure.canvas.get_renderer()
    pad = 0.02 * ax.figure.dpi

    abox = ax.get_window_extent()
    bb = abox
    scale = 0.5 * ax.figure.dpi / 72.0
    halves = {(round(x, 9), round(y, 9)):
              (ms * scale * dx / max(bb.width, 1.0),
               ms * scale * dy / max(bb.height, 1.0))
              for x, y, ms in marks}

    for (px, py), lab in zip(points, labels):
        if lab is None or not (ylim[0] <= py <= ylim[1]
                               and xlim[0] <= px <= xlim[1]):
            continue
        text, first = lab
        hx, hy = halves.get((round(px, 9), round(py, 9)), (0.0, 0.0))
        cand = _placements(px, py, dx, dy, hx, hy)
        order = [first] + [i for i in range(len(cand)) if i != first]
        drawn = None
        for i in order:
            tx, ty, ha, va = cand[i]
            t = ax.text(tx, ty, text, fontsize=LABEL_FS, color=LABELC,
                        ha=ha, va=va)
            box = _clamp_x(t, renderer, abox, dx)
            if not any(_overlaps(box, b, pad) for b in boxes):
                drawn = box
                break
            t.remove()
        if drawn is None:
            tx, ty, ha, va = cand[first]
            t = ax.text(tx, ty, text, fontsize=LABEL_FS, color=LABELC,
                        ha=ha, va=va)
            drawn = _clamp_x(t, renderer, abox, dx)
        boxes.append(drawn)


def reference_label_y(d, ylim, above_cpr=False):
    yspan = ylim[1] - ylim[0]
    cpr_left = d["cpr"][0] < d["floor"][0]
    cpr_low = d["cpr"][1] < 0.5 * (ylim[0] + ylim[1])
    if above_cpr or (cpr_left and cpr_low):
        return d["cpr"][1] + 0.08 * yspan
    return ylim[0] + 0.04 * yspan


_BREAK_KW = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=4.5,
                 linestyle="none", color="0.35", mec="0.35", mew=0.8,
                 clip_on=False)


def y_break_marks(ax_top, ax_bot, xs=(0,)):
    ax_top.plot(list(xs), [0] * len(xs), transform=ax_top.transAxes, **_BREAK_KW)
    ax_bot.plot(list(xs), [1] * len(xs), transform=ax_bot.transAxes, **_BREAK_KW)


def x_break_marks(ax_left, ax_right, ys=(0,)):
    ax_left.plot([1] * len(ys), list(ys), transform=ax_left.transAxes, **_BREAK_KW)
    ax_right.plot([0] * len(ys), list(ys), transform=ax_right.transAxes, **_BREAK_KW)


def draw_offscale_nocone(ax, d, xlim, ylim):
    dy = ylim[1] - ylim[0]
    x, y = d["nocone"][0], ylim[1] - dy * 0.055
    ax.plot(x, y, "X", ms=9.2, mfc=UNC, mec="white", mew=1.1,
            zorder=8, clip_on=False)
    ax.annotate("", xy=(x, ylim[1] + dy * 0.045), xytext=(x, y + dy * 0.030),
                arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.34",
                                color=UNC, lw=0.9),
                annotation_clip=False, zorder=8)
    ax.text(x + (xlim[1] - xlim[0]) * 0.028, y, f"{d['nocone'][1]:.1f}%",
            fontsize=LABEL_FS, color=UNC, ha="left", va="center")


def panel_spec(d, err, args):
    curve = [(d["base"][0], d["base"][1])] + [(m, r) for _, m, r, _ in d["gamma"]]
    surgery_pts = [(k, d[k]) for k in ("cagrad",)
                   if d.get(k) is not None]
    pts = curve + [(d["cpr"][0], d["cpr"][1])] \
        + [(v[0], v[1]) for _, v in surgery_pts]
    if d["nocone"] is not None:
        pts = pts + [(d["nocone"][0], d["nocone"][1])]
    xs = [p[0] for p in pts]
    if d["floor"] is not None:
        xs = xs + [d["floor"][0]]
    in_range = pts[:-1] if args.offscale_unconstrained else pts
    ys = [p[1] for p in in_range]
    for ex, ey, xe, ye, _ in error_points(d, err):
        xs += [ex - xe, ex + xe]
        ys += [ey - ye, ey + ye]
    xspan = max(xs) - min(xs)
    pad_l, pad_r = (0.13, 0.20)
    if args.energy is not None:
        pad_l, pad_r = (0.13 if d["floor"] is not None else 0.07), 0.07
    xlim = (min(xs) - pad_l * xspan, max(xs) + pad_r * xspan)

    yspan_ref = max(ys) - min(ys)

    labelled = list(curve) + [(d["cpr"][0], d["cpr"][1])] \
        + [(v[0], v[1]) for _, v in surgery_pts]

    def coincident(a, b):
        return (abs(a[0] - b[0]) / xspan < 0.02
                and abs(a[1] - b[1]) / yspan_ref < 0.03)

    group_of = {}
    for i in range(len(d["gamma"])):
        for rep in dict.fromkeys(group_of.values()):
            if coincident(curve[i + 1], curve[rep + 1]):
                group_of[i] = rep
                break
        else:
            group_of[i] = i
    members = {}
    for i, rep in group_of.items():
        members.setdefault(rep, []).append(i)

    draw_curve = list(curve)
    for rep, idx in sorted(members.items()):
        if len(idx) < 2:
            continue
        for k, i in enumerate(sorted(idx)):
            step = k - (len(idx) - 1) / 2.0
            px, py = curve[i + 1]
            draw_curve[i + 1] = (px + step * 0.011 * xspan,
                                 py + step * 0.017 * yspan_ref)
    labelled = list(draw_curve) + [(d["cpr"][0], d["cpr"][1])] \
        + [(v[0], v[1]) for _, v in surgery_pts]

    merged = {}
    for k, v in surgery_pts:
        for gi, gpt in enumerate(curve[1:]):
            if coincident((v[0], v[1]), gpt):
                merged[group_of[gi]] = " = " + SURGERY_LABEL[k]
                labelled = [p for p in labelled if p != (v[0], v[1])]
                break

    def side_blocked(px, py, sign):
        return any(0 < (qx - px) / xspan * sign < 0.30
                   and abs(qy - py) / yspan_ref < 0.12
                   for qx, qy in labelled)

    def vert_blocked(px, py, sign):
        return any(0 < (qy - py) / yspan_ref * sign < 0.15
                   and abs(qx - px) / xspan < 0.15
                   for qx, qy in labelled)

    def label_offset(px, py):
        if not side_blocked(px, py, +1):
            return 0
        if not side_blocked(px, py, -1):
            return 1
        if not vert_blocked(px, py, +1):
            return 2
        return 3

    gamma_labels = [None]
    for i, (g, *_) in enumerate(d["gamma"]):
        if group_of[i] != i:
            gamma_labels.append(None)
            continue
        gs = [d["gamma"][j][0] for j in members[i]]
        gamma_labels.append((gamma_group_label(gs) + merged.get(i, ""),
                             label_offset(*draw_curve[i + 1])))

    bottom_pad = 0.24 if any(lb and lb[1] == 3
                             for lb in gamma_labels) else 0.13

    marks = [(x, y, 6.6 * MARK_SCALE) for x, y in draw_curve[1:]]
    marks.append((d["base"][0], d["base"][1], 8.4 * MARK_SCALE))
    marks.append((d["cpr"][0], d["cpr"][1], 20.0 * MARK_SCALE))
    for key, v in surgery_pts:
        marks.append((v[0], v[1], SURGERY_MS[key] * MARK_SCALE))
    if d["nocone"] is not None and not args.offscale_unconstrained:
        marks.append((d["nocone"][0], d["nocone"][1], 9.2 * MARK_SCALE))

    annot_pts = list(draw_curve) + [(d["cpr"][0], d["cpr"][1])] \
        + [(v[0], v[1]) for _, v in surgery_pts]
    annot_lab = list(gamma_labels) + [None] + [None] * len(surgery_pts)

    keys = ["base"]
    if d["gamma"]:
        keys.append("hybrid")
    if d["nocone"] is not None:
        keys.append("nocone")
    keys += [k for k, _ in surgery_pts]
    keys.append("cpr")
    handles = legend_handles(keys)
    return dict(curve=curve, draw_curve=draw_curve, annot_pts=annot_pts,
                annot_lab=annot_lab, marks=marks, handles=handles,
                keys=keys, xs=xs, ys=ys, xlim=xlim, xspan=xspan,
                bottom_pad=bottom_pad, surgery_pts=surgery_pts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prob", default="sp", choices=["sp", "ks"])
    ap.add_argument("--energy", type=int, default=None, choices=[1, 2],
                    metavar="LOAD",
                    help="draw the energy figure for this load instead of the "
                         "LP one; --prob/--deg/--gammas are then unused")
    ap.add_argument("--deg", type=int, default=8)
    ap.add_argument("--base", default="spo")
    ap.add_argument("--gammas", nargs="+",
                    default=["0.01", "0.1", "1.0", "10.0"])
    ap.add_argument("--break-y", dest="broken", action="store_true",
                    help="break the regret axis to expand the low cluster")
    ap.add_argument("--break-at", nargs=2, type=float, default=None,
                    metavar=("LOW", "HIGH"),
                    help="regret values bounding the break; overrides "
                         "--break-ratio")
    ap.add_argument("--width-ratios", nargs=2, type=float, default=[2.7, 1.0],
                    metavar=("LOW", "HIGH"),
                    help="panel widths for --break-x. The default gives the "
                         "low-MSE segment the room because that is where the "
                         "LP frontier sits; energy is the other way round "
                         "(only CPR is below the break), so pass 1.0 2.6.")
    ap.add_argument("--break-ratio", type=float, default=1.5,
                    help="lower segment holds points within this multiple of "
                         "the minimum regret (default 1.5)")
    ap.add_argument("--break-x", dest="broken_x", action="store_true",
                    help="break the MSE axis to separate CPR from the nearest "
                         "hybrid run")
    ap.add_argument("--offscale-unconstrained", action="store_true",
                    help="mark the unconstrained point above the axis instead "
                         "of plotting it in range; it alone sets the upper "
                         "limit and costs everything else its resolution "
                         "(implies --show-unconstrained)")
    ap.add_argument("--show-unconstrained", action="store_true",
                    help="also plot the unconstrained (mseft) correction")
    ap.add_argument("--show-reference", action="store_true",
                    help="also draw the MSE-trained model as a vertical line")
    ap.add_argument("--legend", action="store_true",
                    help="draw the legend box instead of direct labels")
    ap.add_argument("--errorbars", action="store_true",
                    help="draw seed standard deviations (energy only; the LP "
                         "figures report a paired difference instead)")
    ap.add_argument("--surgery", action="store_true",
                    help="also plot the gradient-surgery hybrid variants")
    ap.add_argument("--surgery-methods", nargs="+", default=["cagrad"],
                    choices=["cagrad"])
    ap.add_argument("--cagrad-root", default="results/combined_cagrad")
    ap.add_argument("--surgery-gamma", default="1.0",
                    help="the only gamma both surgery sweeps completed")
    ap.add_argument("--combined-root", default="results/combined",
                    help="root of the hybrid sweep")
    ap.add_argument("--fixed-canvas", action="store_true",
                    help="save the full figsize with fixed margins instead of "
                         "cropping to content; use for a multi-panel grid")
    ap.add_argument("--font-scale", type=float, default=1.0,
                    help="multiply every font size (ticks, labels, gamma "
                         "annotations, legend)")
    ap.add_argument("--legend-case", default="lower",
                    choices=sorted(LEGEND_TEXT),
                    help="capitalisation of the descriptive legend entries; "
                         "CAGrad/CPR are proper nouns and never change")
    ap.add_argument("--mark-scale", type=float, default=1.0,
                    help="multiply every marker size")
    ap.add_argument("--no-axis-labels", action="store_true",
                    help="omit the axis labels; use when a grid supplies them")
    ap.add_argument("--figsize", nargs=2, type=float, default=list(FIGSIZE),
                    metavar=("W", "H"),
                    help="inches; with --no-axis-labels a shorter panel is "
                         "wanted because the reclaimed strip is no longer used")
    ap.add_argument("--legend-only", action="store_true",
                    help="write just the legend, one horizontal row, and exit")
    ap.add_argument("--legend-keys", nargs="+",
                    default=["base", "hybrid", "cagrad", "cpr"],
                    choices=["base", "hybrid", "nocone", "cagrad", "cpr"],
                    help="entries and their left-to-right order")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    global LEGEND_CASE
    LEGEND_CASE = args.legend_case
    if args.mark_scale != 1.0:
        global MARK_SCALE
        MARK_SCALE = args.mark_scale
    if args.font_scale != 1.0:
        global LABEL_FS
        for k in ("font.size", "axes.labelsize", "axes.titlesize",
                  "xtick.labelsize", "ytick.labelsize", "legend.fontsize"):
            plt.rcParams[k] = plt.rcParams[k] * args.font_scale
        LABEL_FS *= args.font_scale

    if args.legend_only:
        legend_strip(args.legend_keys,
                     args.out or "figures/fig_alternatives_legend",
                     height=0.40 * args.font_scale,
                     per_entry=1.55 * args.font_scale)
        return

    show_nocone = args.show_unconstrained or args.offscale_unconstrained
    if show_nocone:
        global CPRC, HYB, UNC
        CPRC, HYB, UNC = WIDE_CPRC, WIDE_HYB, WIDE_UNC

    err = None
    if args.energy is not None:
        d, err = collect_energy(args.energy, args.base, gammas=args.gammas,
                                reference=args.show_reference,
                                surgery=args.surgery)
        if not args.errorbars:
            err = None
        head = f"=== energy load {args.energy}, {args.base} base ==="
    else:
        d = collect(args.prob, args.deg, args.base, args.gammas,
                    nocone=show_nocone, reference=args.show_reference,
                    combined_root=args.combined_root,
                    surgery=({m: {"cagrad": args.cagrad_root}[m]
                              for m in args.surgery_methods}
                             if args.surgery else None),
                    surgery_gamma=args.surgery_gamma)
        head = f"=== {args.prob} deg{args.deg}, {args.base} base (seed means) ==="

    print(head)
    print(f"  {'base (gamma=0)':22s} MSE {d['base'][0]:9.3f}  "
          f"regret {d['base'][1]:7.3f}%  n={d['base'][2]}")
    for g, m, r, n in d["gamma"]:
        print(f"  {'gamma=' + g:22s} MSE {m:9.3f}  regret {r:7.3f}%  n={n}")
    for key, name in (("cpr", "CPR"),
                      ("cagrad", "CAGrad"), ("nocone", "unconstrained"),
                      ("floor", "MSE-trained")):
        if d[key] is None:
            continue
        extra = ""
        if err and key in err:
            extra = f"  (sd {err[key][0]:.1f} / {err[key][1]:.4f}pp)"
        print(f"  {name:22s} MSE {d[key][0]:9.3f}  "
              f"regret {d[key][1]:7.3f}%  n={d[key][2]}{extra}")

    if args.energy is not None:
        dr, dm = energy_paired(args.energy, args.base)
        print(f"  paired CPR - base, {len(dr)} seeds: "
              f"regret {dr.mean():+.4f} +/- {dr.std(ddof=1):.4f} pp, "
              f"MSE {dm.mean():+.1f} +/- {dm.std(ddof=1):.1f}")
        if d["cagrad"] is not None:
            print(f"  CAGrad - base (unpaired, means only): "
                  f"regret {d['cagrad'][1] - d['base'][1]:+.4f} pp, "
                  f"MSE {d['cagrad'][0] - d['base'][0]:+.1f}")
    else:
        base_pat = f"results/lp/{args.prob}_{args.base}_d{args.deg}_seed*.csv"
        for name, pat in (
                ("CPR", f"results/lp/{args.prob}_cpr_{args.base}"
                        f"_d{args.deg}_seed*_cfg*.csv"),
                ("unconstrained", f"results/lp/{args.prob}_mseft_{args.base}"
                                  f"_d{args.deg}_seed*_cfg*.csv")):
            dr, seeds = paired_delta(pat, base_pat, "regret")
            dm, _ = paired_delta(pat, base_pat, "mse")
            if len(seeds) > 1:
                print(f"  paired {name} - base, {len(seeds)} seeds: "
                      f"regret {100*dr.mean():+.3f} "
                      f"+/- {100*dr.std(ddof=1):.3f} pp, "
                      f"MSE {dm.mean():+.3f} +/- {dm.std(ddof=1):.3f}")

    P = panel_spec(d, err, args)
    curve, draw_curve = P['curve'], P['draw_curve']
    annot_pts, annot_lab = P['annot_pts'], P['annot_lab']
    marks, handles = P['marks'], P['handles']
    xs, ys, xlim = P['xs'], P['ys'], P['xlim']
    bottom_pad = P['bottom_pad']


    if args.broken_x:
        chosen = cluster_break(xs, args.break_ratio)
        if chosen is None:
            raise SystemExit(
                "Every point is within --break-ratio of the smallest MSE, so an "
                "x break would leave a segment empty. Knapsack is like this "
                "(138.2 .. 152.0) and does not need the break: CPR is already "
                "the leftmost mark by a wide margin.")
        low, high = chosen
        lo = [x for x in xs if x <= low]
        hi = [x for x in xs if x >= high]
        lo_span = (max(lo) - min(lo)) or 0.02 * (max(hi) - min(hi))
        hi_span = (max(hi) - min(hi)) or lo_span
        xlim_lo = (min(lo) - 0.30 * lo_span, max(lo) + 0.55 * lo_span)
        xlim_hi = (min(hi) - 0.35 * hi_span, max(hi) + 0.35 * hi_span)
        yspan = max(ys) - min(ys)
        ylim = (min(ys) - bottom_pad * yspan, max(ys) + 0.38 * yspan)

        fig, (ax_l, ax_r) = plt.subplots(
            1, 2, sharey=True, figsize=tuple(args.figsize),
            gridspec_kw=dict(width_ratios=args.width_ratios, wspace=0.07))
        for ax, xl in ((ax_l, xlim_lo), (ax_r, xlim_hi)):
            ax.set_xlim(*xl)
            ax.set_ylim(*ylim)
            draw_series(ax, d, draw_curve, err=err)
            place_labels(ax, annot_pts, annot_lab, xl, ylim, marks)
        if args.width_ratios[0] < args.width_ratios[1]:
            ax_l.xaxis.set_major_locator(MaxNLocator(nbins=1))
        ax_l.spines["right"].set_visible(False)
        ax_r.spines["left"].set_visible(False)
        ax_r.tick_params(axis="y", which="both", left=False)
        x_break_marks(ax_l, ax_r, ys=(0, 1))
        if d["floor"] is not None:
            ax_l.text(d["floor"][0] - (xlim_lo[1] - xlim_lo[0]) * 0.018,
                      reference_label_y(d, ylim), "MSE-trained",
                      fontsize=LABEL_FS, color=LABELC, ha="right", va="bottom",
                      rotation=90)
        if not args.no_axis_labels:
            fig.supxlabel("Test MSE", fontsize=plt.rcParams["axes.labelsize"],
                          y=0.03 if args.fixed_canvas else -0.03)
            ax_l.set_ylabel("Test regret (%)")
        if args.legend:
            ax_r.legend(handles=handles, loc="upper right",
                        bbox_to_anchor=(1.0, 0.955), frameon=False,
                        handletextpad=0.4, labelspacing=0.28, borderpad=0.1,
                        borderaxespad=0.0)
        print(f"  x-axis break: {low:.3f} .. {high:.3f}")
    elif not args.broken:
        fig, ax = plt.subplots(figsize=tuple(args.figsize))
        yspan = max(ys) - min(ys)
        ylim = (min(ys) - bottom_pad * yspan,
                max(ys) + (0.60 if (args.legend or args.energy is None)
                           else 0.16) * yspan)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        draw_series(ax, d, draw_curve, err=err,
                    draw_nocone=not args.offscale_unconstrained)
        if args.offscale_unconstrained:
            draw_offscale_nocone(ax, d, xlim, ylim)
        place_labels(ax, annot_pts, annot_lab, xlim, ylim, marks)
        if d["floor"] is not None:
            ax.text(d["floor"][0] - (xlim[1] - xlim[0]) * 0.018,
                    reference_label_y(d, ylim,
                                      above_cpr=args.energy is not None),
                    "MSE-trained",
                    fontsize=LABEL_FS, color=LABELC, ha="right", va="bottom",
                    rotation=90)
        if not args.no_axis_labels:
            ax.set_xlabel("Test MSE")
            ax.set_ylabel("Test regret (%)")
        if args.legend:
            ax.legend(handles=handles, loc="upper right", frameon=False,
                      handletextpad=0.4, labelspacing=0.28, borderpad=0.1,
                      borderaxespad=0.2)
    else:
        chosen = args.break_at or cluster_break(ys, args.break_ratio)
        if chosen is None:
            raise SystemExit(
                'Not enough distinct regret values to place a break; '
                'use --no-break.')
        low, high = chosen
        lo_pts = [y for y in ys if y <= low]
        hi_pts = [y for y in ys if y >= high]
        lo_span, hi_span = max(lo_pts) - min(lo_pts), max(hi_pts) - min(hi_pts)
        ylim_lo = (min(lo_pts) - bottom_pad * 1.7 * lo_span, max(lo_pts) + 0.22 * lo_span)
        ylim_hi = (min(hi_pts) - 0.10 * hi_span, max(hi_pts) + 0.16 * hi_span)

        fig, (ax_hi, ax_lo) = plt.subplots(
            2, 1, sharex=True,
            figsize=(args.figsize[0], args.figsize[1] * 1.08),
            gridspec_kw=dict(height_ratios=[1.0, 1.35], hspace=0.08))
        for ax, ylim in ((ax_hi, ylim_hi), (ax_lo, ylim_lo)):
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            draw_series(ax, d, draw_curve, err=err)
            place_labels(ax, annot_pts, annot_lab, xlim, ylim, marks)

        ax_hi.spines["bottom"].set_visible(False)
        ax_hi.tick_params(axis="x", which="both", bottom=False)
        ax_lo.spines["top"].set_visible(False)
        y_break_marks(ax_hi, ax_lo, xs=(0, 1))

        if d["floor"] is not None:
            ax_lo.text(d["floor"][0] - (xlim[1] - xlim[0]) * 0.018,
                       reference_label_y(d, ylim_lo), "MSE-trained",
                       fontsize=LABEL_FS, color=LABELC, ha="right", va="bottom",
                       rotation=90)
        if not args.no_axis_labels:
            ax_lo.set_xlabel("Test MSE")
        if not args.no_axis_labels:
            fig.supylabel("Test regret (%)",
                      fontsize=plt.rcParams["axes.labelsize"],
                      x=0.035 if args.fixed_canvas else 0.005)
        if args.legend:
            ax_hi.legend(handles=handles, loc="upper right", frameon=False,
                         handletextpad=0.4, labelspacing=0.26, borderpad=0.1,
                         borderaxespad=0.15)
        print(f"  y-axis break: {low:.3f} .. {high:.3f}")

    stem = args.out or (
        f"figures/fig_alternatives_energy_load{args.energy}_{args.base}"
        if args.energy is not None else
        f"figures/fig_alternatives_{args.prob}_d{args.deg}_{args.base}")
    save_kw = {}
    if args.fixed_canvas:
        plt.rcParams["savefig.bbox"] = "standard"
        f = args.font_scale
        if args.no_axis_labels:
            fig.subplots_adjust(left=0.115 * f, right=0.985,
                                bottom=0.095 * f, top=0.975)
        else:
            fig.subplots_adjust(left=0.175 * f, right=0.985,
                                bottom=0.165 * f, top=0.975)

    for ext in ("pdf", "png"):
        path = _ROOT / f"{stem}.{ext}"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, **save_kw)
        print(f"  wrote {path}")


if __name__ == "__main__":
    sys.exit(main())
