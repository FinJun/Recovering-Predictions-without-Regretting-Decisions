import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon

_ROOT = Path(__file__).resolve().parents[1]

NAVY = "#1F5FA0"
TERRA = "#C2562C"
INK = "#3F3B36"
GRIDC = "#E8E5E0"
BANDC = "#EDEAE5"
LABELC = "#6E6A63"

SIZING = {
    "one": dict(figsize=(3.4, 1.90), label=9.0, tick=8.0, legend=8.0,
                caption=9.4, band=6.8, dot=5.0,
                margins=dict(left=0.135, right=0.995, top=0.885, bottom=0.315,
                             wspace=0.36),
                caption_y=0.022, compact=True),
    "two": dict(figsize=(7.0, 3.45), label=11.5, tick=10.5, legend=10.5,
                caption=12.5, band=8.5, dot=14.0,
                margins=dict(left=0.078, right=0.988, top=0.855, bottom=0.235,
                             wspace=0.26),
                caption_y=0.045, compact=False),
}


def _apply_rc(S, usetex=True):
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    if usetex:
        plt.rcParams["text.usetex"] = True
        plt.rcParams["text.latex.preamble"] = r"\usepackage{times}"
    else:
        plt.rcParams["text.usetex"] = False
        plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
        "font.size": S["label"], "axes.labelsize": S["label"],
        "axes.titlesize": S["label"],
        "xtick.labelsize": S["tick"], "ytick.labelsize": S["tick"],
        "legend.fontsize": S["legend"],
        "axes.linewidth": 0.9 * S["label"] / 11.5,
        "xtick.major.width": 0.9 * S["label"] / 11.5,
        "ytick.major.width": 0.9 * S["label"] / 11.5,
        "xtick.major.size": 3.0 * S["label"] / 11.5,
        "ytick.major.size": 3.0 * S["label"] / 11.5,
        "xtick.major.pad": 2.5, "ytick.major.pad": 2.0,
        "axes.labelpad": 3.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 400, "savefig.dpi": 400,
    })


def _load(csv_path):
    df = pd.read_csv(csv_path)
    return df[df["spo_gradient_nonzero"].astype(bool)].copy()


def _panel_alignment(ax, nz, S):
    cos = nz["local_cosine"].to_numpy()
    viol = nz["samplewise_violation"].astype(bool).to_numpy()

    hi = float(np.ceil(cos.max() * 10) / 10)
    lo = -0.10
    bins = np.linspace(0.0, hi, 19)

    ax.grid(axis="y", color=GRIDC, lw=0.5, zorder=0)
    ax.set_axisbelow(True)

    ax.axvspan(lo, 0.0, color=BANDC, lw=0, zorder=0.5)
    ax.axvline(0.0, color=INK, lw=0.9 * S["label"] / 11.5, zorder=2)

    ax.hist([cos[~viol], cos[viol]], bins=bins, stacked=True,
            color=[NAVY, TERRA], edgecolor="white",
            linewidth=0.4 * S["label"] / 11.5, zorder=3)

    ax.set_xlim(lo, hi)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.02)
    ax.set_xticks([0.0, 0.4, 0.8] if S["compact"]
                  else [0.0, 0.2, 0.4, 0.6, 0.8])
    if S["compact"]:
        ax.set_yticks([0, 100, 200])
    maths = (r"$\cos(\nabla \ell_i^{\mathrm{MSE}},\, "
             r"\nabla \ell_i^{\mathrm{DFL}})$")
    ax.set_xlabel(maths if S["compact"] else f"Cosine similarity, {maths}")
    ax.set_ylabel("Samples")

    ax.text(-0.05, ax.get_ylim()[1] * 0.5, "no negative alignment",
            rotation=90, ha="center", va="center", color=LABELC,
            fontsize=S["band"])


def _panel_shared(ax, nz, S):
    x = nz["shared_mse_change"].to_numpy()
    y = nz["shared_spo_change"].to_numpy()
    viol = nz["samplewise_violation"].astype(bool).to_numpy()

    def _pad(v, frac=0.06):
        lo, hi = v.min(), v.max()
        m = (hi - lo) * frac
        return lo - m, hi + m
    xlo, xhi = _pad(x)
    ylo, yhi = _pad(y)

    ax.grid(color=GRIDC, lw=0.5, zorder=0)
    ax.set_axisbelow(True)

    ax.add_patch(Polygon(
        [(0, ylo), (xhi, ylo), (xhi, yhi), (xlo, yhi), (xlo, 0), (0, 0)],
        closed=True, facecolor=TERRA, alpha=0.09, lw=0, zorder=0.5))

    lw = 0.9 * S["label"] / 11.5
    ax.axhline(0.0, color=INK, lw=lw, zorder=2)
    ax.axvline(0.0, color=INK, lw=lw, zorder=2)

    ax.scatter(x[~viol], y[~viol], s=S["dot"], c=NAVY, alpha=0.55,
               linewidths=0.0, zorder=3, rasterized=True)
    ax.scatter(x[viol], y[viol], s=S["dot"], c=TERRA, alpha=0.55,
               linewidths=0.0, zorder=4, rasterized=True)

    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_xticks([-0.5, 0.0, 0.5] if S["compact"]
                  else [-0.75, -0.50, -0.25, 0.0, 0.25, 0.50])
    ax.set_xlabel(r"First-order $\Delta$MSE" if S["compact"]
                  else "First-order change in MSE")
    ax.set_ylabel(r"First-order $\Delta$DFL" if S["compact"]
                  else "First-order change in DFL")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv",
                    default=str(_ROOT / "fig_ks_spo_shared_gradient_interference.csv"))
    ap.add_argument("--out",
                    default=str(_ROOT / "figures" / "fig_gradient_interference"),
                    help="output stem; .pdf and .png are written")
    ap.add_argument("--two-column", action="store_true",
                    help="size for a figure* spanning the text width instead "
                         "of a one-column float")
    ap.add_argument("--figsize", nargs=2, type=float, default=None,
                    help="override the preset width/height, in inches")
    ap.add_argument("--no-usetex", action="store_true",
                    help="render the maths with matplotlib's STIX instead of "
                         "a LaTeX run; only for machines without a TeX "
                         "install, since the glyphs then differ from the body")
    args = ap.parse_args()

    S = SIZING["two" if args.two_column else "one"]
    _apply_rc(S, usetex=not args.no_usetex)
    nz = _load(args.csv)

    figsize = tuple(args.figsize) if args.figsize else S["figsize"]
    fig, (axa, axb) = plt.subplots(1, 2, figsize=figsize)
    fig.subplots_adjust(**S["margins"])

    _panel_alignment(axa, nz, S)
    _panel_shared(axb, nz, S)

    for ax, cap in ((axa, "(a) Gradient alignment"), (axb, "(b) Shared update")):
        pos = ax.get_position()
        fig.text((pos.x0 + pos.x1) / 2, S["caption_y"], cap, ha="center",
                 va="baseline", fontsize=S["caption"])

    viol_label = ("At least one increases" if not args.two_column
                  else "At least one increases (violation)")
    handles = [Patch(facecolor=NAVY, label="Both losses decrease"),
               Patch(facecolor=TERRA, label=viol_label)]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               handletextpad=0.4, columnspacing=1.1, handlelength=1.1,
               borderaxespad=0.0, bbox_to_anchor=(0.5, 1.0))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=400)
    print(f"wrote {out}.pdf / .png  "
          f"({figsize[0]} x {figsize[1]} in, "
          f"{'two' if args.two_column else 'one'}-column sizing; "
          f"n={len(nz)}, {100*(nz['local_cosine']>0).mean():.0f}% positive, "
          f"{100*nz['samplewise_violation'].mean():.1f}% violate)")


if __name__ == "__main__":
    main()
