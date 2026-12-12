import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DPI = 400

PANELS = [("fig_shift_grid_sp_d8_noorig", "Shortest Path"),
          ("fig_shift_grid_energy_load1", "Energy-1"),
          ("fig_shift_grid_energy_load2", "Energy-2")]
LEGEND = "fig_shift_grid_legend"

AX_LEFT0, AX_RIGHT = 0.118, 0.985
AX_BOTTOM0, AX_TOP = 0.130, 0.975


plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "standard",
})


def load(fig_dir, stem):
    path = os.path.join(fig_dir, f"{stem}.png")
    if not os.path.exists(path):
        raise SystemExit(
            f"missing {path}\nRender the panels first, e.g.\n"
            "  python scripts/plot_shift_bars.py --no-original --no-legend \\\n"
            "      --no-axis-labels --fixed-canvas --stem-prefix fig_shift_grid")
    return mpimg.imread(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fig-dir", default=os.path.join(_ROOT, "figures"))
    ap.add_argument("--caption-size", type=float, default=9.0)
    ap.add_argument("--label-size", type=float, default=9.5)
    ap.add_argument("--no-captions", action="store_true",
                    help="drop the (a)-(c) panel captions")
    ap.add_argument("--no-xlabel", action="store_true",
                    help="drop the shared \"Method\" label under the grid")
    ap.add_argument("--no-legend", action="store_true",
                    help="drop the shared key above the grid")
    ap.add_argument("--out", default="fig_shift_3x1")
    args = ap.parse_args()

    ax_cx = 0.5 * (AX_LEFT0 + AX_RIGHT)
    ax_cy = 0.5 * (AX_BOTTOM0 + AX_TOP)

    imgs = [load(args.fig_dir, s) for s, _ in PANELS]
    sizes = {im.shape[:2] for im in imgs}
    if len(sizes) != 1:
        raise SystemExit(
            "panels differ in size: " + repr(sorted(sizes)) + "\n"
            "All three must be rendered with --fixed-canvas, otherwise they "
            "cannot share one scale.")
    ph_px, pw_px = imgs[0].shape[:2]
    pw, ph = pw_px / DPI, ph_px / DPI

    ylab_w = 0.19
    xlab_h = 0.05 if args.no_xlabel else 0.23
    cap_h = 0.0 if args.no_captions else 0.21
    col_gap = 0.05

    fig_w = ylab_w + 3 * pw + 2 * col_gap
    leg_h, lw, lh, legend = 0.0, 0.0, 0.0, None
    if not args.no_legend:
        legend = load(args.fig_dir, LEGEND)
        lh_px, lw_px = legend.shape[:2]
        lw = min(lw_px / DPI, fig_w)
        if lw_px / DPI > fig_w:
            print(f"  legend is {lw_px / DPI:.2f} in wide and the figure is "
                  f"{fig_w:.2f}; shrinking it by {fig_w / (lw_px / DPI):.2f}. "
                  "Re-render it at a smaller --font-scale to keep it 1:1.")
        lh = lh_px * lw / lw_px
        leg_h = lh + 0.06

    fig_h = leg_h + ph + cap_h + xlab_h
    fig = plt.figure(figsize=(fig_w, fig_h))

    def rect(x, y, w, h):
        return [x / fig_w, y / fig_h, w / fig_w, h / fig_h]

    y = xlab_h + cap_h
    for i, (im, (_, name)) in enumerate(zip(imgs, PANELS)):
        x = ylab_w + i * (pw + col_gap)
        ax = fig.add_axes(rect(x, y, pw, ph))
        ax.imshow(im, interpolation="none")
        ax.set_axis_off()
        if not args.no_captions:
            fig.text(x=(x + ax_cx * pw) / fig_w, y=(y - cap_h * 0.72) / fig_h,
                     s=f"({chr(97 + i)}) {name}", ha="center", va="baseline",
                     fontsize=args.caption_size)

    cx_cols = [ylab_w + c * (pw + col_gap) + ax_cx * pw for c in range(3)]
    grid_cx = (sum(cx_cols) / 3) / fig_w
    grid_cy = (y + ax_cy * ph) / fig_h
    if legend is not None:
        ax = fig.add_axes(rect((fig_w - lw) / 2, fig_h - leg_h + 0.03, lw, lh))
        ax.imshow(legend, interpolation="none")
        ax.set_axis_off()

    if not args.no_xlabel:
        fig.text(grid_cx, 0.010, "Method", ha="center", va="bottom",
                 fontsize=args.label_size)
    fig.text(0.008, grid_cy, "Regret (%)", ha="left", va="center",
             rotation=90, fontsize=args.label_size)

    for ext in ("png", "pdf"):
        path = os.path.join(args.fig_dir, f"{args.out}.{ext}")
        fig.savefig(path, dpi=DPI)
        print(f"wrote {path}")
    print(f"  {fig_w:.2f} x {fig_h:.2f} in "
          f"({round(fig_w * DPI)}x{round(fig_h * DPI)} px), "
          f"panels {pw:.2f} x {ph:.2f} in placed 1:1")


if __name__ == "__main__":
    sys.exit(main())
