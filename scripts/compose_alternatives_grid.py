import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DPI = 400

PANELS = [("fig_alternatives_grid_sp", "Shortest Path"),
          ("fig_alternatives_grid_ks", "Knapsack"),
          ("fig_alternatives_grid_energy1", "Energy-1"),
          ("fig_alternatives_grid_energy2", "Energy-2")]
LEGEND = "fig_alternatives_legend"

AX_LEFT0, AX_RIGHT = 0.115, 0.985
AX_BOTTOM0, AX_TOP = 0.095, 0.975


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
        raise SystemExit(f"missing {path}\nRender the panels first with "
                         "--fixed-canvas --no-axis-labels.")
    return mpimg.imread(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fig-dir", default=os.path.join(_ROOT, "figures"))
    ap.add_argument("--legend-frac", type=float, default=0.0,
                    help="legend width as a fraction of the figure width; "
                         "0 places it 1:1 (shrunk only if it would overflow)")
    ap.add_argument("--caption-size", type=float, default=13.5)
    ap.add_argument("--label-size", type=float, default=14.0)
    ap.add_argument("--panel-font-scale", type=float, default=1.0,
                    help="the --font-scale the panels were rendered with; the "
                         "reserved margins scale with it, so the captions "
                         "would otherwise no longer sit on the plot box")
    ap.add_argument("--no-captions", action="store_true",
                    help="drop the (a)-(d) panel captions")
    ap.add_argument("--out", default="fig_alternatives_2x2")
    args = ap.parse_args()

    ax_left = AX_LEFT0 * args.panel_font_scale
    ax_bottom = AX_BOTTOM0 * args.panel_font_scale
    ax_cx = 0.5 * (ax_left + AX_RIGHT)
    ax_cy = 0.5 * (ax_bottom + AX_TOP)

    imgs = [load(args.fig_dir, s) for s, _ in PANELS]
    sizes = {im.shape[:2] for im in imgs}
    if len(sizes) != 1:
        raise SystemExit(
            "panels differ in size: " + repr(sorted(sizes)) + "\n"
            "All four must be rendered with --fixed-canvas, otherwise they "
            "cannot share one scale.")
    ph_px, pw_px = imgs[0].shape[:2]
    pw, ph = pw_px / DPI, ph_px / DPI

    legend = load(args.fig_dir, LEGEND)
    lh_px, lw_px = legend.shape[:2]

    ylab_w = 0.30
    xlab_h = 0.26
    cap_h = 0.0 if args.no_captions else 0.26
    col_gap, row_gap = 0.10, 0.10
    grid_w = ylab_w + 2 * pw + col_gap
    if args.legend_frac > 0:
        lw = args.legend_frac * grid_w
    else:
        lw = min(lw_px / DPI, grid_w)
        if lw_px / DPI > grid_w:
            print(f"  legend is {lw_px / DPI:.2f} in wide and the figure is "
                  f"{grid_w:.2f}; shrinking it by "
                  f"{grid_w / (lw_px / DPI):.2f}. Re-render the legend at a "
                  "smaller --font-scale to keep it 1:1.")
    lh = lh_px * lw / lw_px
    leg_h = lh + 0.14

    fig_w = ylab_w + 2 * pw + col_gap
    fig_h = leg_h + 2 * (ph + cap_h) + row_gap + xlab_h
    fig = plt.figure(figsize=(fig_w, fig_h))

    def rect(x, y, w, h):
        return [x / fig_w, y / fig_h, w / fig_w, h / fig_h]

    for i, (im, (_, name)) in enumerate(zip(imgs, PANELS)):
        col, row = i % 2, i // 2
        x = ylab_w + col * (pw + col_gap)
        y = fig_h - leg_h - (row + 1) * ph - row * (cap_h + row_gap)
        ax = fig.add_axes(rect(x, y, pw, ph))
        ax.imshow(im, interpolation="none")
        ax.set_axis_off()
        if not args.no_captions:
            fig.text(x=(x + ax_cx * pw) / fig_w, y=(y - cap_h * 0.72) / fig_h,
                     s=f"({chr(97 + i)}) {name}", ha="center", va="baseline",
                     fontsize=args.caption_size)

    ax = fig.add_axes(rect((fig_w - lw) / 2, fig_h - leg_h + 0.07, lw, lh))
    ax.imshow(legend, interpolation="none")
    ax.set_axis_off()

    cx_cols = [ylab_w + c * (pw + col_gap) + ax_cx * pw for c in (0, 1)]
    grid_cx = (sum(cx_cols) / 2) / fig_w
    cy_rows = [fig_h - leg_h - (r + 1) * ph - r * (cap_h + row_gap)
               + ax_cy * ph for r in (0, 1)]
    grid_cy = (sum(cy_rows) / 2) / fig_h
    fig.text(grid_cx, 0.012, "Test MSE", ha="center", va="bottom",
             fontsize=args.label_size)
    fig.text(0.010, grid_cy, "Test regret (%)", ha="left", va="center",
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
