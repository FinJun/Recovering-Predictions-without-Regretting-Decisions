import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

_CELL = re.compile(r"(sp|ks)_cpr_(.+?)_d(\d+)_seed(\d+)\.csv$")

ORDER = ["mse", "spo", "pfyl", "dbb", "lava", "projection"]
LABEL = {"mse": "MSE", "spo": "SPO+", "pfyl": "PFYL", "dbb": "DBB",
         "lava": "LAVA", "projection": "PEAR"}
TASK = {"sp": "Shortest Path", "ks": "Knapsack"}

PREAMBLE = r"""\definecolor{cprrow}{HTML}{E5E5E5}
\definecolor{sdgray}{gray}{0.45}"""

HEADER = r"""\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\caption{@CAPTION@}
\label{tab:indist}
\begin{tabular}{clcccccccc}
\toprule
& & \multicolumn{2}{c}{\footnotesize Deg 2} & \multicolumn{2}{c}{\footnotesize Deg 4} & \multicolumn{2}{c}{\footnotesize Deg 6} & \multicolumn{2}{c}{\footnotesize Deg 8} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}
\footnotesize Task & \footnotesize Method & \footnotesize Regret(\%) & \footnotesize MSE & \footnotesize Regret(\%) & \footnotesize MSE & \footnotesize Regret(\%) & \footnotesize MSE & \footnotesize Regret(\%) & \footnotesize MSE \\
\midrule"""

CAPTION = (r"Synthetic benchmarks. Normalized regret (\%, $\downarrow$) and test "
           r"MSE ($\downarrow$), mean $\pm$ std over 5 seeds. Each "
           r"decision-focused base is followed by the same model after CPR "
           r"(\colorbox{cprrow}{shaded}). The MSE model is reported as trained "
           r"and defines the accuracy reference.")


def load(results_dir):
    rows = []
    for f in glob.glob(os.path.join(results_dir, "*_cpr_*_d*_seed*.csv")):
        m = _CELL.match(os.path.basename(f))
        if not m:
            continue
        d = pd.read_csv(f).iloc[[0]].copy()
        d["prob"], d["base"] = m.group(1), m.group(2)
        d["deg"], d["seed"] = int(m.group(3)), int(m.group(4))
        rows.append(d)
    if not rows:
        raise SystemExit(f"no CPR artifacts under {results_dir}")
    return pd.concat(rows, ignore_index=True)


def num(mean, std, prec):
    return (f"{mean:.{prec}f}{{\\color{{sdgray}}\\,$\\pm$\\,{std:.{prec}f}}}")


def cells(df, prob, base, after, regret_prec, mse_prec):
    out = []
    for deg in (2, 4, 6, 8):
        g = df[(df.prob == prob) & (df.base == base) & (df.deg == deg)]
        if g.empty:
            out += ["--", "--"]
            continue
        r = g["regret" if after else "regret_before"] * 100
        m = g["mse" if after else "mse_before"]
        out.append(num(r.mean(), r.std(), regret_prec))
        out.append(num(m.mean(), m.std(), mse_prec))
    return out


def emit(df, args):
    lines = [PREAMBLE, "", HEADER.replace("@CAPTION@", CAPTION)]
    for pi, prob in enumerate(("sp", "ks")):
        bases = [b for b in ORDER
                 if not df[(df.prob == prob) & (df.base == b)].empty]
        n_rows = 1 + 2 * (len(bases) - 1) if "mse" in bases else 2 * len(bases)
        first = True
        for base in bases:
            lead = (f"\\multirow{{{n_rows}}}{{*}}{{\\footnotesize {TASK[prob]}}}"
                    if first else "")
            if base == "mse":
                c = cells(df, prob, base, False, args.regret_prec, args.mse_prec)
                lines.append(f"{lead} & {LABEL[base]} & " + " & ".join(c) + r" \\")
                lines.append(r"\addlinespace[2pt]")
            else:
                c = cells(df, prob, base, False, args.regret_prec, args.mse_prec)
                lines.append(f"{lead} & {LABEL[base]} & " + " & ".join(c) + r" \\")
                c = cells(df, prob, base, True, args.regret_prec, args.mse_prec)
                shaded = " & ".join(r"\cellcolor{cprrow}" + x for x in c)
                lines.append(
                    r" & \cellcolor{cprrow}\hspace{0.7em}\textit{+ CPR} & "
                    + shaded + r" \\")
            first = False
        lines.append(r"\midrule" if pi == 0 else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="results/lp")
    p.add_argument("--regret-prec", type=int, default=3)
    p.add_argument("--mse-prec", type=int, default=3)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    df = load(args.results_dir)
    counts = df.groupby(["prob", "base", "deg"]).size()
    if (counts != 5).any():
        bad = counts[counts != 5]
        print("% WARNING: cells without exactly 5 seeds:")
        for k, v in bad.items():
            print(f"%   {k} -> {v}")
    tex = emit(df, args)
    if args.out:
        with open(args.out, "w") as f:
            f.write(tex + "\n")
        print(f"wrote {args.out}")
    else:
        print(tex)


if __name__ == "__main__":
    main()
