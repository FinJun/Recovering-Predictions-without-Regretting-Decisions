import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd


REQUIRED = {
    "solver": ("solver_status", "solver_ok"),
    "residual": ("solver_prim_res", "solver_dual_res",
                 "solver_prim_limit", "solver_dual_limit"),
    "violation": ("cpr_final_max_violation",),
    "noop": ("mse_before", "mse"),
}


def _num(row, key):
    value = row[key]
    return np.nan if value is None else float(value)


def audit_dir(save_dir, expect=None):
    paths = sorted(p for p in glob.glob(os.path.join(save_dir, "*_cpr_*.csv"))
                   if "_cfg" not in os.path.basename(p))
    findings = {"missing": [], "schema": [], "solver": [], "residual": [],
                "violation": [], "noop": []}
    rows = []

    for path in paths:
        name = os.path.basename(path)
        try:
            frame = pd.read_csv(path)
            row = frame.iloc[-1]
        except Exception as exc:
            findings["missing"].append(f"{name}: unreadable ({exc})")
            continue

        absent = {check: [c for c in cols if c not in frame.columns]
                  for check, cols in REQUIRED.items()}
        for check, cols in absent.items():
            if cols:
                findings["schema"].append(
                    f"{name}: {check} check skipped, missing {', '.join(cols)}")

        status = str(row["solver_status"]) if "solver_status" in frame else "?"
        if not absent["solver"]:
            solver_ok = row["solver_ok"]
            if status.lower() != "solved" or solver_ok in (False, "False"):
                findings["solver"].append(
                    f"{name}: status={status!r} solver_ok={solver_ok}")

        if not absent["residual"]:
            prim = _num(row, "solver_prim_res")
            dual = _num(row, "solver_dual_res")
            prim_lim = _num(row, "solver_prim_limit")
            dual_lim = _num(row, "solver_dual_limit")
            if not all(np.isfinite(v) for v in (prim, dual, prim_lim, dual_lim)):
                findings["residual"].append(
                    f"{name}: non-finite residual record "
                    f"(prim={prim}/{prim_lim} dual={dual}/{dual_lim})")
            elif prim > prim_lim or dual > dual_lim:
                findings["residual"].append(
                    f"{name}: prim={prim:.3e}/{prim_lim:.3e} "
                    f"dual={dual:.3e}/{dual_lim:.3e}")

        if not absent["violation"]:
            viol = _num(row, "cpr_final_max_violation")
            if not np.isfinite(viol):
                findings["violation"].append(
                    f"{name}: no feasibility certificate recorded")
            elif viol != 0.0:
                findings["violation"].append(
                    f"{name}: final_max_violation={viol:.3e}")

        mse_b = _num(row, "mse_before") if "mse_before" in frame else np.nan
        mse_a = _num(row, "mse") if "mse" in frame else np.nan
        if not absent["noop"] and np.isfinite(mse_b) and np.isfinite(mse_a) \
                and mse_b == mse_a:
            findings["noop"].append(f"{name}: mse unchanged ({mse_a})")

        rows.append(dict(
            cell=name.replace(".csv", ""),
            base=row.get("base_method", "?"), deg=row.get("deg"),
            seed=row.get("seed"),
            regret_before=row.get("regret_before"), regret=row.get("regret"),
            mse_before=mse_b, mse=mse_a,
            pres_tr=row.get("preservation_train"),
            pres_te=row.get("preservation_test"),
            rounds=row.get("cpr_separation_rounds"),
            status=status))

    if expect:
        probs, bases, degrees, seeds = expect
        for prob in probs:
            for base in bases:
                for deg in degrees:
                    for seed in seeds:
                        stem = f"{prob}_cpr_{base}_d{deg}_seed{seed}"
                        if not os.path.exists(
                                os.path.join(save_dir, stem + ".csv")):
                            findings["missing"].append(stem)

    return findings, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Audit CPR sweep artifacts")
    ap.add_argument("save_dir")
    ap.add_argument("--expect-probs", nargs="*", default=None)
    ap.add_argument("--expect-bases", nargs="*", default=None)
    ap.add_argument("--expect-degrees", nargs="*", type=int, default=None)
    ap.add_argument("--expect-seeds", nargs="*", type=int, default=None)
    ap.add_argument("--show-table", action="store_true")
    args = ap.parse_args()

    expect = None
    if all(v is not None for v in (args.expect_probs, args.expect_bases,
                                   args.expect_degrees, args.expect_seeds)):
        expect = (args.expect_probs, args.expect_bases,
                  args.expect_degrees, args.expect_seeds)

    findings, table = audit_dir(args.save_dir, expect)

    print(f"=== CPR artifact audit: {args.save_dir} ===")
    print(f"  cells found: {len(table)}")
    total = sum(len(v) for v in findings.values())
    for key, items in findings.items():
        if not items:
            print(f"  {key:10s} OK")
            continue
        print(f"  {key:10s} {len(items)} issue(s)")
        for item in items[:20]:
            print(f"      - {item}")
        if len(items) > 20:
            print(f"      ... and {len(items) - 20} more")

    if args.show_table and len(table):
        pd.set_option("display.width", 220)
        pd.set_option("display.max_rows", 400)
        print()
        print(table.to_string(index=False))

    if total:
        print(f"\n=== {total} issue(s) found ===")
        return 1
    print("\n=== all checks passed ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
