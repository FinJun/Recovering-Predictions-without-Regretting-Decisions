# Recovering Predictions without Regretting Decisions: A Cone-constrained Prediction Recovery for Decision-Focused Learning

Official implementation of CPR (Cone-constrained Prediction Recovery), from the
AAAI-27 paper
[*Recovering Predictions without Regretting Decisions: A Cone-constrained Prediction Recovery for Decision-Focused Learning*](https://arxiv.org/abs/2612.10859)
by Junhyeong Lee, Sangjin Jin, and Yongjae Lee.

## Setup

```bash
conda create -n pyepo python=3.10 && conda activate pyepo
pip install -r requirements.txt
cd pkg && pip install -e . && cd ..
```

Requires Gurobi with a valid license.

## Running the experiments

Two experiments, one script each. They are independent and can run in either
order.

```bash
STAGES=check bash scripts/reproduce_lp.sh   # deps, Gurobi, tests

bash scripts/reproduce_lp.sh                # shortest path + knapsack
bash scripts/reproduce_energy.sh            # SEMO energy scheduling
bash scripts/reproduce.sh                   # both, in sequence
```

| script | stages |
|---|---|
| `reproduce_lp.sh` | `check baselines indist shift hybrid figures` |
| `reproduce_energy.sh` | `check main shift alternatives figures` |

`baselines` and `main` train the base models, and energy `main` also applies
CPR to them. `indist` and `shift` apply CPR, `hybrid` and `alternatives` train
the hybrid-objective comparisons, and `figures` draws the tables and figures.
Most stages skip runs whose output already exists, so an interrupted run can be
restarted; `check`, `figures`, and the energy `shift` stage always rerun.
Stages and sweep settings are selectable:

```bash
STAGES="check figures" bash scripts/reproduce_lp.sh    # redraw only
SEEDS=0 DEGREES=8 bash scripts/reproduce_lp.sh         # one seed, one degree
EXPERIMENTS=lp bash scripts/reproduce.sh
```

Logs go to `logs/lp/` and `logs/energy/`, one file per stage, and each run ends
with a pass/fail summary. The full LP sweep takes tens of hours — `baselines`
alone trains 240 models — and Gurobi saturates all cores, so stages run one at
a time.

## What produces each paper result

| paper | script |
|---|---|
| Table 1 (synthetic) | `run_lp.sh`, `run_cpr.sh`, `analyze/latex_tables.py` |
| Table 2 (energy) | `run_energy_paper_main.sh`, `analyze/collect_energy_paper_results.py` |
| Figure 1 (gradient alignment) | `plot_gradient_interference.py`; its input measurements are not included |
| Figure 3 (hybrid objectives) | `run_combined_sweep.sh`, `run_gradient_surgery_sweep.sh`, `run_energy_paper_alternatives.sh`, `plot_alternatives.py`, `compose_alternatives_grid.py` |
| Figure 4 (downstream shift) | `run_cpr_shift.sh`, `run_energy_paper_shift.sh`, `plot_shift_bars.py`, `compose_shift_grid.py` |

Figure 2 is a drawn schematic with no generating code.

Single cells can be run directly, for example:

```bash
python -m experiments.lp.run --prob sp --method spo --deg 8 --seed 0
python -m experiments.lp.run_cpr --prob sp --base_method spo --deg 8 --seed 0
```

CPR is post-hoc: `run_cpr` recovers a base model that `run` has already trained
for the same problem, method, degree, and seed.

Knapsack is binary, so its cone is built on the LP relaxation while regret is
evaluated on the binary model — hence the knapsack CPR runs in `indist` and
`hybrid` disable backtracking (`NO_BACKTRACK=1`, `--no_backtrack`).

## Data

The SEMO price data and load configurations ship under
`third_party/ltr-predopt/`, pinned to upstream commit `688bdb5` (recorded in
`third_party/ltr-predopt/COMMIT`). The energy training runs check the files'
SHA-256 before they start, so the energy experiments need no extra checkout.

## Citation

```bibtex
@inproceedings{lee2027recovering,
  title     = {Recovering Predictions without Regretting Decisions: A Cone-constrained Prediction Recovery for Decision-Focused Learning},
  author    = {Lee, Junhyeong and Jin, Sangjin and Lee, Yongjae},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT, see [`LICENSE`](LICENSE). `pkg/pyepo/` is a modified PyEPO fork (MIT) and
`third_party/ltr-predopt/` is redistributed under Apache-2.0; attributions and
license texts for both are in [`NOTICE`](NOTICE).
