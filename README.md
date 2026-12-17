# ReCell — ML grading of retired EV batteries for second life

An electric-vehicle battery is usually retired from the car at around
70–80% of its original capacity. That is far from useless: the same pack can
run for years more as solar storage, home backup or telecom backup. The
problem is trust. Without a cheap, reliable way to grade a retired pack,
it is either scrapped early — wasting lithium, nickel and cobalt that were
mined at real environmental cost — or reused without knowing its condition,
which is a fire risk. India is at the start of this wave: EV sales are
growing fast, packs will retire in large numbers over the next decade, and
there is still no standard, low-cost grading step between "removed from car"
and "second life or recycling".

ReCell is a prototype of that grading step. Given a battery's chemistry,
usage history and a handful of diagnostic measurements, it predicts:

- **State of health (SOH, %)** — remaining capacity vs. new, with a 90%
  prediction interval;
- **Remaining useful life** — cycles/years to 60% SOH under a stated gentle
  second-life duty;
- **A second-life grade** — A (solar/home storage), B (low-load backup),
  C (limited, monitored use) or Recycle — with **hard safety overrides**
  that force Recycle regardless of predicted SOH, and a **"send for lab
  test"** flag when the prediction interval crosses a grade boundary;
- **Top factors** behind each individual prediction, so a human grader can
  sanity-check the result.

> **Synthetic data.** There is no public dataset of graded retired Indian EV
> packs, so this project trains on a documented, physics-informed synthetic
> generator (see below). The metrics in this README measure how well the
> pipeline learns that simulated world — they are **not** accuracy claims on
> real batteries, and ReCell is **not** a safety certification. The model
> card at the bottom spells out the limits.

## Approach

### 1. Physics-informed synthetic data (`src/recell/data.py`)

Each of the 6,000 simulated batteries gets a usage history (chemistry
LFP/NMC, age, equivalent full cycles, thermal exposure, C-rate, depth of
discharge, mean SOC, fast-charge fraction), then a latent degradation model
converts history into capacity loss:

- **Calendar ageing** ∝ `k_cal · √age` (SEI growth is diffusion-limited);
- **Cycle ageing** ∝ `k_cyc · (EFC/1000)^0.85`, with a **knee term** that
  accelerates loss past a chemistry-specific cycle count;
- **Arrhenius temperature acceleration** `exp(Ea/R · (1/T_ref − 1/T))`,
  Ea = 24 kJ/mol, T_ref = 25 °C, plus stress multipliers for depth of
  discharge, C-rate, fast charging, high mean SOC, and a hot-and-stored-full
  interaction;
- a **hidden per-cell quality factor** (lognormal) that is never exposed as
  a feature — real graders cannot observe manufacturing quality directly.

Diagnostic features a grading lab could actually measure (internal-resistance
growth, dQ/dV peak shift, charge-curve slope change, self-discharge, cell
imbalance, swelling) are generated as *noisy consequences* of the same latent
degradation. **Leakage avoidance:** no feature is an algebraic function of
SOH; the diagnostics correlate with SOH the way real measurements do, but
cannot be inverted to recover it, and the hidden quality factor plus target
noise put a floor under achievable error. A unit test asserts no feature is
near-perfectly correlated with the target.

### 2. Models (`src/recell/model.py`)

Three scikit-learn pipelines are compared on identical splits (80/20
train/test, stratified by chemistry; 5-fold cross-validation on the training
set; test set touched only for final metrics):

| Model | CV MAE | CV R² | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|---|
| Ridge (baseline) | 3.246 | 0.9016 | 3.266 | 4.220 | 0.9082 |
| Random Forest | 2.874 | 0.9223 | 2.761 | 3.621 | 0.9325 |
| **HistGradientBoosting (selected)** | **2.776** | **0.9278** | **2.791** | **3.587** | **0.9337** |

MAE/RMSE are in SOH percentage points, from the seeded run
(`demo --n 6000 --seed 42`); full numbers in `results/metrics.json`.
Selection is by cross-validated MAE on the training set — the test set is
never used to choose the model, so its scores stay an honest held-out
estimate. Gradient boosting cuts test MAE by about 15% vs. the linear
baseline; the remaining error is largely the hidden per-cell quality factor
and target noise that no feature can observe.

**Uncertainty:** 10th/90th-percentile quantile gradient-boosting models give
a raw interval, widened by a conformalised-quantile correction computed from
out-of-fold training residuals, targeting 90% coverage. On the held-out test
set the interval covered **91.2%** of true SOH values with a mean width of
**11.4 percentage points** (`results/metrics.json`).

**Explainability:** permutation importance on the held-out set (global), and
per-battery median-replacement perturbation — each feature is swapped for the
typical value for that chemistry and the change in predicted SOH is measured
(local, honest, not a SHAP value).

### 3. Grading (`src/recell/grading.py`)

Safety first — any of these forces **Recycle**, whatever the model says:

| Override | Threshold |
|---|---|
| Swelling detected | any |
| Self-discharge | > 8 %/month |
| Internal-resistance growth | > 160 % |
| Cell imbalance | > 120 mV |

Otherwise, from predicted SOH and remaining life:

| Grade | Rule | Intended use |
|---|---|---|
| A | SOH ≥ 80% and RUL ≥ 800 cycles | Solar / home storage |
| B | SOH ≥ 70% and RUL ≥ 400 cycles | Low-load backup (UPS, telecom) |
| C | SOH ≥ 60% | Limited, monitored, low C-rate |
| Recycle | below that, or any safety override | Materials recovery |

**Remaining useful life** is derived, not learned (the synthetic data has no
observed end-of-life trajectories): cycles to 60% SOH under gentle stationary
duty (~0.3C, 25 °C, 70% depth of discharge, ~250 cycles/year), using a
chemistry-specific degradation rate (LFP 4.5, NMC 7.0 SOH points per
1,000 cycles) plus calendar ageing (LFP 1.2, NMC 1.8 points/year, so a
lightly-cycled pack cannot claim a 20-year life), with knee acceleration
below 70% SOH.

If the 90% interval crosses a grade boundary (80/70/60%), the battery is
flagged **send for lab test** — the model declines to grade it confidently
without a real capacity test. That flag is the point of the interval: a
grader that knows when it doesn't know.

## Features

| Feature | Unit | What it captures |
|---|---|---|
| `chemistry` | LFP / NMC | Cathode chemistry; LFP ages slower |
| `age_years` | years | Calendar ageing time |
| `equivalent_full_cycles` | cycles | Cumulative charge throughput |
| `mean_temp_c` / `max_temp_c` | °C | Thermal exposure (Arrhenius driver) |
| `avg_c_rate` | C | Typical charge/discharge rate |
| `depth_of_discharge` | 0–1 | How deeply it was cycled |
| `mean_soc` | 0–1 | Typical state-of-charge window centre |
| `fast_charge_fraction` | 0–1 | Share of fast-charging sessions |
| `nominal_capacity_kwh` | kWh | Pack size when new |
| `internal_resistance_growth_pct` | % | Diagnostic: impedance rise vs. new |
| `dqdv_peak_shift_mv` | mV | Diagnostic: incremental-capacity peak shift |
| `charge_curve_slope_change_pct` | % | Diagnostic: charge-curve shape change |
| `self_discharge_pct_per_month` | %/month | Diagnostic: leakage / damaged cell |
| `cell_imbalance_mv` | mV | Diagnostic: weakest-cell spread |
| `swelling_flag` | 0/1 | Diagnostic: visible swelling (safety) |
| `soh_pct` (target) | % | State of health |

## How to run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
export PYTHONPATH=src          # or: .venv/bin/pip install -e .

# Train, evaluate, grade a demo fleet, write results/report.html + charts
.venv/bin/python -m recell.cli demo

# Just train + evaluate (saves results/model.pkl, results/metrics.json)
.venv/bin/python -m recell.cli train

# Grade one battery (trains a default seeded model first if none saved)
.venv/bin/python -m recell.cli predict --input examples/battery.json

# Write a synthetic dataset CSV
.venv/bin/python -m recell.cli generate --n 200 --out data/sample_batteries.csv

# Tests
.venv/bin/python -m unittest discover -s tests -v
```

`demo` writes to `results/`: `report.html`, `metrics.json`, and PNG charts
(predicted vs. true SOH with intervals, permutation importance, SOH
distribution by chemistry, demo-fleet grades).

Example `predict` output (values from the seeded default model):

```json
{
  "predicted_soh_pct": 84.8,
  "soh_interval_90_pct": [78.9, 90.5],
  "grade": "A",
  "grade_description": "Grade A - solar / home storage (full second-life duty)",
  "rul_cycles": 2671,
  "rul_years": 10.7,
  "safety_override": false,
  "send_for_lab_test": true,
  "lab_test_reason": "prediction interval [78.9, 90.5]% crosses the 80% grade boundary",
  "top_factors": [
    {"feature": "cell_imbalance_mv", "value": 32.0, "typical_value": 45.0,
     "effect_pct_points": 4.76}
  ]
}
```

Note the honest tension in that example: grade A on the point estimate, but
flagged for a lab test because the interval straddles the A/B boundary.

## Project layout

```
src/recell/
  data.py      synthetic generator + input validation (leakage notes)
  model.py     model comparison, quantile intervals, explanations
  grading.py   RUL, grade rules, safety overrides, lab-test flag
  report.py    matplotlib charts + HTML report
  cli.py       train / predict / demo / generate
tests/test_recell.py
examples/battery.json
data/sample_batteries.csv   small synthetic sample (200 rows)
results/                    metrics.json, report.html, charts (model.pkl gitignored)
```

## Model card

- **Intended use:** demonstrating and benchmarking a second-life grading
  pipeline — SOH prediction with uncertainty, safety overrides, and a
  lab-test referral flag — and as a scaffold that real data can be dropped
  into.
- **Training data:** 100% synthetic, from the generator documented above.
  Degradation constants are in the range reported in the battery-ageing
  literature and tuned so the fleet spans the realistic retirement band, but
  no parameter was fitted to measured cells.
- **Limitations:** synthetic-data metrics do not transfer to real packs.
  Real grading must handle measurement error in the diagnostics themselves,
  pack-vs-cell differences, unknown history, and chemistries beyond LFP/NMC.
  Safety thresholds here are conservative engineering choices for a
  prototype, **not a safety certification** — a swollen or damaged pack
  needs physical inspection by qualified people, full stop.
- **What real data would replace:** the generator. The pipeline (features →
  model → interval → grade) is deliberately data-source agnostic; swapping
  `generate_dataset()` for measured rows with the same columns is the only
  change needed to retrain on reality.

## Future work

- **Real cycling data:** pretrain/validate the degradation features on public
  ageing datasets (NASA PCoE battery data, CALCE), then fine-tune on any
  obtainable retired-pack measurements; compare synthetic vs. real feature
  distributions before trusting transfer.
- **Sequence features:** use the full charge curve (not just slope/dQ/dV
  summaries) with a small 1-D CNN or functional features.
- **RUL as a learned target:** once run-to-failure trajectories exist, train
  RUL directly and compare with the derived estimate.
- **Cost-aware grading:** choose grade thresholds by expected value
  (second-life revenue vs. recycling value vs. failure cost), not round
  SOH numbers.
- **Calibration per chemistry** and drift monitoring as real graded packs
  accumulate outcomes.

## License

MIT — see `LICENSE`.
