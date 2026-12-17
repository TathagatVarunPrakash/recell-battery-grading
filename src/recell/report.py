"""Charts (matplotlib PNGs) and the HTML demo report."""

from __future__ import annotations

import html
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .grading import GRADE_DESCRIPTIONS

plt.rcParams.update({
    "figure.dpi": 130,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})

_GRADE_COLOURS = {"A": "#1b7f4d", "B": "#2e6fb7", "C": "#d98a15",
                  "Recycle": "#b03030"}


def chart_predicted_vs_actual(test_frame: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.errorbar(test_frame["soh_pct"], test_frame["predicted_soh"],
                yerr=[test_frame["predicted_soh"] - test_frame["interval_lo"],
                      test_frame["interval_hi"] - test_frame["predicted_soh"]],
                fmt="none", ecolor="#c9d4e0", elinewidth=0.5, alpha=0.6,
                zorder=1)
    ax.scatter(test_frame["soh_pct"], test_frame["predicted_soh"], s=7,
               color="#2e6fb7", alpha=0.55, zorder=2, label="held-out test")
    lims = [40, 100]
    ax.plot(lims, lims, color="#b03030", lw=1.2, label="perfect prediction")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("True SOH (%) - synthetic ground truth")
    ax.set_ylabel("Predicted SOH (%) with 90% interval")
    ax.set_title("Predicted vs true state of health (held-out test)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return path


def chart_feature_importance(importance: list[dict], path: Path) -> Path:
    top = importance[:10][::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.barh([d["feature"] for d in top],
            [d["mae_increase_pct_points"] for d in top], color="#2e6fb7")
    ax.set_xlabel("Test MAE increase when shuffled (SOH points)")
    ax.set_title("Permutation feature importance (selected model)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return path


def chart_soh_distribution(df: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for chem, colour in [("LFP", "#1b7f4d"), ("NMC", "#2e6fb7")]:
        subset = df[df["chemistry"] == chem]["soh_pct"]
        ax.hist(subset, bins=36, alpha=0.65, label=f"{chem} (n={len(subset)})",
                color=colour)
    for boundary in (80, 70, 60):
        ax.axvline(boundary, color="#555555", lw=1, ls="--")
    ax.set_xlabel("State of health (%) - synthetic fleet")
    ax.set_ylabel("Batteries")
    ax.set_title("SOH distribution by chemistry (dashed: grade boundaries)")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return path


def chart_fleet_grades(fleet_results: list[dict], path: Path) -> Path:
    labels = [r["battery_id"] for r in fleet_results]
    soh = [r["predicted_soh_pct"] for r in fleet_results]
    lo = [r["soh_interval_90_pct"][0] for r in fleet_results]
    hi = [r["soh_interval_90_pct"][1] for r in fleet_results]
    colours = [_GRADE_COLOURS[r["grade"]] for r in fleet_results]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    y = range(len(labels))
    ax.barh(list(y), soh, color=colours, alpha=0.85)
    ax.errorbar(soh, list(y),
                xerr=[[s - l for s, l in zip(soh, lo)],
                      [h - s for s, h in zip(soh, hi)]],
                fmt="none", ecolor="#333333", capsize=3, lw=1)
    for boundary in (80, 70, 60):
        ax.axvline(boundary, color="#555555", lw=1, ls="--")
    ax.set_yticks(list(y)); ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(35, 105)
    ax.set_xlabel("Predicted SOH (%) with 90% interval; bar colour = grade")
    ax.set_title("Demo fleet grading (synthetic batteries)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return path


def write_html_report(path: Path, metrics: dict, fleet_results: list[dict],
                      chart_files: dict[str, str]) -> Path:
    """Self-contained HTML report; charts referenced as sibling PNG files."""
    model_rows = ""
    for name, m in metrics["models"].items():
        cv, test = m["cv_5fold_on_train"], m["held_out_test"]
        selected = " (selected)" if name == metrics["selected_model"] else ""
        model_rows += (
            f"<tr><td>{html.escape(name)}{selected}</td>"
            f"<td>{cv['mae_pct_points']}</td><td>{cv['r2']}</td>"
            f"<td>{test['mae_pct_points']}</td>"
            f"<td>{test['rmse_pct_points']}</td><td>{test['r2']}</td></tr>")

    fleet_rows = ""
    for r in fleet_results:
        flags = []
        if r["safety_override"]:
            flags.append("SAFETY OVERRIDE: " + "; ".join(r["safety_reasons"]))
        if r["send_for_lab_test"]:
            flags.append("Send for lab test: " + (r["lab_test_reason"] or ""))
        factors = ", ".join(
            f"{f['feature']} ({f['effect_pct_points']:+.1f})"
            for f in r["top_factors"])
        fleet_rows += (
            f"<tr><td>{html.escape(r['battery_id'])}</td>"
            f"<td>{r['battery']['chemistry']}</td>"
            f"<td>{r['predicted_soh_pct']}</td>"
            f"<td>[{r['soh_interval_90_pct'][0]}, "
            f"{r['soh_interval_90_pct'][1]}]</td>"
            f"<td><b>{r['grade']}</b></td>"
            f"<td>{r['rul_cycles']} cycles (~{r['rul_years']} yr)</td>"
            f"<td>{html.escape(factors)}</td>"
            f"<td>{html.escape('; '.join(flags))}</td></tr>")

    grade_legend = "".join(
        f"<li><b>{g}</b>: {html.escape(desc.split(' - ', 1)[1])}</li>"
        for g, desc in GRADE_DESCRIPTIONS.items())

    interval = metrics["interval"]
    document = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>ReCell - retired EV battery grading report</title>
<style>
 body {{ font-family: -apple-system, 'Segoe UI', Roboto, sans-serif;
        margin: 2rem auto; max-width: 980px; padding: 0 1rem; color: #1c2733;
        line-height: 1.5; }}
 table {{ border-collapse: collapse; width: 100%; margin: 1rem 0;
          font-size: 0.92rem; }}
 th, td {{ border: 1px solid #d5dde6; padding: 0.45rem 0.6rem;
           text-align: left; vertical-align: top; }}
 th {{ background: #eef3f8; }}
 .warn {{ background: #fdf3e3; border: 1px solid #e5c07b; padding: 0.8rem 1rem;
          border-radius: 6px; }}
 img {{ max-width: 100%; margin: 0.6rem 0; }}
</style></head><body>
<h1>ReCell - grading retired EV batteries for second life</h1>
<p class="warn"><b>Synthetic data.</b> Every battery in this report was
simulated by the physics-informed generator in <code>src/recell/data.py</code>.
Metrics show the pipeline works and how the models compare; they are
<b>not</b> accuracy claims on real batteries and this tool is not a safety
certification.</p>

<h2>Model comparison</h2>
<p>{metrics['n_batteries']} synthetic batteries, {metrics['n_train']} train /
{metrics['n_test']} held-out test, 5-fold CV on the training set.
MAE/RMSE in SOH percentage points.</p>
<table><tr><th>Model</th><th>CV MAE</th><th>CV R2</th><th>Test MAE</th>
<th>Test RMSE</th><th>Test R2</th></tr>{model_rows}</table>
<p>90% prediction interval: held-out coverage
<b>{interval['held_out_test_coverage']:.1%}</b>, mean width
{interval['mean_width_pct_points']} percentage points.
{html.escape(interval['method'])}.</p>
<img src="{chart_files['predicted_vs_actual']}"
     alt="Predicted vs true SOH">
<img src="{chart_files['feature_importance']}"
     alt="Permutation feature importance">
<img src="{chart_files['soh_distribution']}"
     alt="SOH distribution by chemistry">

<h2>Demo fleet grades</h2>
<ul>{grade_legend}</ul>
<p>Safety overrides (swelling, high self-discharge, extreme resistance growth
or cell imbalance) force <b>Recycle</b> regardless of predicted SOH. When the
90% interval crosses a grade boundary the battery is flagged
<b>send for lab test</b> instead of trusting the grade.</p>
<img src="{chart_files['fleet_grades']}" alt="Demo fleet grades">
<table><tr><th>Battery</th><th>Chemistry</th><th>Pred. SOH %</th>
<th>90% interval</th><th>Grade</th><th>Remaining life</th>
<th>Top factors (effect on SOH, points)</th><th>Flags</th></tr>
{fleet_rows}</table>
<p>Remaining life assumes gentle stationary duty (~0.3C, 25 C, 70% depth of
discharge, ~250 cycles/year) down to 60% SOH; see
<code>src/recell/grading.py</code> for the exact method.</p>
</body></html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document)
    return path
