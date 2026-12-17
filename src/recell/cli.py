"""Command-line interface.

    python -m recell.cli train   [--n 6000] [--seed 42] [--out results]
    python -m recell.cli predict --input examples/battery.json
                                 [--model results/model.pkl]
    python -m recell.cli demo    [--n 6000] [--seed 42] [--out results]
    python -m recell.cli generate [--n 200] [--seed 7] --out data/sample.csv

All training data is synthetic (see data.py). ``predict`` trains a default
seeded model first if no saved model exists yet.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .data import FEATURE_COLUMNS, generate_dataset
from .grading import safety_violations
from .model import ReCellModel, public_metrics, train_and_evaluate, write_metrics
from . import report as report_mod

DEFAULT_MODEL = Path("results/model.pkl")


def _train(n: int, seed: int, out: Path) -> tuple[ReCellModel, dict, pd.DataFrame]:
    df = generate_dataset(n=n, seed=seed)
    model, metrics = train_and_evaluate(df, seed=seed)
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "model.pkl")
    write_metrics(metrics, out / "metrics.json")
    return model, metrics, df


def _print_metrics(metrics: dict) -> None:
    print(f"Synthetic dataset: {metrics['n_batteries']} batteries "
          f"({metrics['n_train']} train / {metrics['n_test']} held-out test)")
    for name, m in metrics["models"].items():
        cv, test = m["cv_5fold_on_train"], m["held_out_test"]
        mark = "  <- selected" if name == metrics["selected_model"] else ""
        print(f"  {name:24s} CV MAE {cv['mae_pct_points']:.3f}  "
              f"test MAE {test['mae_pct_points']:.3f}  "
              f"test RMSE {test['rmse_pct_points']:.3f}  "
              f"test R2 {test['r2']:.4f}{mark}")
    iv = metrics["interval"]
    print(f"  90% interval: test coverage {iv['held_out_test_coverage']:.1%}, "
          f"mean width {iv['mean_width_pct_points']} SOH points")


def cmd_train(args) -> int:
    _, metrics, _ = _train(args.n, args.seed, Path(args.out))
    _print_metrics(metrics)
    print(f"Saved model to {Path(args.out) / 'model.pkl'} and metrics to "
          f"{Path(args.out) / 'metrics.json'}")
    return 0


def cmd_predict(args) -> int:
    model_path = Path(args.model)
    if model_path.exists():
        model = ReCellModel.load(model_path)
    else:
        print(f"No saved model at {model_path}; training a default seeded "
              f"model on synthetic data first...", file=sys.stderr)
        model, metrics, _ = _train(6000, 42, model_path.parent)
        _print_metrics(metrics)
    battery = json.loads(Path(args.input).read_text())
    try:
        result = model.grade_one(battery)
    except ValueError as exc:
        print(f"Invalid battery input: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


def _demo_fleet(model: ReCellModel, seed: int) -> list[dict]:
    """Grade a small, varied synthetic fleet (includes safety cases)."""
    fleet = generate_dataset(n=600, seed=seed + 1000)
    # Realistic grading intake: packs presented for second-life assessment,
    # not brand-new or destroyed ones. Pick a spread across that SOH range,
    # then force-include safety-critical examples so overrides are visible.
    fleet = fleet[fleet["soh_pct"].between(52, 93)].sort_values("soh_pct")
    # Spread picks are safety-clean so the A/B/C grades show; two deliberate
    # safety cases are added so the override path shows too.
    clean = fleet[[not safety_violations(row) for _, row in
                   fleet[FEATURE_COLUMNS].iterrows()]]
    picks = clean.iloc[:: max(1, len(clean) // 9)].head(9)
    risky = fleet[fleet["swelling_flag"] == 1].head(1)
    high_self_discharge = fleet.sort_values(
        "self_discharge_pct_per_month", ascending=False).head(1)
    # One deliberate Grade-C-range pack so every grade appears in the report.
    grade_c = clean.iloc[[int((clean["soh_pct"] - 65).abs().to_numpy().argmin())]] \
        if len(clean) else clean.head(0)
    chosen = pd.concat([picks, grade_c, risky, high_self_discharge]) \
        .drop_duplicates(subset="battery_id").head(12)
    results = []
    for _, row in chosen.iterrows():
        result = model.grade_one(row[FEATURE_COLUMNS].to_dict())
        result["battery_id"] = row["battery_id"]
        result["true_soh_pct_synthetic"] = float(row["soh_pct"])
        results.append(result)
    results.sort(key=lambda r: r["predicted_soh_pct"], reverse=True)
    return results


def cmd_demo(args) -> int:
    out = Path(args.out)
    model, metrics, df = _train(args.n, args.seed, out)
    _print_metrics(metrics)

    fleet_results = _demo_fleet(model, args.seed)
    chart_files = {
        "predicted_vs_actual": "predicted_vs_actual.png",
        "feature_importance": "feature_importance.png",
        "soh_distribution": "soh_distribution.png",
        "fleet_grades": "fleet_grades.png",
    }
    report_mod.chart_predicted_vs_actual(
        metrics["_test_frame"], out / chart_files["predicted_vs_actual"])
    report_mod.chart_feature_importance(
        metrics["permutation_importance"],
        out / chart_files["feature_importance"])
    report_mod.chart_soh_distribution(
        df, out / chart_files["soh_distribution"])
    report_mod.chart_fleet_grades(
        fleet_results, out / chart_files["fleet_grades"])
    report_path = report_mod.write_html_report(
        out / "report.html", public_metrics(metrics), fleet_results,
        chart_files)

    print("\nDemo fleet (synthetic):")
    for r in fleet_results:
        flags = ""
        if r["safety_override"]:
            flags += " [SAFETY OVERRIDE]"
        if r["send_for_lab_test"]:
            flags += " [send for lab test]"
        print(f"  {r['battery_id']}  {r['battery']['chemistry']}  "
              f"SOH {r['predicted_soh_pct']:.1f}% "
              f"[{r['soh_interval_90_pct'][0]:.1f}, "
              f"{r['soh_interval_90_pct'][1]:.1f}]  grade {r['grade']}  "
              f"RUL {r['rul_cycles']} cycles{flags}")
    print(f"\nReport: {report_path}  Charts + metrics in {out}/")
    return 0


def cmd_generate(args) -> int:
    df = generate_dataset(n=args.n, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} synthetic batteries to {out} "
          f"(SOH mean {df['soh_pct'].mean():.1f}%, "
          f"range {df['soh_pct'].min():.1f}-{df['soh_pct'].max():.1f}%)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="recell",
        description="ReCell: grade retired EV batteries for second life "
                    "(synthetic-data prototype).")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="train + evaluate, save model/metrics")
    p.add_argument("--n", type=int, default=6000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="grade one battery from a JSON file")
    p.add_argument("--input", required=True)
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("demo", help="train, grade a demo fleet, HTML report")
    p.add_argument("--n", type=int, default=6000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("generate", help="write a synthetic dataset CSV")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="data/sample_batteries.csv")
    p.set_defaults(func=cmd_generate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
