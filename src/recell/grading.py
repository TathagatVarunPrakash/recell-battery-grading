"""Second-life grading rules: RUL estimate, grades and safety overrides.

The grade is a *decision*, not just a regression output. A battery can have a
decent predicted state of health and still be unsafe to redeploy, so hard
safety overrides are checked first and always win over the SOH-based grade.
"""

from __future__ import annotations

# --- safety override thresholds ---------------------------------------------
# Any one of these sends the battery straight to recycling, whatever the
# model predicts. Thresholds are conservative engineering choices for this
# synthetic prototype, not a safety certification (see README model card).
SAFETY_LIMITS = {
    "swelling_flag": 1,                      # any visible swelling
    "self_discharge_pct_per_month": 8.0,     # damaged / shorting cell
    "internal_resistance_growth_pct": 160.0,  # severe impedance rise -> heat
    "cell_imbalance_mv": 120.0,              # weak cell will be over-stressed
}

# --- remaining-useful-life assumptions ---------------------------------------
# Second-life duty: gentle stationary storage, ~0.3C, ~25 C, 70% DoD,
# about 250 equivalent full cycles per year. Degradation per 1000 cycles
# under that duty, by chemistry, with an accelerated "knee" once SOH falls
# below 70%. RUL is cycles until SOH reaches the 60% end-of-second-life line.
_RUL_RATE_PER_1000 = {"LFP": 4.5, "NMC": 7.0}   # % SOH lost per 1000 cycles
_RUL_CALENDAR_PER_YEAR = {"LFP": 1.2, "NMC": 1.8}  # % SOH lost per year
_RUL_END_SOH = 60.0
_CYCLES_PER_YEAR = 250

GRADE_DESCRIPTIONS = {
    "A": "Grade A - solar / home storage (full second-life duty)",
    "B": "Grade B - low-load backup (UPS, lighting, telecom)",
    "C": "Grade C - limited use only, monitored, low C-rate",
    "Recycle": "Recycle - not suitable for second life",
}

# SOH grade boundaries, also used for the "send for lab test" check.
GRADE_BOUNDARIES_SOH = (80.0, 70.0, 60.0)


def estimate_rul(soh_pct: float, chemistry: str) -> dict:
    """Estimate remaining useful life under the stated second-life duty.

    Derived from predicted SOH plus a chemistry-specific degradation rate
    (with knee acceleration below 70% SOH). This is a documented engineering
    estimate, not a learned model: the synthetic data has no observed
    end-of-life trajectories to learn RUL from directly.
    """
    if soh_pct <= _RUL_END_SOH:
        return {"rul_cycles": 0, "rul_years": 0.0}
    # Annual SOH loss = cycle ageing at the assumed duty + calendar ageing.
    # The calendar term stops a lightly-cycled pack claiming a 20-year life.
    annual_loss = (_RUL_RATE_PER_1000[chemistry] * _CYCLES_PER_YEAR / 1000.0
                   + _RUL_CALENDAR_PER_YEAR[chemistry])
    knee_multiplier = 1.0 + max(0.0, 70.0 - soh_pct) * 0.04
    years = (soh_pct - _RUL_END_SOH) / (annual_loss * knee_multiplier)
    return {
        "rul_cycles": int(round(years * _CYCLES_PER_YEAR)),
        "rul_years": round(years, 1),
    }


def safety_violations(battery: dict) -> list[str]:
    """Return human-readable safety-override reasons (empty = passes)."""
    reasons = []
    if int(battery.get("swelling_flag", 0)) >= SAFETY_LIMITS["swelling_flag"]:
        reasons.append("swelling detected")
    if battery["self_discharge_pct_per_month"] > \
            SAFETY_LIMITS["self_discharge_pct_per_month"]:
        reasons.append(
            f"self-discharge {battery['self_discharge_pct_per_month']:.1f}%/month "
            f"exceeds {SAFETY_LIMITS['self_discharge_pct_per_month']:.0f}%/month limit")
    if battery["internal_resistance_growth_pct"] > \
            SAFETY_LIMITS["internal_resistance_growth_pct"]:
        reasons.append(
            f"internal-resistance growth {battery['internal_resistance_growth_pct']:.0f}% "
            f"exceeds {SAFETY_LIMITS['internal_resistance_growth_pct']:.0f}% limit")
    if battery["cell_imbalance_mv"] > SAFETY_LIMITS["cell_imbalance_mv"]:
        reasons.append(
            f"cell imbalance {battery['cell_imbalance_mv']:.0f} mV "
            f"exceeds {SAFETY_LIMITS['cell_imbalance_mv']:.0f} mV limit")
    return reasons


def grade_battery(battery: dict, soh_pct: float,
                  soh_interval: tuple[float, float] | None = None) -> dict:
    """Assign a second-life grade from predicted SOH (+ RUL + safety).

    Grade rules (after safety overrides):
      A: SOH >= 80 and RUL >= 800 cycles
      B: SOH >= 70 and RUL >= 400 cycles
      C: SOH >= 60
      Recycle: otherwise

    If a prediction interval is supplied and it crosses a grade boundary,
    ``send_for_lab_test`` is set: the model is not confident enough to grade
    this battery without a real capacity test.
    """
    rul = estimate_rul(soh_pct, battery["chemistry"])
    violations = safety_violations(battery)

    if violations:
        grade = "Recycle"
    elif soh_pct >= 80 and rul["rul_cycles"] >= 800:
        grade = "A"
    elif soh_pct >= 70 and rul["rul_cycles"] >= 400:
        grade = "B"
    elif soh_pct >= 60:
        grade = "C"
    else:
        grade = "Recycle"

    send_for_lab_test = False
    lab_test_reason = None
    if soh_interval is not None and not violations:
        lo, hi = soh_interval
        crossed = [b for b in GRADE_BOUNDARIES_SOH if lo < b <= hi]
        if crossed:
            send_for_lab_test = True
            lab_test_reason = (
                f"prediction interval [{lo:.1f}, {hi:.1f}]% crosses the "
                f"{crossed[0]:.0f}% grade boundary")

    return {
        "grade": grade,
        "grade_description": GRADE_DESCRIPTIONS[grade],
        "rul_cycles": rul["rul_cycles"],
        "rul_years": rul["rul_years"],
        "safety_override": bool(violations),
        "safety_reasons": violations,
        "send_for_lab_test": send_for_lab_test,
        "lab_test_reason": lab_test_reason,
    }
