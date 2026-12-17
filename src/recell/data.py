"""Physics-informed synthetic dataset generator for retired EV batteries.

SYNTHETIC DATA. Every row is simulated; nothing here is measured from a real
battery. The generator exists so the grading pipeline can be built, tested and
benchmarked end-to-end before real cycler / BMS data is available.

How a battery is simulated
--------------------------
1. Usage history is sampled (chemistry, age, equivalent full cycles, thermal
   exposure, C-rate, depth of discharge, mean SOC, fast-charge fraction).
2. A latent degradation model converts that history into capacity loss:
   - calendar ageing  ~ k_cal * sqrt(age)          (SEI growth is diffusion
     limited, hence the square-root-of-time law)
   - cycle ageing     ~ k_cyc * (EFC/1000)^0.85    (sub-linear early, then a
     "knee" term adds accelerated loss past a chemistry-specific cycle count)
   - temperature accelerates both via an Arrhenius factor
     exp(Ea/R * (1/T_ref - 1/T)), Ea = 24 kJ/mol, T_ref = 25 C
   - stress multipliers for depth of discharge, C-rate, fast charging and
     high mean SOC, plus a temperature x SOC interaction
   - a hidden per-cell quality factor (lognormal) multiplies total loss.
     It is deliberately NOT exposed as a feature: real graders cannot observe
     manufacturing quality directly, and hiding it keeps the task honest.
3. Diagnostic features a grader could actually measure (internal-resistance
   growth, dQ/dV peak shift, charge-curve slope change, self-discharge, cell
   imbalance, swelling) are generated from the latent degradation state plus
   substantial independent measurement noise.

Leakage avoidance
-----------------
No feature is an algebraic function of the target (SOH). The diagnostics are
noisy *consequences* of the same latent degradation that also determines SOH,
exactly as in a real grading lab: they correlate with SOH but cannot be
inverted to recover it. The hidden quality factor and the target noise put a
floor under the achievable error, so a model cannot memorise the formula.
``tests/test_recell.py`` checks that no column equals / trivially encodes SOH.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CHEMISTRIES = ("LFP", "NMC")

# Chemistry-specific degradation constants (percent capacity loss).
# LFP is more cycle- and calendar-tolerant than NMC; values are chosen to be
# in the range reported in the battery-ageing literature for EV duty, then
# tuned so the simulated fleet spans the realistic retirement band.
_PARAMS = {
    "LFP": dict(k_cal=2.2, k_cyc=6.8, knee_cycles=2600, k_knee=2.4,
                resistance_scale=3.6, dqdv_scale=1.7),
    "NMC": dict(k_cal=3.2, k_cyc=10.2, knee_cycles=1800, k_knee=3.8,
                resistance_scale=4.8, dqdv_scale=2.4),
}

_EA_OVER_R = 24_000 / 8.314  # activation energy / gas constant, kelvin
_T_REF_K = 298.15            # 25 C reference

FEATURE_COLUMNS = [
    "chemistry",
    "age_years",
    "equivalent_full_cycles",
    "mean_temp_c",
    "max_temp_c",
    "avg_c_rate",
    "depth_of_discharge",
    "mean_soc",
    "fast_charge_fraction",
    "nominal_capacity_kwh",
    "internal_resistance_growth_pct",
    "dqdv_peak_shift_mv",
    "charge_curve_slope_change_pct",
    "self_discharge_pct_per_month",
    "cell_imbalance_mv",
    "swelling_flag",
]

TARGET_COLUMN = "soh_pct"

# Plausible input ranges, used to validate user-supplied batteries.
FEATURE_RANGES = {
    "age_years": (0.0, 20.0),
    "equivalent_full_cycles": (0.0, 8000.0),
    "mean_temp_c": (-10.0, 60.0),
    "max_temp_c": (-10.0, 80.0),
    "avg_c_rate": (0.05, 4.0),
    "depth_of_discharge": (0.1, 1.0),
    "mean_soc": (0.05, 0.95),
    "fast_charge_fraction": (0.0, 1.0),
    "nominal_capacity_kwh": (5.0, 200.0),
    "internal_resistance_growth_pct": (0.0, 400.0),
    "dqdv_peak_shift_mv": (-50.0, 300.0),
    "charge_curve_slope_change_pct": (-80.0, 20.0),
    "self_discharge_pct_per_month": (0.0, 30.0),
    "cell_imbalance_mv": (0.0, 400.0),
    "swelling_flag": (0, 1),
}


def _arrhenius_factor(mean_temp_c: np.ndarray) -> np.ndarray:
    """Temperature acceleration relative to 25 C (Arrhenius law)."""
    t_kelvin = mean_temp_c + 273.15
    return np.exp(_EA_OVER_R * (1.0 / _T_REF_K - 1.0 / t_kelvin))


def generate_dataset(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Generate ``n`` synthetic retired EV batteries.

    Deterministic for a given ``seed``. Returns a DataFrame with
    ``FEATURE_COLUMNS`` plus the target ``soh_pct`` and a ``battery_id``.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)

    chemistry = rng.choice(CHEMISTRIES, size=n, p=[0.45, 0.55])
    is_lfp = chemistry == "LFP"

    # --- usage history -----------------------------------------------------
    age_years = np.clip(rng.normal(8.0, 2.6, n), 2.5, 13.0)
    # Cycles accumulate with age but with wide per-driver variation.
    cycles_per_year = rng.lognormal(mean=np.log(240), sigma=0.45, size=n)
    efc = np.clip(age_years * cycles_per_year, 150, 4200)
    mean_temp_c = np.clip(rng.normal(29, 5.5, n), 12, 44)  # hot-climate skew
    max_temp_c = np.clip(mean_temp_c + rng.uniform(6, 24, n), mean_temp_c, 68)
    avg_c_rate = np.clip(rng.lognormal(mean=np.log(0.55), sigma=0.5, size=n),
                         0.15, 2.2)
    depth_of_discharge = rng.uniform(0.4, 0.95, n)
    mean_soc = rng.uniform(0.35, 0.78, n)
    fast_charge_fraction = np.clip(rng.beta(1.6, 3.2, n), 0, 0.9)
    nominal_capacity_kwh = np.where(
        is_lfp, rng.uniform(24, 62, n), rng.uniform(30, 82, n))

    # --- latent degradation -------------------------------------------------
    k_cal = np.where(is_lfp, _PARAMS["LFP"]["k_cal"], _PARAMS["NMC"]["k_cal"])
    k_cyc = np.where(is_lfp, _PARAMS["LFP"]["k_cyc"], _PARAMS["NMC"]["k_cyc"])
    knee_cycles = np.where(is_lfp, _PARAMS["LFP"]["knee_cycles"],
                           _PARAMS["NMC"]["knee_cycles"])
    k_knee = np.where(is_lfp, _PARAMS["LFP"]["k_knee"], _PARAMS["NMC"]["k_knee"])

    arrhenius = _arrhenius_factor(mean_temp_c)
    soc_stress = 0.65 + 0.75 * mean_soc ** 2
    # Hot + stored-full interaction: extra calendar damage.
    hot_soc_interaction = 1.0 + 0.012 * np.maximum(mean_temp_c - 30, 0) \
        * np.maximum(mean_soc - 0.55, 0) * 10

    calendar_loss = k_cal * np.sqrt(age_years) * arrhenius * soc_stress \
        * hot_soc_interaction

    dod_stress = depth_of_discharge ** 1.6
    c_rate_stress = 1.0 + 0.38 * np.maximum(avg_c_rate - 0.7, 0)
    fast_charge_stress = 1.0 + 0.55 * fast_charge_fraction
    cycle_loss = k_cyc * (efc / 1000.0) ** 0.85 * dod_stress * c_rate_stress \
        * fast_charge_stress * arrhenius ** 0.7

    knee_excess = np.maximum(efc - knee_cycles, 0) / 1000.0
    knee_loss = k_knee * knee_excess ** 2

    # Hidden manufacturing-quality factor: unobservable, never a feature.
    quality_factor = rng.lognormal(mean=0.0, sigma=0.24, size=n)

    latent_loss = (calendar_loss + cycle_loss + knee_loss) * quality_factor
    soh_true = 100.0 - latent_loss
    # Target noise: SOH itself is only ever estimated, never known exactly.
    soh_pct = np.clip(soh_true + rng.normal(0, 1.1, n), 35, 98)

    # --- measurable diagnostics (noisy consequences of latent loss) ---------
    resistance_scale = np.where(is_lfp, _PARAMS["LFP"]["resistance_scale"],
                                _PARAMS["NMC"]["resistance_scale"])
    dqdv_scale = np.where(is_lfp, _PARAMS["LFP"]["dqdv_scale"],
                          _PARAMS["NMC"]["dqdv_scale"])

    internal_resistance_growth_pct = np.clip(
        resistance_scale * np.maximum(latent_loss, 0) ** 0.85
        * rng.lognormal(0, 0.38, n)
        + 0.25 * np.maximum(max_temp_c - 45, 0)
        + rng.normal(0, 4, n),
        0, 400)

    dqdv_peak_shift_mv = np.clip(
        dqdv_scale * latent_loss + rng.normal(0, 17, n), -50, 300)

    charge_curve_slope_change_pct = np.clip(
        -0.52 * latent_loss + rng.normal(0, 4.6, n), -80, 20)

    # Self-discharge: mostly small, with a damaged-cell tail.
    damaged = rng.random(n) < 0.035
    self_discharge = np.clip(
        rng.lognormal(mean=np.log(1.1), sigma=0.55, size=n)
        + 0.03 * latent_loss
        + damaged * rng.uniform(4, 14, n),
        0.05, 30)

    cell_imbalance_mv = np.clip(
        7 + 0.008 * efc + 0.8 * age_years + 0.42 * latent_loss
        + rng.lognormal(0, 0.45, n) * 8
        + damaged * rng.uniform(25, 90, n),
        2, 400)

    # Swelling: rare, driven by heat, fast charging, age and damage.
    swell_logit = (-6.4 + 0.07 * np.maximum(max_temp_c - 40, 0)
                   + 1.5 * fast_charge_fraction + 0.16 * age_years
                   + 0.035 * latent_loss + 1.6 * damaged)
    swell_prob = 1.0 / (1.0 + np.exp(-swell_logit))
    swelling_flag = (rng.random(n) < swell_prob).astype(int)

    df = pd.DataFrame({
        "battery_id": [f"SYN-{i:05d}" for i in range(n)],
        "chemistry": chemistry,
        "age_years": age_years.round(2),
        "equivalent_full_cycles": efc.round(0),
        "mean_temp_c": mean_temp_c.round(1),
        "max_temp_c": max_temp_c.round(1),
        "avg_c_rate": avg_c_rate.round(3),
        "depth_of_discharge": depth_of_discharge.round(3),
        "mean_soc": mean_soc.round(3),
        "fast_charge_fraction": fast_charge_fraction.round(3),
        "nominal_capacity_kwh": nominal_capacity_kwh.round(1),
        "internal_resistance_growth_pct":
            internal_resistance_growth_pct.round(1),
        "dqdv_peak_shift_mv": dqdv_peak_shift_mv.round(1),
        "charge_curve_slope_change_pct":
            charge_curve_slope_change_pct.round(2),
        "self_discharge_pct_per_month": self_discharge.round(2),
        "cell_imbalance_mv": cell_imbalance_mv.round(1),
        "swelling_flag": swelling_flag,
        TARGET_COLUMN: soh_pct.round(2),
    })
    return df


def validate_battery(battery: dict) -> dict:
    """Validate one user-supplied battery dict; return a cleaned copy.

    Raises ValueError with a readable message on missing / invalid fields.
    Unknown extra fields are ignored (but reported by the caller if desired).
    """
    missing = [c for c in FEATURE_COLUMNS if c not in battery]
    if missing:
        raise ValueError(f"missing required field(s): {', '.join(missing)}")
    cleaned = {}
    chem = str(battery["chemistry"]).upper()
    if chem not in CHEMISTRIES:
        raise ValueError(
            f"chemistry must be one of {CHEMISTRIES}, got {battery['chemistry']!r}")
    cleaned["chemistry"] = chem
    for col, (lo, hi) in FEATURE_RANGES.items():
        try:
            value = float(battery[col])
        except (TypeError, ValueError):
            raise ValueError(f"{col} must be a number, got {battery[col]!r}")
        if not (lo <= value <= hi):
            raise ValueError(f"{col}={value} is outside the plausible range "
                             f"[{lo}, {hi}]")
        cleaned[col] = int(value) if col == "swelling_flag" else value
    if cleaned["max_temp_c"] < cleaned["mean_temp_c"]:
        raise ValueError("max_temp_c cannot be below mean_temp_c")
    return cleaned
