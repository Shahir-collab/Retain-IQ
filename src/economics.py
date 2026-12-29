"""Shared pilot power and retention scenario economics calculations."""

import math
from typing import Dict, List, Tuple
from scipy import stats


def required_n_unequal_bonferroni(
    p_control: float,
    delta_p: float,
    r: float = 1.5,
    alpha_adj: float = 0.025,
    power: float = 0.80,
) -> Tuple[int, int]:
    """Compute per-arm sample sizes for a 3-arm unequal-allocation Bonferroni pilot."""
    if delta_p <= 0 or delta_p >= p_control:
        raise ValueError("delta_p must be strictly between 0 and p_control.")
    p_treat = p_control - delta_p
    p_bar = (p_treat + r * p_control) / (1.0 + r)
    se0 = math.sqrt(p_bar * (1.0 - p_bar) * (1.0 + 1.0 / r))
    se1 = math.sqrt(p_treat * (1.0 - p_treat) + p_control * (1.0 - p_control) / r)
    z_alpha = stats.norm.ppf(1.0 - alpha_adj / 2.0)
    z_beta = stats.norm.ppf(power)
    n_t = math.ceil(((z_alpha * se0 + z_beta * se1) / delta_p) ** 2)
    n_c = math.ceil(r * n_t)
    return n_t, n_c


def pilot_recruitment_targets(
    p_control: float = 0.50,
    delta_p: float = 0.03,
    r: float = 1.5,
    alpha_adj: float = 0.025,
    power: float = 0.80,
    attrition: float = 0.15,
) -> Dict[str, int]:
    """Return evaluable and attrition-adjusted recruitment targets for a 3-arm pilot."""
    n_t_eval, n_c_eval = required_n_unequal_bonferroni(
        p_control=p_control, delta_p=delta_p, r=r, alpha_adj=alpha_adj, power=power
    )
    n_t_rec = math.ceil(n_t_eval / (1.0 - attrition))
    n_c_rec = math.ceil(r * n_t_rec)
    return {
        "n_treat_eval": n_t_eval,
        "n_ctrl_eval": n_c_eval,
        "total_eval": 2 * n_t_eval + n_c_eval,
        "n_treat_recruit": n_t_rec,
        "n_ctrl_recruit": n_c_rec,
        "total_recruit": 2 * n_t_rec + n_c_rec,
    }


def scenario_econ(
    label: str,
    n_treat: int,
    p_ctrl: float,
    uplift_pp: float,
    monthly_contrib: float,
    retained_months: float,
    offer_subsidy: float,
    contact_cost: float,
    impl_cost: float,
) -> Dict[str, float]:
    """Evaluate single-arm retention campaign economics and break-even uplift."""
    incr_rate = uplift_pp / 100.0
    incr_saves = n_treat * incr_rate
    gross = incr_saves * monthly_contrib * retained_months
    total_cost = n_treat * (offer_subsidy + contact_cost) + impl_cost
    net = gross - total_cost
    roi = (net / total_cost * 100.0) if total_cost > 0 else 0.0
    denom_value = monthly_contrib * retained_months
    be_saves = (total_cost / denom_value) if denom_value > 0 else float("inf")
    be_uplift_pp = (be_saves / n_treat * 100.0) if n_treat > 0 else float("inf")
    return {
        "Scenario": label,
        "N_contacted": int(n_treat),
        "Baseline_Churn(%)": round(p_ctrl * 100.0, 2),
        "DeltaP_pp": round(uplift_pp, 2),
        "IncrSaves": round(incr_saves, 1),
        "GrossContrib($)": round(gross, 0),
        "TotalCost($)": round(total_cost, 0),
        "NetContrib($)": round(net, 0),
        "ROI(%)": round(roi, 1),
        "BE_Saves": round(be_saves, 1),
        "BE_Uplift(pp)": round(be_uplift_pp, 2),
    }


def default_pilot_power_table() -> List[Dict]:
    """Standard 3-arm unequal-allocation Bonferroni pilot power table (p0=0.50)."""
    rows = []
    for delta in (0.02, 0.03, 0.05):
        t = pilot_recruitment_targets(p_control=0.50, delta_p=delta)
        rows.append({"MDE_pp": int(round(delta * 100)), **t})
    return rows
