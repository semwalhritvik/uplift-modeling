#!/usr/bin/env python3
"""Lin's (2013) fully-interacted covariate-adjusted ATE vs the naive difference in means."""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm

from common import FEATURES, RESULTS, load_stg_criteo


def lin_estimator(df: pd.DataFrame, outcome: str) -> dict:
    Xc = df[FEATURES].to_numpy() - df[FEATURES].to_numpy().mean(axis=0)  # mean-centred covariates
    t = df["treatment"].to_numpy(dtype="float64")[:, None]
    # [const, T, Xc, T*Xc]; with centred X the T coefficient is the ATE.
    X = np.hstack([np.ones_like(t), t, Xc, t * Xc])
    res = sm.OLS(df[outcome].to_numpy(dtype="float64"), X).fit(cov_type="HC3")
    lo, hi = res.conf_int(alpha=0.05)[1]
    return {"ate": float(res.params[1]), "se_hc3": float(res.bse[1]), "z_stat": float(res.tvalues[1]),
            "p_value": float(res.pvalues[1]), "ci95_lower": float(lo), "ci95_upper": float(hi),
            "ci95_width": float(hi - lo)}


def main() -> None:
    df = load_stg_criteo()
    base = json.loads((RESULTS / "baseline_metrics.json").read_text())
    out, rows = {}, []
    for y in ("conversion", "visit"):
        adj = lin_estimator(df, y)
        naive = base[y]
        adj["naive_ci95_width"] = naive["ci95_width"]
        adj["ci_width_reduction_pct"] = float(100 * (1 - adj["ci95_width"] / naive["ci95_width"]))
        out[y] = adj
        rows.append({"outcome": y, "method": "Naive", "ATE": naive["abs_lift"], "SE": naive["se_unpooled"],
                     "CI low": naive["ci95_lower"], "CI high": naive["ci95_upper"], "CI width": naive["ci95_width"],
                     "p": naive["p_value"], "CI width reduction %": np.nan})
        rows.append({"outcome": y, "method": "Lin (HC3)", "ATE": adj["ate"], "SE": adj["se_hc3"],
                     "CI low": adj["ci95_lower"], "CI high": adj["ci95_upper"], "CI width": adj["ci95_width"],
                     "p": adj["p_value"], "CI width reduction %": adj["ci_width_reduction_pct"]})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    (RESULTS / "covariate_adjustment_metrics.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
