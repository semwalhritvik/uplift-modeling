#!/usr/bin/env python3
"""Naive A/B baseline: covariate balance (SMD) and two-proportion z-tests."""
import json

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import norm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import ASSETS, FEATURES, RESULTS, load_stg_criteo

Z95 = norm.ppf(0.975)


def smd_table(df: pd.DataFrame) -> pd.DataFrame:
    t, c = df[df.treatment == 1], df[df.treatment == 0]
    rows = []
    for f in FEATURES:
        pooled_sd = np.sqrt((t[f].var() + c[f].var()) / 2)
        smd = (t[f].mean() - c[f].mean()) / pooled_sd
        rows.append({"feature": f, "mean_treatment": t[f].mean(), "mean_control": c[f].mean(),
                     "smd": smd, "abs_smd": abs(smd), "imbalanced": bool(abs(smd) > 0.1)})
    return pd.DataFrame(rows)


def plot_smd(tbl: pd.DataFrame) -> None:
    tbl = tbl.sort_values("abs_smd")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.axvspan(-0.1, 0.1, color="#e8f1fb", zorder=0, label="|SMD| ≤ 0.1")
    ax.axvline(0, color="#888", lw=0.8)
    colors = ["#d1495b" if x else "#2e6fa8" for x in tbl.imbalanced]
    ax.scatter(tbl.smd, tbl.feature, c=colors, s=60, zorder=3)
    ax.hlines(tbl.feature, 0, tbl.smd, color=colors, lw=1.5, zorder=2)
    lim = max(0.12, tbl.abs_smd.max() * 1.2)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Standardized mean difference (treatment − control)")
    ax.set_title("Covariate balance: Criteo uplift sample (3M rows)")
    ax.legend(loc="lower right", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(ASSETS / "covariate_balance_smd.png", dpi=150)
    plt.close(fig)


def ztest(df: pd.DataFrame, outcome: str) -> dict:
    t, c = df[df.treatment == 1][outcome], df[df.treatment == 0][outcome]
    nt, nc = len(t), len(c)
    pt, pc = t.mean(), c.mean()
    diff = pt - pc
    se = np.sqrt(pt * (1 - pt) / nt + pc * (1 - pc) / nc)  # unpooled SE
    z = diff / se
    lo, hi = diff - Z95 * se, diff + Z95 * se
    return {
        "n_treatment": int(nt), "n_control": int(nc),
        "events_treatment": int(t.sum()), "events_control": int(c.sum()),
        "rate_treatment": float(pt), "rate_control": float(pc),
        "abs_lift": float(diff), "rel_lift": float(diff / pc),
        "se_unpooled": float(se), "z_stat": float(z), "p_value": float(2 * norm.sf(abs(z))),
        "ci95_lower": float(lo), "ci95_upper": float(hi), "ci95_width": float(hi - lo),
    }


def main() -> None:
    # Always a fresh pull; the warehouse is suspended in a finally: block inside.
    df = load_stg_criteo(refresh=True)
    assert "exposure" not in df.columns
    print(f"Loaded {len(df):,} rows; columns: {list(df.columns)}")

    tbl = smd_table(df)
    print("\nCovariate balance (SMD):")
    print(tbl.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    flagged = tbl[tbl.imbalanced].feature.tolist()
    print(f"\nFeatures with |SMD| > 0.1: {flagged if flagged else 'none'}")
    plot_smd(tbl)

    out = {"conversion": ztest(df, "conversion"), "visit": ztest(df, "visit"),
           "covariate_balance": {"max_abs_smd": float(tbl.abs_smd.max()), "flagged_features": flagged,
                                 "smd": {r.feature: float(r.smd) for r in tbl.itertuples()}}}
    for k in ("conversion", "visit"):
        r = out[k]
        print(f"\n{k}: control {r['rate_control']:.5f} vs treatment {r['rate_treatment']:.5f} | "
              f"abs lift {r['abs_lift']:.5f} ({r['rel_lift']:.1%}) | z={r['z_stat']:.2f} p={r['p_value']:.2e} | "
              f"95% CI [{r['ci95_lower']:.5f}, {r['ci95_upper']:.5f}] width {r['ci95_width']:.5f}")
    (RESULTS / "baseline_metrics.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
