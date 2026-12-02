#!/usr/bin/env python3
"""T-Learner uplift model with Qini/AUUC evaluated on a held-out 30% test set."""
import json

import matplotlib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import ASSETS, FEATURES, RESULTS, load_stg_criteo

LGB_PARAMS = dict(n_estimators=200, learning_rate=0.05, max_depth=4, num_leaves=15,
                  min_child_samples=300, random_state=42, verbose=-1)
TOP_FRAC = 0.30


def t_learner_uplift(train, test, outcome):
    m_t = LGBMClassifier(**LGB_PARAMS).fit(train.loc[train.treatment == 1, FEATURES],
                                           train.loc[train.treatment == 1, outcome])
    m_c = LGBMClassifier(**LGB_PARAMS).fit(train.loc[train.treatment == 0, FEATURES],
                                           train.loc[train.treatment == 0, outcome])
    return m_t.predict_proba(test[FEATURES])[:, 1] - m_c.predict_proba(test[FEATURES])[:, 1]


def qini(y, t, score):
    """Vectorised Qini curve. Returns (fraction targeted, Q(k)) with Q(0)=0."""
    order = np.argsort(-score, kind="stable")
    y, t = y[order], t[order]
    yt, yc = np.cumsum(y * t), np.cumsum(y * (1 - t))
    nt, nc = np.cumsum(t), np.cumsum(1 - t)
    q = yt - yc * np.divide(nt, nc, out=np.zeros(len(nt)), where=nc > 0)
    x = np.arange(1, len(y) + 1) / len(y)
    return np.concatenate([[0.0], x]), np.concatenate([[0.0], q])


def uplift_metrics(y, t, score):
    x, q = qini(y, t, score)
    total = q[-1]
    auuc = float(np.trapezoid(q - total * x, x))  # area between model curve and random diagonal
    k = int(round(TOP_FRAC * len(y)))
    capture = float(q[k] / total)
    return x, q, {"auuc": auuc, "auuc_normalized_by_total_incremental": float(auuc / total),
                  "total_incremental_conversions": float(total),
                  "top30_incremental_conversions": float(q[k]),
                  "top30_capture_share": capture, "top30_random_baseline_share": TOP_FRAC}


def decile_table(y, t, score):
    d = pd.DataFrame({"y": y, "t": t, "score": score})
    d["decile"] = pd.qcut(d.score.rank(method="first", ascending=False), 10, labels=range(1, 11))
    rows = []
    for dec, g in d.groupby("decile", observed=True):
        gt, gc = g[g.t == 1], g[g.t == 0]
        rt, rc = gt.y.mean(), gc.y.mean()
        rows.append({"decile": int(dec), "n": len(g), "n_treated": len(gt), "n_control": len(gc),
                     "mean_predicted_uplift": g.score.mean(), "rate_treated": rt, "rate_control": rc,
                     "observed_uplift": rt - rc})
    return pd.DataFrame(rows)


def plot_qini(x, q, path):
    total = q[-1]
    step = max(1, len(x) // 2000)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(x[::step], q[::step], color="#2e6fa8", lw=2, label="T-Learner (LightGBM)")
    ax.plot([0, 1], [0, total], "--", color="#888", label="Random targeting")
    ax.axvline(TOP_FRAC, color="#d1495b", lw=1, ls=":")
    k = int(round(TOP_FRAC * (len(x) - 1)))
    ax.scatter([TOP_FRAC], [q[k]], color="#d1495b", zorder=3)
    ax.annotate(f"top 30%: {q[k] / total:.0%} of incremental\nconversions (random: 30%)",
                (TOP_FRAC, q[k]), xytext=(0.40, q[k] + 0.10 * total), fontsize=9,
                arrowprops=dict(arrowstyle="-", color="#d1495b"))
    ax.set_xlabel("Fraction of test users targeted (ranked by predicted uplift)")
    ax.set_ylabel("Cumulative incremental conversions Q(k)")
    ax.set_title("Qini curve on held-out test set (conversion)")
    ax.legend(frameon=False, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def split(df, seed):
    strata = df.treatment.astype(int) * 2 + df.conversion.astype(int)
    return train_test_split(df, test_size=0.30, stratify=strata, random_state=seed)


def main() -> None:
    df = load_stg_criteo()
    X = df[FEATURES]
    assert "exposure" not in X.columns
    train, test = split(df, 42)
    print(f"train={len(train):,} (treated conv={int(train[train.treatment==1].conversion.sum())}, "
          f"control conv={int(train[train.treatment==0].conversion.sum())}) test={len(test):,}")

    out = {"n_train": len(train), "n_test": len(test), "lgbm_params": {k: v for k, v in LGB_PARAMS.items()}}
    for outcome in ("conversion", "visit"):
        score = t_learner_uplift(train, test, outcome)
        y, t = test[outcome].to_numpy(dtype=float), test["treatment"].to_numpy(dtype=float)
        x, q, m = uplift_metrics(y, t, score)
        dec = decile_table(y, t, score)
        m["deciles"] = dec.to_dict(orient="records")
        out[outcome] = m
        print(f"\n[{outcome}] AUUC={m['auuc']:.2f} (normalised {m['auuc_normalized_by_total_incremental']:.3f}) | "
              f"total incremental={m['total_incremental_conversions']:.1f} | top-30% captures "
              f"{m['top30_capture_share']:.1%} (random 30%)")
        print(dec.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
        if outcome == "conversion":
            plot_qini(x, q, ASSETS / "qini_curve.png")
    # Sensitivity of the conversion headline numbers to the choice of split seed (42 is the headline).
    sens = []
    for seed in (0, 1, 2, 3, 4):
        tr, te = split(df, seed)
        sc = t_learner_uplift(tr, te, "conversion")
        _, _, m = uplift_metrics(te["conversion"].to_numpy(dtype=float), te["treatment"].to_numpy(dtype=float), sc)
        sens.append({"seed": seed, "auuc": m["auuc"], "auuc_normalized": m["auuc_normalized_by_total_incremental"],
                     "top30_capture_share": m["top30_capture_share"]})
    caps = [r["top30_capture_share"] for r in sens]
    out["conversion_seed_sensitivity"] = {"runs": sens, "top30_capture_min": min(caps), "top30_capture_max": max(caps)}
    print(f"\nconversion top-30% capture across split seeds {[r['seed'] for r in sens]}: "
          f"{[f'{c:.1%}' for c in caps]}")
    (RESULTS / "uplift_metrics.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
