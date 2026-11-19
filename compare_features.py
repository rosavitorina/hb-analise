"""Tensegrity features vs classic indicators on hb's own synthetic dataset.

Regenerates the exact price paths of make_dataset.py (same seeds), computes
classic indicators on the same 48-quote window that produced each Tensegrity
row, and compares direction accuracy with the dataset's own temporal split.

usage: python compare_features.py <hb_connector dir> <out dir>
"""

import math
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

HB = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HB))
import make_dataset as md  # noqa: E402  (hb's generator, read-only use)

SEED, STEPS, WINDOW = 20260902, 96000, 48
HORIZONS = [1, 10, 60]


def regenerate_prices(k, name):
    rng = random.Random(SEED + 1000 * k)
    return md.__dict__["regime_" + name](rng, STEPS, 100.0, 1.0)


def hurst(logp):
    """Aggregated-variance Hurst estimate on one window of log prices."""
    lags = [1, 2, 4, 8]
    sds = []
    for lag in lags:
        d = logp[lag:] - logp[:-lag]
        sds.append(d.std())
    if min(sds) <= 0:
        return np.nan
    slope = np.polyfit(np.log(lags), np.log(sds), 1)[0]
    return slope


def rsi(rets, n=14):
    r = rets[-n:]
    gain = r[r > 0].sum()
    loss = -r[r < 0].sum()
    if gain + loss == 0:
        return 50.0
    return 100.0 * gain / (gain + loss)


def classic_features(prices, step):
    window = np.asarray(prices[step - WINDOW + 1: step + 1])
    logp = np.log(window)
    rets = np.diff(logp)
    f = {f"ret_lag{i}": rets[-i] for i in range(1, 6)}
    f["momentum"] = logp[-1] - logp[0]
    f["volatility"] = rets.std()
    f["rsi14"] = rsi(rets)
    f["zscore"] = (window[-1] - window.mean()) / (window.std() or 1.0)
    r0, r1 = rets[:-1] - rets.mean(), rets[1:] - rets.mean()
    f["autocorr1"] = float((r0 * r1).sum() / ((rets - rets.mean()) ** 2).sum())
    f["hurst"] = hurst(logp)
    return f


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def evaluate(train, test, cols, label, model_name):
    X_tr, y_tr = train[cols].to_numpy(), train[label].to_numpy()
    X_te, y_te = test[cols].to_numpy(), test[label].to_numpy()
    if model_name == "logistic":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    else:
        model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
    model.fit(X_tr, y_tr)
    hits = int((model.predict(X_te) == y_te).sum())
    return hits, len(y_te)


rows = []
checks = []
for k, (name, _desc) in enumerate(md.REGIMES):
    prices = regenerate_prices(k, name)
    feats = pd.read_csv(HB / "data" / "dataset" / f"features_{name}.csv")
    labels = pd.read_csv(HB / "data" / "dataset" / f"labels_{name}.csv")

    # The regenerated prices must match the published dataset exactly.
    regen = np.array([prices[s] for s in feats["step"]])
    max_rel = float(np.max(np.abs(regen - feats["price"]) / feats["price"]))
    checks.append((name, max_rel))
    assert max_rel < 1e-9, f"{name}: regenerated prices differ ({max_rel})"

    classic = pd.DataFrame([classic_features(prices, s) for s in feats["step"]])
    classic["step"] = feats["step"].to_numpy()
    data = feats.merge(labels.drop(columns=["regime", "split"]), on="step").merge(classic, on="step")

    tens_cols = [c for c in md.FEATURE_COLUMNS if data[c].std() > 0]  # drop constants
    classic_cols = [c for c in classic.columns if c != "step"]
    sets = {
        "Tensegrity": tens_cols,
        "Tensegrity sem st_ymax_t": [c for c in tens_cols if c != "st_ymax_t"],
        "So o ultimo retorno": ["ret_lag1"],
        "Classicas": classic_cols,
        "Tensegrity + Classicas": tens_cols + classic_cols,
    }

    train = data[data["split"] == "train"].dropna()
    valid = data[data["split"] == "valid"].dropna()
    test = data[data["split"] == "test"].dropna()
    for h in HORIZONS:
        label = f"label_dir_h{h}"
        base = max(test[label].mean(), 1 - test[label].mean())
        # Constant guess: the majority class seen in training.
        guess = int(train[label].mean() >= 0.5)
        hits = int((test[label] == guess).sum()); n = len(test)
        lo, hi = wilson(hits, n)
        rows.append({"regime": name, "horizon": h, "features": "Chute constante (treino)", "model": "-",
                     "n_features": 0, "n_test": n, "accuracy": hits / n, "ci_low": lo, "ci_high": hi,
                     "majority_baseline": base, "test_share_up": test[label].mean(), "train_share_up": train[label].mean()})
        for set_name, cols in sets.items():
            # Pick the model on the validation split, then score it once on test.
            scored = []
            for model_name in ("logistic", "boosting"):
                v_hits, v_n = evaluate(train, valid, cols, label, model_name)
                scored.append((v_hits / v_n, model_name))
            model_name = max(scored)[1]
            hits, n = evaluate(train, test, cols, label, model_name)
            lo, hi = wilson(hits, n)
            rows.append({
                "regime": name, "horizon": h, "features": set_name, "model": model_name,
                "n_features": len(cols), "n_test": n, "accuracy": hits / n,
                "ci_low": lo, "ci_high": hi, "majority_baseline": base,
                "test_share_up": test[label].mean(), "train_share_up": train[label].mean(),
            })

res = pd.DataFrame(rows)
res.to_csv(OUT / "comparacao_completa.csv", index=False)

print("Price regeneration check (max relative difference):")
for name, rel in checks:
    print(f"  {name:16s} {rel:.1e}")

order = list(dict.fromkeys(res["features"]))
for h in HORIZONS:
    print(f"\n=== h{h}: acuracia no teste (modelo escolhido na validacao), [IC 95%] ===")
    sub = res[res["horizon"] == h]
    for regime in [r for r, _ in md.REGIMES]:
        part = sub[sub["regime"] == regime].set_index("features").loc[order]
        r0 = part.iloc[0]
        print(f"{regime}  (n_test={int(r0['n_test'])}; 'sobe' no treino {r0['train_share_up']:.0%}, no teste {r0['test_share_up']:.0%})")
        for fs, r in part.iterrows():
            flag = "  <- acima do chute com IC" if r["ci_low"] > part.loc["Chute constante (treino)", "accuracy"] and fs != "Chute constante (treino)" else ""
            print(f"   {fs:26s} {r['accuracy']:6.1%}  [{r['ci_low']:.1%}, {r['ci_high']:.1%}]  {r['model']}{flag}")
