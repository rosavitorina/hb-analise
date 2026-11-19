import sys, random, math, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from pathlib import Path as _P
HERE = _P(__file__).resolve().parent
sys.argv = ["x", sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else str(HERE / "resultados")]
exec(open(HERE / "compare_features.py", encoding="utf-8").read().split("rows = []")[0])
print("\n=== Volatilidade futura: |retorno| em 10 passos acima da mediana do treino (h10), acuracia no teste ===")
for k, (name, _) in enumerate(md.REGIMES):
    prices = regenerate_prices(k, name)
    feats = pd.read_csv(HB / "data/dataset" / f"features_{name}.csv"); labels = pd.read_csv(HB / "data/dataset" / f"labels_{name}.csv")
    classic = pd.DataFrame([classic_features(prices, s) for s in feats["step"]]); classic["step"] = feats["step"].to_numpy()
    d = feats.merge(labels.drop(columns=["regime", "split"]), on="step").merge(classic, on="step")
    med = d.loc[d.split == "train", "fwd_ret_h10"].abs().median()
    d["vol_up"] = (d["fwd_ret_h10"].abs() > med).astype(int)
    tens = [c for c in md.FEATURE_COLUMNS if d[c].std() > 0]
    sets = {"Tensegrity": tens, "So volatilidade da janela": ["volatility"], "Classicas": [c for c in classic.columns if c != "step"]}
    tr, va, te = (d[d.split == s].dropna() for s in ("train", "valid", "test"))
    out = []
    for nm, cols in sets.items():
        best = max(((lambda h, n: h / n)(*evaluate(tr, va, cols, "vol_up", m)), m) for m in ("logistic", "boosting"))[1]
        h, n = evaluate(tr, te, cols, "vol_up", best); lo, hi = wilson(h, n)
        out.append(f"{nm} {h/n:.1%} [{lo:.0%},{hi:.0%}]")
    print(f"{name:15s} chute {max(te.vol_up.mean(), 1-te.vol_up.mean()):.1%} | " + " | ".join(out))
