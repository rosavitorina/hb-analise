"""Alvo + treino XGBoost nas features de Tensegrity do EUR/USD tick a tick.

Segue o features_documentation.md do hb: janela de 48 cotações, alvos de
direção e de volatilidade em N passos, split temporal 60/20/20 com folga nas
fronteiras. As features de Tensegrity saem do próprio compute_ta.py do hb
(mesma conta do motor em C), calculadas uma vez e guardadas em cache.

Cada alvo é treinado com quatro conjuntos de features, para a Tensegrity ser
comparada com a base "2 últimos passos" e com os indicadores clássicos.

uso: python treino_xgb.py <pasta hb_connector> [--max-ticks N]
"""

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

AQUI = Path(__file__).resolve().parent
WINDOW = 48
HORIZONTES_DIR = [1, 10, 60]
HORIZONTES_VOL = [10, 60]
BLOCO = 5000       # ticks por bloco no bootstrap (janelas vizinhas se sobrepõem)
N_BOOT = 200
PARAMS = {"objective": "binary:logistic", "eta": 0.1, "max_depth": 4,
          "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist",
          "eval_metric": "logloss", "seed": 0, "nthread": 4}
MAX_ROUNDS, PACIENCIA = 400, 30

# As 11 colunas que sobram do CSV do hb_console depois de tirar metadados e
# duplicatas (seção 6.1 do features_documentation.md).
TENS = ["g_sin", "g_tensegrity", "st_grad", "st_sin", "st_tensegrity", "st_v_grad",
        "st_y0", "st_y1", "st_ymax", "st_ymin", "st_ymax_t"]


# ---------------------------------------------------------------- features --

def ler_ticks(hb, max_ticks):
    df = pd.read_csv(hb / "Features" / "eurusd_forex_converted.tsv", sep="\t", header=None,
                     usecols=[0, 1, 2], names=["ts", "bid", "ask"], dtype={"ts": str}, nrows=max_ticks)
    t = pd.to_datetime(df["ts"], format="%Y%m%d %H%M%S%f")
    df["t"] = (t - pd.Timestamp("1970-01-01")).dt.total_seconds()
    df["price"] = (df["ask"] + df["bid"]) / 2.0
    return df


_g = {}


def _init(hb, t, bid, ask):
    sys.path.insert(0, hb)
    import compute_ta as ct
    ct.fft_features = lambda *a: None  # as colunas espectrais não entram no CSV do hb
    _g.update(ct=ct, t=t, bid=bid, ask=ask)


def _pedaco(faixa):
    lo, hi = faixa  # índices do último tick de cada janela
    ct, t, bid, ask = _g["ct"], _g["t"], _g["bid"], _g["ask"]
    ini = lo - WINDOW + 1
    vecs = [ct.HBVector(float(t[i]), float(ask[i]), float(bid[i]), 0.0, 0) for i in range(ini, hi)]
    out = np.empty((hi - lo, len(TENS)))
    for k in range(hi - lo):
        ta = ct.tensegrid_compute_ta(vecs[k:k + WINDOW], 0.0).ta
        out[k] = [getattr(ta, c) for c in TENS]
    return lo, out


def tensegrity(hb, df):
    n = len(df)
    cache = AQUI / "dados_reais" / f"eurusd_tick_tensegrity_{n}.npy"
    if cache.exists():
        return np.load(cache)
    print(f"Calculando Tensegrity em {n - WINDOW + 1} janelas (uma vez só, fica em cache)...", flush=True)
    t0 = time.time()
    feats = np.full((n, len(TENS)), np.nan)
    faixas = [(lo, min(lo + 20000, n)) for lo in range(WINDOW - 1, n, 20000)]
    args = (str(hb), df["t"].to_numpy(), df["bid"].to_numpy(), df["ask"].to_numpy())
    with Pool(4, initializer=_init, initargs=args) as pool:
        for i, (lo, out) in enumerate(pool.imap_unordered(_pedaco, faixas), 1):
            feats[lo:lo + len(out)] = out
            if i % 8 == 0:
                print(f"  {i}/{len(faixas)} pedaços, {time.time() - t0:.0f}s", flush=True)
    np.save(cache, feats)
    return feats


def classicas(df):
    """Indicadores clássicos na mesma janela de 48 cotações (47 retornos)."""
    logp = np.log(df["price"])
    r = logp.diff()
    f = pd.DataFrame({f"ret_lag{i}": r.shift(i - 1) for i in range(1, 6)})
    f["momentum"] = logp - logp.shift(WINDOW - 1)
    f["volatility"] = r.rolling(WINDOW - 1).std()
    ganho = r.clip(lower=0).rolling(14).sum()
    perda = (-r.clip(upper=0)).rolling(14).sum()
    f["rsi14"] = (100 * ganho / (ganho + perda)).fillna(50.0)
    dp = df["price"].rolling(WINDOW).std()
    f["zscore"] = ((df["price"] - df["price"].rolling(WINDOW).mean()) / dp.where(dp > 0)).fillna(0.0)
    f["autocorr1"] = r.rolling(WINDOW - 2).corr(r.shift(1)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    dt = df["t"].diff()
    f["dt_lag1"], f["dt_lag2"] = dt, dt.shift(1)
    return f


# ------------------------------------------------------------------- alvos --

def alvos(df):
    p = df["price"]
    r = np.log(p).diff()
    y = {}
    for h in HORIZONTES_DIR:  # 1 = subiu em h passos (definição do doc do hb)
        y[f"dir_h{h}"] = (p.shift(-h) > p).astype(float).where(p.shift(-h).notna())
    for h in HORIZONTES_VOL:  # desvio dos próximos h retornos; vira 0/1 pela mediana do treino
        y[f"vol_h{h}"] = r.rolling(h).std().shift(-h)
    return pd.DataFrame(y)


# ------------------------------------------------------------------ treino --

def bootstrap(y, probs, base):
    """IC 95% por blocos contíguos: AUC de cada conjunto e diferença para a base."""
    rng = np.random.default_rng(0)
    blocos = np.array_split(np.arange(len(y)), max(2, len(y) // BLOCO))
    amostras = {k: [] for k in probs}
    for _ in range(N_BOOT):
        idx = np.concatenate([blocos[i] for i in rng.integers(0, len(blocos), len(blocos))])
        if y[idx].min() == y[idx].max():
            continue
        for k, pr in probs.items():
            amostras[k].append(roc_auc_score(y[idx], pr[idx]))
    out = {}
    for k, v in amostras.items():
        d = np.array(v) - np.array(amostras[base])
        out[k] = (*np.percentile(v, [2.5, 97.5]), *np.percentile(d, [2.5, 97.5]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hb", type=Path)
    ap.add_argument("--max-ticks", type=int, default=None, help="usa só os primeiros N ticks (teste rápido)")
    a = ap.parse_args()
    hb = a.hb.resolve()

    df = ler_ticks(hb, a.max_ticks)
    X = pd.concat([pd.DataFrame(tensegrity(hb, df), columns=TENS), classicas(df)], axis=1)
    Y = alvos(df)

    clas = [c for c in X.columns if c not in TENS]
    conjuntos = {
        "2 ultimos passos": ["ret_lag1", "ret_lag2", "dt_lag1", "dt_lag2"],
        "Tensegrity": TENS,
        "Classicas": clas,
        "Tensegrity + Classicas": TENS + clas,
    }
    base = "2 ultimos passos"

    # Split temporal 60/20/20, com folga de janela + maior horizonte nas fronteiras.
    ok = np.flatnonzero(X.notna().all(axis=1) & Y.notna().all(axis=1))
    folga = WINDOW + max(HORIZONTES_DIR + HORIZONTES_VOL)
    c1, c2 = int(len(ok) * 0.6), int(len(ok) * 0.8)
    tr, va, te = ok[:c1 - folga], ok[c1:c2 - folga], ok[c2:]
    print(f"ticks: {len(df)}  treino: {len(tr)}  validacao: {len(va)}  teste: {len(te)}")

    saida = AQUI / "resultados" / "xgb"
    (saida / "modelos").mkdir(parents=True, exist_ok=True)
    linhas = []
    for alvo in Y.columns:
        y = Y[alvo].to_numpy()
        if alvo.startswith("vol"):
            y = (y > np.median(y[tr])).astype(float)
        maioria = float(y[tr].mean() >= 0.5)
        chute = float((y[te] == maioria).mean())
        probs = {}
        for nome, cols in conjuntos.items():
            d = {k: xgb.DMatrix(X.iloc[i][cols], label=y[i]) for k, i in (("tr", tr), ("va", va), ("te", te))}
            m = xgb.train(PARAMS, d["tr"], MAX_ROUNDS, evals=[(d["va"], "valid")],
                          early_stopping_rounds=PACIENCIA, verbose_eval=False)
            probs[nome] = m.predict(d["te"], iteration_range=(0, m.best_iteration + 1))
            if nome == "Tensegrity":  # JSON nativo do XGBoost: o hb_training do hb carrega direto
                m.save_model(saida / "modelos" / f"tensegrity_{alvo}.json")
                ganho = m.get_score(importance_type="gain")
                top = sorted(ganho, key=ganho.get, reverse=True)[:3]
            linhas.append({"alvo": alvo, "features": nome, "n_teste": len(te), "rounds": m.best_iteration + 1,
                           "chute": chute, "acuracia": float(((probs[nome] > 0.5) == y[te]).mean()),
                           "auc": roc_auc_score(y[te], probs[nome])})
        ic = bootstrap(y[te], probs, base)
        print(f"\n=== {alvo}: classe 1 no teste {y[te].mean():.1%}; chute fixo acerta {chute:.1%} ===")
        for l in linhas[-len(conjuntos):]:
            lo, hi, dlo, dhi = ic[l["features"]]
            l.update(auc_ic_lo=lo, auc_ic_hi=hi, dif_base_lo=dlo, dif_base_hi=dhi)
            dif = "" if l["features"] == base else f"  vs base [{dlo:+.3f}, {dhi:+.3f}]"
            print(f"  {l['features']:24s} acuracia {l['acuracia']:.1%}  AUC {l['auc']:.3f} [{lo:.3f}, {hi:.3f}]{dif}")
        print(f"  features da Tensegrity com mais ganho: {', '.join(top)}")

    sufixo = f"_{a.max_ticks}" if a.max_ticks else ""
    pd.DataFrame(linhas).to_csv(saida / f"resultados{sufixo}.csv", index=False)
    print(f"\nResultados em {saida}")


if __name__ == "__main__":
    main()
