"""Tensegrity em ambientes novos: varios tipos de mercado, varias sementes.

Cada ambiente e um gerador com estrutura conhecida (ou nenhuma, no controle).
Para cada um calculamos as features do hb (compute_ta.py, a mesma conta do C)
e comparamos com tres linhas de base:

  - chute constante (classe majoritaria do treino);
  - "2 últimos passos": os dois ultimos deltas escalados pela media |delta|
    da janela, que sao exatamente as entradas das cinco metricas e de q;
  - indicadores classicos (retornos, momentum, volatilidade, RSI, z-score,
    autocorrelacao, Hurst).

Alvos: direcao em h1 e h10, e volatilidade futura (|retorno h10| acima da
mediana do treino). Tambem testa as afirmacoes dos 3 estados.

uso: python ambientes.py <hb_connector dir> [saida] [--seeds N] [--real CSV ...]
"""

import argparse
import math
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
sys.stdout.reconfigure(encoding="utf-8")

ap = argparse.ArgumentParser()
ap.add_argument("hb")
ap.add_argument("out", nargs="?", default=str(Path(__file__).resolve().parent / "resultados"))
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--steps", type=int, default=64000)
ap.add_argument("--real", nargs="*", default=[], help="CSVs de fetch_fmp.py")
ap.add_argument("--stride", type=int, default=16)
args = ap.parse_args()

sys.path.insert(0, str(Path(args.hb).resolve()))
from compute_ta import HBVector, Ponto, calcular_metricas_estruturais, tensegrid_compute_ta  # noqa: E402

OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
WINDOW, STRIDE, H = 48, args.stride, 10
SPREAD = 1e-4
TENS_COLS = ["g_sin", "g_tensegrity", "st_grad", "st_sin", "st_tensegrity", "st_v_grad",
             "st_y0", "st_y1", "st_ymax", "st_ymin", "st_ymax_t",
             "fr_p_0", "grad_p_0", "mass_p_0", "sin_p_0", "v_grad_p_0"]


# --------------------------------------------------------------------------
# Geradores: cada um devolve (tempos, precos mid)
# --------------------------------------------------------------------------

def _path(r, p0=100.0):
    return p0 * np.exp(np.cumsum(r))


def g_random_walk(rng, n):
    return np.arange(n, dtype=float), _path(rng.normal(0, 8e-4, n))


def _ar(rng, n, phi):
    e = rng.normal(0, 8e-4, n); r = np.empty(n); r[0] = e[0]
    for i in range(1, n):
        r[i] = phi * r[i - 1] + e[i]
    return np.arange(n, dtype=float), _path(r)


def g_momentum_ar(rng, n):
    return _ar(rng, n, 0.15)


def g_reversao_ar(rng, n):
    return _ar(rng, n, -0.15)


def g_garch(rng, n):
    w, a, b = 1e-8, 0.10, 0.85
    var = w / (1 - a - b); r = np.empty(n)
    for i in range(n):
        r[i] = math.sqrt(var) * rng.normal()
        var = w + a * r[i] ** 2 + b * var
    return np.arange(n, dtype=float), _path(r)


def g_consolidacao_rompimento(rng, n):
    """Ciclo que a teoria descreve: canal -> rompimento -> tendencia -> canal.

    Canal: reversao a um nivel, vol baixa (consolidacao). Rompimento: salto
    direcional com vol alta (instavel). Tendencia: deriva moderada (estavel).
    """
    logp = math.log(100.0); out = np.empty(n); i = 0
    while i < n:
        lvl = logp
        for _ in range(int(rng.geometric(1 / 60))):          # canal
            if i >= n: break
            logp += -0.15 * (logp - lvl) + rng.normal(0, 3e-4); out[i] = logp; i += 1
        sgn = rng.choice([-1, 1])
        for _ in range(int(rng.geometric(1 / 8))):           # rompimento
            if i >= n: break
            logp += sgn * 2.5e-3 + rng.normal(0, 2e-3); out[i] = logp; i += 1
        for _ in range(int(rng.geometric(1 / 80))):          # tendencia
            if i >= n: break
            logp += sgn * 3e-4 + rng.normal(0, 8e-4); out[i] = logp; i += 1
    return np.arange(n, dtype=float), np.exp(out)


def g_tempo_irregular(rng, n):
    """Chegadas irregulares; rajadas de negocios rapidos vem com movimento
    direcional. Aqui o eixo do tempo carrega informacao de verdade."""
    t = np.empty(n); r = np.empty(n); now = 0.0; burst = False; sgn = 1
    for i in range(n):
        if burst and rng.random() < 1 / 30: burst = False
        elif not burst and rng.random() < 1 / 200: burst, sgn = True, rng.choice([-1, 1])
        dt = rng.exponential(0.2 if burst else 1.0); now += dt; t[i] = now
        r[i] = rng.normal(0, 8e-4 * math.sqrt(dt)) + (sgn * 4e-4 if burst else 0.0)
    return t, _path(r)


ENVS = {
    "random_walk": (g_random_walk, "controle: nada previsivel"),
    "momentum_ar": (g_momentum_ar, "retornos com autocorrelacao +0,15"),
    "reversao_ar": (g_reversao_ar, "retornos com autocorrelacao -0,15"),
    "garch": (g_garch, "volatilidade em aglomerados, direcao imprevisivel"),
    "consolidacao_rompimento": (g_consolidacao_rompimento, "canal -> rompimento -> tendencia"),
    "tempo_irregular": (g_tempo_irregular, "chegadas irregulares, rajadas direcionais"),
}


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------

def tens_features(t, p, end):
    s = slice(end - WINDOW + 1, end + 1)
    vecs = [HBVector(x=float(x), a=m * (1 + SPREAD / 2), b=m * (1 - SPREAD / 2), mass=1.0, tick=k)
            for k, (x, m) in enumerate(zip(t[s], p[s]))]
    ta = tensegrid_compute_ta(vecs, 0.0)
    d = ta.ta.__dict__; f = {}
    for c in TENS_COLS:
        if c[-2:] == "_0" and c[:-2] in d:
            f[c] = d[c[:-2]][0]
        else:
            f[c] = d[c]
    f["estado"] = ta.flags & 3
    return f


def last_steps(t, p, end):
    """As entradas reais das metricas: os 2 ultimos deltas, escalados."""
    tw, pw = t[end - WINDOW + 1: end + 1], p[end - WINDOW + 1: end + 1]
    dt, dp = np.diff(tw), np.diff(pw)
    st = np.mean(np.abs(dt)) or 1.0; sp = np.mean(np.abs(dp)) or 1.0
    return {"u_p": dp[-2] / sp, "v_p": dp[-1] / sp, "u_t": dt[-2] / st, "v_t": dt[-1] / st}


def hurst(logp):
    lags = [1, 2, 4, 8]
    sds = [(logp[l:] - logp[:-l]).std() for l in lags]
    if min(sds) <= 0: return np.nan
    return np.polyfit(np.log(lags), np.log(sds), 1)[0]


def classic(t, p, end):
    w = p[end - WINDOW + 1: end + 1]; tw = t[end - WINDOW + 1: end + 1]
    logp = np.log(w); r = np.diff(logp)
    f = {f"ret_lag{i}": r[-i] for i in range(1, 6)}
    f["momentum"] = logp[-1] - logp[0]
    f["volatilidade"] = r.std()
    g, l = r[-14:][r[-14:] > 0].sum(), -r[-14:][r[-14:] < 0].sum()
    f["rsi14"] = 50.0 if g + l == 0 else 100 * g / (g + l)
    f["zscore"] = (w[-1] - w.mean()) / (w.std() or 1.0)
    rc = r - r.mean(); den = (rc ** 2).sum()
    f["autocorr1"] = float((rc[:-1] * rc[1:]).sum() / den) if den else 0.0
    f["hurst"] = hurst(logp)
    dts = np.diff(tw)
    f["dt_medio"] = dts.mean(); f["dt_ultimo"] = dts[-1]
    return f


def build(t, p):
    rows = []
    for end in range(WINDOW - 1, len(p) - H, STRIDE):
        f = {"end": end}
        f.update(tens_features(t, p, end)); f.update(last_steps(t, p, end)); f.update(classic(t, p, end))
        f["fwd1"] = math.log(p[end + 1] / p[end]); f["fwd10"] = math.log(p[end + H] / p[end])
        rows.append(f)
    d = pd.DataFrame(rows)
    n = len(d); d["split"] = "test"
    d.loc[: int(0.6 * n) - 1, "split"] = "train"; d.loc[int(0.6 * n): int(0.8 * n) - 1, "split"] = "valid"
    # Corta as janelas cujo alvo atravessa a fronteira (evita vazamento).
    gap = math.ceil(H / STRIDE) + math.ceil(WINDOW / STRIDE)
    for b in (int(0.6 * n), int(0.8 * n)):
        d = d.drop(index=range(max(0, b - gap), b), errors="ignore")
    return d.reset_index(drop=True)


# --------------------------------------------------------------------------
# Avaliacao
# --------------------------------------------------------------------------

def fit_score(tr, te, cols, y, kind):
    if kind == "logistica":
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    else:
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
    m.fit(tr[cols].to_numpy(), tr[y].to_numpy())
    return int((m.predict(te[cols].to_numpy()) == te[y].to_numpy()).sum()), len(te)


def wilson(k, n, z=1.96):
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def evaluate_env(name, d, seed, irregular):
    d = d.dropna().copy()
    tr = d[d.split == "train"]
    med = tr["fwd10"].abs().median()
    d["dir_h1"] = (d.fwd1 > 0).astype(int); d["dir_h10"] = (d.fwd10 > 0).astype(int)
    d["vol_h10"] = (d.fwd10.abs() > med).astype(int)
    tr, va, te = (d[d.split == s] for s in ("train", "valid", "test"))
    tcols = [c for c in TENS_COLS if tr[c].std() > 0]
    last = ["u_p", "v_p"] + (["u_t", "v_t"] if irregular else [])
    ccols = ["ret_lag1", "ret_lag2", "ret_lag3", "ret_lag4", "ret_lag5", "momentum", "volatilidade",
             "rsi14", "zscore", "autocorr1", "hurst"] + (["dt_medio", "dt_ultimo"] if irregular else [])
    sets = {"Tensegrity": tcols, "2 últimos passos": last, "Clássicas": ccols,
            "Tensegrity + Clássicas": tcols + ccols}
    out = []
    for y in ("dir_h1", "dir_h10", "vol_h10"):
        guess = int(tr[y].mean() >= 0.5); k = int((te[y] == guess).sum())
        out.append(dict(ambiente=name, seed=seed, alvo=y, features="Chute constante", modelo="-",
                        acertos=k, n=len(te)))
        for sname, cols in sets.items():
            kind = max((fit_score(tr, va, cols, y, m)[0], m) for m in ("logistica", "boosting"))[1]
            k, n = fit_score(tr, te, cols, y, kind)
            out.append(dict(ambiente=name, seed=seed, alvo=y, features=sname, modelo=kind, acertos=k, n=n))
    return out, d


def state_table(name, d):
    """A teoria diz: consolidacao = canal, estavel = tendencia, instavel =
    rompimento iminente. Medimos o que vem depois de cada estado."""
    base = d.fwd10.abs().mean(); rows = []
    for st, lab in [(0, "consolidação"), (1, "estável"), (2, "instável")]:
        s = d[d.estado == st]
        rows.append(dict(ambiente=name, estado=lab, fracao=len(s) / len(d),
                         vol_futura_rel=(s.fwd10.abs().mean() / base) if len(s) else np.nan))
    return rows


def q_from_two_steps(d):
    """Recalcula q usando SO os 2 ultimos passos escalados e mede a diferenca
    maxima para o q do motor. Diferenca ~0 prova que o resto da janela so
    entra pela escala."""
    diffs = [abs(calcular_metricas_estruturais(Ponto(r.u_t, r.u_p), Ponto(r.v_t, r.v_p)).q_tensegridade
                 - r.st_tensegrity) for r in d.itertuples()]
    return float(np.max(diffs))


def q_quintis(name, d):
    """Volatilidade futura relativa por quintil de q (os 3 estados nao separam)."""
    base = d.fwd10.abs().mean()
    qq = pd.qcut(d.st_tensegrity, 5, labels=False, duplicates="drop")
    return [dict(ambiente=name, quintil_q=int(k) + 1, q_medio=s.st_tensegrity.mean(),
                 vol_futura_rel=s.fwd10.abs().mean() / base) for k, s in d.groupby(qq)]


# --------------------------------------------------------------------------

def main():
    results, states, r2, quint = [], [], [], []
    datasets = []
    for k, (name, (gen, _)) in enumerate(ENVS.items()):
        for s in range(args.seeds):
            rng = np.random.default_rng(1000 * k + s)
            t, p = gen(rng, args.steps)
            datasets.append((name, s, t, p, name == "tempo_irregular"))
    for path in args.real:
        df = pd.read_csv(path)
        t = pd.to_datetime(df["date"]).astype("int64").to_numpy() / 1e9
        datasets.append(("real:" + Path(path).stem, 0, t, df["close"].to_numpy(float), True))

    for name, s, t, p, irr in datasets:
        d = build(t, p)
        res, d = evaluate_env(name, d, s, irr)
        results += res
        if s == 0:
            states += state_table(name, d)
            r2.append(dict(ambiente=name, dif_max_q=q_from_two_steps(d)))
            quint += q_quintis(name, d)
        print(f"  {name} semente {s}: {len(d)} janelas", flush=True)

    res = pd.DataFrame(results); res["acuracia"] = res.acertos / res.n
    res.to_csv(OUT / "ambientes_por_semente.csv", index=False)
    pd.DataFrame(states).to_csv(OUT / "ambientes_estados.csv", index=False)
    pd.DataFrame(r2).to_csv(OUT / "ambientes_q_2passos.csv", index=False)
    pd.DataFrame(quint).to_csv(OUT / "ambientes_q_quintis.csv", index=False)

    # Resumo: soma acertos de todas as sementes (IC de Wilson no total) e
    # desvio-padrao da acuracia entre sementes.
    g = res.groupby(["ambiente", "alvo", "features"], sort=False)
    summ = g.agg(acertos=("acertos", "sum"), n=("n", "sum"), dp=("acuracia", "std")).reset_index()
    summ["acuracia"] = summ.acertos / summ.n
    summ[["ic_baixo", "ic_alto"]] = summ.apply(lambda r: pd.Series(wilson(r.acertos, r.n)), axis=1)
    summ.to_csv(OUT / "ambientes_resumo.csv", index=False)

    for (env, alvo), part in summ.groupby(["ambiente", "alvo"], sort=False):
        chute = part[part.features == "Chute constante"].acuracia.iloc[0]
        print(f"\n{env} / {alvo}  (n_teste={int(part.n.iloc[0])}, chute {chute:.1%})")
        for _, r in part.iterrows():
            if r.features == "Chute constante": continue
            flag = "  <- acima do chute" if r.ic_baixo > chute else ""
            print(f"   {r.features:24s} {r.acuracia:6.1%} [{r.ic_baixo:.1%}, {r.ic_alto:.1%}] desvio {r.desvio:.1%}{flag}")
    print("\nEstados (semente 0):"); print(pd.DataFrame(states).to_string(index=False))
    print("\nDiferença máxima entre o q do motor e o q só com 2 passos:"); print(pd.DataFrame(r2).to_string(index=False))
    print("\nVolatilidade futura relativa por quintil de q (semente 0):")
    print(pd.DataFrame(quint).pivot(index="ambiente", columns="quintil_q", values="vol_futura_rel").round(2).to_string())


if __name__ == "__main__":
    main()
