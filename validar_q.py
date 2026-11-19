"""Os testes que o relatorio tensegrity_em_teste.html pede para validar o q.

  1. Janela inteira: as cinco metricas e o q em todos os 46 triangulos
     consecutivos da janela, resumidos em media, dispersao e inclinacao.
  2. Limites recalibrados: estados definidos por tercis do q medidos no treino,
     no lugar de 0,2 e 0,5.
  3. Diagonal: variante continua do q (assimetria e tensao medidas so nos dois
     vetores de movimento, sem o lado de fechamento que zera quando os passos
     sao iguais).

Mesmos ambientes, sementes, divisao temporal, modelos e alvos de ambientes.py.

uso: python validar_q.py <hb_connector dir> [--real CSV ...]
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

HB, REAIS = sys.argv[1], sys.argv[3:] if len(sys.argv) > 2 and sys.argv[2] == "--real" else []
sys.argv = ["ambientes.py", HB]
import ambientes as A  # noqa: E402
import compute_ta as C  # noqa: E402

OUT = Path(__file__).resolve().parent / "resultados"
W, H = A.WINDOW, A.H
PESOS = dict(rig=0.25, coer=0.20, assim=0.20, area=0.20, tens=0.15)


def n01(v):
    return np.clip(np.nan_to_num(v, nan=0.0), 0.0, 1.0)


def metricas(tw, pw):
    """Metricas de todos os triangulos consecutivos. tw, pw: (janelas, 48).
    Devolve dois dicts de arrays (janelas, 46): o do motor e a variante continua."""
    dt, dp = np.diff(tw, axis=1), np.diff(pw, axis=1)
    st = np.abs(dt).mean(axis=1, keepdims=True); st[st == 0] = 1.0
    sp = np.abs(dp).mean(axis=1, keepdims=True); sp[sp == 0] = 1.0
    dt, dp = dt / st, dp / sp
    x0, y0, x1, y1 = dt[:, :-1], dp[:, :-1], dt[:, 1:], dp[:, 1:]
    d20, d12 = np.hypot(x0, y0), np.hypot(x1, y1)
    d01 = np.hypot(x0 - x1, y0 - y1)
    media = (d01 + d12 + d20) / 3
    mx, mn = np.maximum.reduce([d01, d12, d20]), np.minimum.reduce([d01, d12, d20])
    deg = mn <= media * C.TNSG_LADO_DEGENERADO
    with np.errstate(divide="ignore", invalid="ignore"):
        assim = np.where(deg, 0.0, mx / mn - 1)
        cosang = np.clip((x0 * x1 + y0 * y1) / (d20 * d12), -1, 1)
        ang = np.where((d20 == 0) | (d12 == 0), 1.0, np.arccos(cosang))
        larg = np.maximum.reduce([0 * x0, x0, x1]) - np.minimum.reduce([0 * x0, x0, x1])
        alt = np.maximum.reduce([0 * y0, y0, y1]) - np.minimum.reduce([0 * y0, y0, y1])
        area = np.where((larg == 0) | (alt == 0), 0.0, np.abs(x0 * y1 - x1 * y0) / 2 / (larg * alt))
        tens = np.where(deg, 0.0, (abs(d01 - media) + abs(d12 - media) + abs(d20 - media)) / 3)
        tens = np.where(media > 0, tens / media, 0.0)
        # Variante continua: so os dois vetores de movimento.
        lo, hi = np.minimum(d12, d20), np.maximum(d12, d20)
        assim_c = np.where(lo == 0, 0.0, hi / lo - 1)
        tens_c = np.where(hi == 0, 0.0, (hi - lo) / (hi + lo))
    m = dict(rig=n01((math.pi - ang) / C.TNSG_RIGIDEZ_MAX),
             coer=n01(np.minimum(ang, math.pi - ang) / C.TNSG_COERENCIA_MAX),
             assim=n01(assim / C.TNSG_ASSIMETRIA_MAX), area=n01(area / C.TNSG_AREA_MAX),
             tens=n01(tens / C.TNSG_TENSAO_MAX))
    c = dict(m, assim=n01(assim_c / C.TNSG_ASSIMETRIA_MAX), tens=n01(tens_c / C.TNSG_TENSAO_MAX))
    for d in (m, c):
        d["q"] = sum(PESOS[k] * d[k] for k in PESOS)
    return m, c


def resumo(d, pre):
    """Media, dispersao e inclinacao de cada metrica ao longo da janela."""
    i = np.arange(d["q"].shape[1]) - (d["q"].shape[1] - 1) / 2
    f = {}
    for k, v in d.items():
        f[f"{pre}{k}_media"] = v.mean(axis=1)
        f[f"{pre}{k}_dp"] = v.std(axis=1)
        f[f"{pre}{k}_incl"] = (v - v.mean(axis=1, keepdims=True)) @ i / (i @ i)
    f[f"{pre}q_ultimo"] = d["q"][:, -1]
    for k in PESOS:
        f[f"{pre}{k}_ultimo"] = d[k][:, -1]
    return f


def build(t, p, stride):
    ends = np.arange(W - 1, len(p) - H, stride)
    tw = sliding_window_view(t, W)[ends - W + 1]
    pw = sliding_window_view(p, W)[ends - W + 1]
    m, c = metricas(tw, pw)
    d = pd.DataFrame({"end": ends, **resumo(m, "m_"), **resumo(c, "c_")})
    d = d.join(pd.DataFrame([{**A.last_steps(t, p, e), **A.classic(t, p, e)} for e in ends]))
    d["fwd1"] = np.log(p[ends + 1] / p[ends]); d["fwd10"] = np.log(p[ends + H] / p[ends])
    # Conferencia: o q do ultimo triangulo tem de bater com o do motor.
    motor = [C.calcular_metricas_estruturais(C.Ponto(r.u_t, r.u_p), C.Ponto(r.v_t, r.v_p)).q_tensegridade
             for r in d.itertuples()]
    dif = float(np.abs(np.array(motor) - d.m_q_ultimo).max())
    assert dif < 1e-9, f"q vetorizado difere do motor: {dif}"
    n = len(d); d["split"] = "test"
    d.loc[: int(0.6 * n) - 1, "split"] = "train"; d.loc[int(0.6 * n): int(0.8 * n) - 1, "split"] = "valid"
    gap = math.ceil(H / stride) + math.ceil(W / stride)
    for b in (int(0.6 * n), int(0.8 * n)):
        d = d.drop(index=range(max(0, b - gap), b), errors="ignore")
    return d.reset_index(drop=True)


def rompimento_rotulado(rng, n):
    """Mesmo gerador de ambientes.g_consolidacao_rompimento, guardando o regime
    de cada passo: 0 canal, 1 rompimento, 2 tendencia."""
    logp = math.log(100.0); out = np.empty(n); lab = np.empty(n, int); i = 0
    while i < n:
        lvl = logp
        for _ in range(int(rng.geometric(1 / 60))):
            if i >= n: break
            logp += -0.15 * (logp - lvl) + rng.normal(0, 3e-4); out[i] = logp; lab[i] = 0; i += 1
        sgn = rng.choice([-1, 1])
        for _ in range(int(rng.geometric(1 / 8))):
            if i >= n: break
            logp += sgn * 2.5e-3 + rng.normal(0, 2e-3); out[i] = logp; lab[i] = 1; i += 1
        for _ in range(int(rng.geometric(1 / 80))):
            if i >= n: break
            logp += sgn * 3e-4 + rng.normal(0, 8e-4); out[i] = logp; lab[i] = 2; i += 1
    return np.exp(out), lab


def cols(pre, sufixos):
    return [f"{pre}{k}_{s}" for k in ["q", *PESOS] for s in sufixos]


def avaliar(name, seed, d, irr):
    d = d.dropna().copy()
    med = d[d.split == "train"].fwd10.abs().median()
    d["dir_h1"] = (d.fwd1 > 0).astype(int); d["dir_h10"] = (d.fwd10 > 0).astype(int)
    d["vol_h10"] = (d.fwd10.abs() > med).astype(int)
    tr, va, te = (d[d.split == s] for s in ("train", "valid", "test"))
    cl = ["ret_lag1", "ret_lag2", "ret_lag3", "ret_lag4", "ret_lag5", "momentum", "volatilidade",
          "rsi14", "zscore", "autocorr1", "hurst"] + (["dt_medio", "dt_ultimo"] if irr else [])
    jan = cols("m_", ["media", "dp", "incl", "ultimo"])
    sets = {"2 últimos passos": ["u_p", "v_p"] + (["u_t", "v_t"] if irr else []),
            "q do motor (último triângulo)": cols("m_", ["ultimo"]),
            "Janela inteira": jan,
            "Janela inteira, q contínuo": cols("c_", ["media", "dp", "incl", "ultimo"]),
            "Clássicas": cl,
            "Clássicas + janela inteira": cl + jan}
    out = []
    for y in ("dir_h1", "dir_h10", "vol_h10"):
        g = int(tr[y].mean() >= 0.5)
        out.append(dict(ambiente=name, seed=seed, alvo=y, features="Chute constante",
                        acertos=int((te[y] == g).sum()), n=len(te)))
        for s, cs in sets.items():
            cs = [c for c in cs if tr[c].std() > 0]
            kind = max((A.fit_score(tr, va, cs, y, m)[0], m) for m in ("logistica", "boosting"))[1]
            k, n = A.fit_score(tr, te, cs, y, kind)
            out.append(dict(ambiente=name, seed=seed, alvo=y, features=s, acertos=k, n=n))
    # Estados por tercis do treino, medidos no teste.
    te = te.copy()
    for sc in ("m_q_ultimo", "m_q_media", "c_q_media"):
        a, b = tr[sc].quantile([1 / 3, 2 / 3])
        te["est_" + sc] = np.where(te[sc] < a, 0, np.where(te[sc] < b, 1, 2)) if b > a else 1
    te["ambiente"] = name
    return out, te


def main():
    dados = []
    for k, (name, (gen, _)) in enumerate(A.ENVS.items()):
        for s in range(5):
            rng = np.random.default_rng(1000 * k + s)
            t, p = gen(rng, 64000); lab = None
            if name == "consolidacao_rompimento":
                p2, lab = rompimento_rotulado(np.random.default_rng(1000 * k + s), 64000)
                assert np.array_equal(p, p2)
            dados.append((name, s, t, p, name == "tempo_irregular", 16, lab))
    for i, path in enumerate(REAIS):
        df = pd.read_csv(path)
        t = pd.to_datetime(df["date"]).astype("int64").to_numpy() / 1e9
        dados.append(("reais", i, t, df["close"].to_numpy(float), True, 10, None))

    res, testes = [], []
    for name, s, t, p, irr, stride, lab in dados:
        d = build(t, p, stride)
        if lab is not None:
            d["regime"] = lab[d.end]
            d["rompe_em_10"] = [int((lab[e + 1: e + H + 1] == 1).any()) for e in d.end]
        r, te = avaliar(name, s, d, irr)
        res += r; testes.append(te)
        print(f"  {name} {s}: {len(d)} janelas", flush=True)

    res = pd.DataFrame(res)
    g = res.groupby(["ambiente", "alvo", "features"], sort=False)[["acertos", "n"]].sum().reset_index()
    g["acuracia"] = g.acertos / g.n
    g[["ic_baixo", "ic_alto"]] = g.apply(lambda r: pd.Series(A.wilson(r.acertos, r.n)), axis=1)
    g.to_csv(OUT / "validacao_q_acuracia.csv", index=False)
    te = pd.concat(testes, ignore_index=True)
    te["mov"] = te.fwd10.abs() / te.groupby("ambiente").fwd10.transform(lambda x: x.abs().mean())

    print("\n=== 1. Acerto no teste (soma das sementes; * = IC 95% inteiro acima do chute) ===")
    for (env, alvo), part in g.groupby(["ambiente", "alvo"], sort=False):
        chute = part[part.features == "Chute constante"].acuracia.iloc[0]
        print(f"\n{env} / {alvo}  n={int(part.n.iloc[0])}  chute {chute:.1%}")
        for r in part.itertuples():
            if r.features != "Chute constante":
                print(f"   {r.features:32s} {r.acuracia:6.1%} [{r.ic_baixo:.1%}, {r.ic_alto:.1%}]"
                      f"{' *' if r.ic_baixo > chute else ''}")

    print("\n=== 2a. q médio da janela com os limites atuais (0,2 e 0,5) ===")
    lim = te.groupby("ambiente", sort=False).m_q_media.agg(
        minimo="min", maximo="max",
        consolidacao=lambda x: (x < C.HB_TA_TNSG_CONSOLIDACAO).mean(),
        estavel=lambda x: ((x >= C.HB_TA_TNSG_CONSOLIDACAO) & (x < C.HB_TA_TNSG_ESTAVEL)).mean(),
        instavel=lambda x: (x >= C.HB_TA_TNSG_ESTAVEL).mean())
    print(lim.round(3).to_string())

    print("\n=== 2b. Estados por tercis do treino: movimento nos 10 passos seguintes (1,00 = média) ===")
    linhas = []
    for sc, nome in [("m_q_ultimo", "q do motor"), ("m_q_media", "q médio da janela"),
                     ("c_q_media", "q contínuo médio")]:
        tab = te.groupby(["ambiente", "est_" + sc], sort=False).mov.agg(["mean", "size"]).reset_index()
        tab.columns = ["ambiente", "estado", "mov_rel", "n"]; tab["medida"] = nome
        linhas.append(tab)
    est = pd.concat(linhas); est.to_csv(OUT / "validacao_q_estados.csv", index=False)
    piv = est.pivot_table(index=["medida", "ambiente"], columns="estado", values="mov_rel", sort=False)
    piv.columns = ["baixo", "médio", "alto"][: len(piv.columns)]
    print(piv.round(2).to_string())

    print("\n=== 2c. Correlação de Spearman com o tamanho do movimento seguinte ===")
    sp = te.groupby("ambiente", sort=False).apply(lambda x: pd.Series({
        "q do motor": x.m_q_ultimo.corr(x.fwd10.abs(), method="spearman"),
        "q médio da janela": x.m_q_media.corr(x.fwd10.abs(), method="spearman"),
        "q contínuo médio": x.c_q_media.corr(x.fwd10.abs(), method="spearman"),
        "volatilidade da janela": x.volatilidade.corr(x.fwd10.abs(), method="spearman"),
        "n": len(x)}))
    sp.to_csv(OUT / "validacao_q_spearman.csv"); print(sp.round(3).to_string())

    print("\n=== 2d. Ambiente de rompimento: o que há em cada estado (tercis do q médio da janela) ===")
    cr = te[te.ambiente == "consolidacao_rompimento"]
    for sc, nome in [("m_q_media", "q médio da janela"), ("c_q_media", "q contínuo médio")]:
        tab = cr.groupby("est_" + sc).agg(n=("regime", "size"), canal=("regime", lambda x: (x == 0).mean()),
                                          rompimento=("regime", lambda x: (x == 1).mean()),
                                          tendencia=("regime", lambda x: (x == 2).mean()),
                                          rompe_em_10=("rompe_em_10", "mean"))
        print(nome); print(tab.round(3).to_string())
    print(f"base: canal {(cr.regime == 0).mean():.3f}  rompimento {(cr.regime == 1).mean():.3f}  "
          f"tendência {(cr.regime == 2).mean():.3f}  rompe em 10 passos {cr.rompe_em_10.mean():.3f}")

    print("\n=== 3. Salto na diagonal (passo anterior = 1, tempo uniforme) ===")
    for v in (1.0, 1.001, 1.1, 2.0, -1.0):
        m, c = metricas(np.array([[0.0, 1, 2] + [3] * 45]) * 0 + np.arange(48.0),
                        np.cumsum(np.r_[0.0, [1.0] * 45, 1.0, v])[None, :])
        print(f"  último passo = {v:6.3f}   q do motor {m['q'][0, -1]:.3f}   q contínuo {c['q'][0, -1]:.3f}")


main()
