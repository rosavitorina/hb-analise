"""Baixa historico de cotacoes da FMP e salva em CSV, para testar a Tensegrity
com dados reais.

A chave vem de FMP_API_KEY no ambiente ou de uma linha FMP_API_KEY=... em
hb-analise/.env ou hb-ctb/.env. Ela nunca e impressa.

uso:
  python fetch_fmp.py AAPL SPY BTCUSD                 # diario, ~5 anos
  python fetch_fmp.py AAPL --intervalo 5min --dias 60 # intradiario

Saida: dados_reais/<SIMBOLO>_<intervalo>.csv com date,open,high,low,close,volume
em ordem cronologica (o formato que ambientes.py --real le).
"""

import argparse
import csv
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "https://financialmodelingprep.com/stable"


def api_key():
    if os.getenv("FMP_API_KEY"):
        return os.environ["FMP_API_KEY"].strip()
    for env in (HERE / ".env", HERE.parent / "hb-ctb" / ".env"):
        if env.exists():
            for line in env.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith(("FMP_API_KEY=", "MY_FMP_KEY=")):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    sys.exit("FMP_API_KEY nao encontrada. Crie hb-analise/.env com a linha FMP_API_KEY=sua_chave")


def get(path, **params):
    params["apikey"] = api_key()
    url = f"{BASE}/{path}?{urllib.parse.urlencode(params)}"
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:  # a URL tem a chave: nao imprimir e.url
        raise RuntimeError(f"HTTP {e.code} em {path} ({params.get('symbol')}); "
                           "402/403 costuma ser endpoint fora do plano") from None
    if isinstance(data, dict) and ("Error Message" in data or "error" in data):
        raise RuntimeError(f"{path}: {data.get('Error Message') or data.get('error')}")
    return data


def diario(symbol, anos):
    de = (date.today() - timedelta(days=365 * anos)).isoformat()
    data = get("historical-price-eod/full", symbol=symbol, **{"from": de})
    rows = data if isinstance(data, list) else data.get("historical", [])
    return [dict(date=r["date"], open=r["open"], high=r["high"], low=r["low"],
                 close=r["close"], volume=r.get("volume", 0)) for r in rows]


def intradiario(symbol, intervalo, dias):
    rows, fim = [], date.today()
    inicio_total = fim - timedelta(days=dias)
    while fim > inicio_total:  # pedacos de 30 dias, a API limita cada chamada
        ini = max(inicio_total, fim - timedelta(days=30))
        rows += get(f"historical-chart/{intervalo}", symbol=symbol,
                    **{"from": ini.isoformat(), "to": fim.isoformat()})
        fim = ini - timedelta(days=1)
    return [dict(date=r["date"], open=r["open"], high=r["high"], low=r["low"],
                 close=r["close"], volume=r.get("volume", 0)) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("simbolos", nargs="+")
    ap.add_argument("--intervalo", default="diario", help="diario, 1min, 5min, 15min, 30min, 1hour")
    ap.add_argument("--dias", type=int, default=60, help="intradiario: quantos dias para tras")
    ap.add_argument("--anos", type=int, default=5, help="diario: quantos anos para tras")
    a = ap.parse_args()
    out = HERE / "dados_reais"; out.mkdir(exist_ok=True)
    for s in a.simbolos:
        try:
            rows = diario(s, a.anos) if a.intervalo == "diario" else intradiario(s, a.intervalo, a.dias)
        except RuntimeError as e:
            print(f"{s}: falhou: {e}"); continue
        rows = sorted({r["date"]: r for r in rows}.values(), key=lambda r: r["date"])
        path = out / f"{s}_{a.intervalo}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["date", "open", "high", "low", "close", "volume"])
            w.writeheader(); w.writerows(rows)
        print(f"{s}: {len(rows)} linhas -> {path}")


if __name__ == "__main__":
    main()
