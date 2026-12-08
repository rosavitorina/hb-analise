# Tensegrity versus indicadores clássicos

Comparação das features Tensegrity do `rootmese/hb` com indicadores clássicos
(retornos recentes, momentum, volatilidade, RSI, z-score, autocorrelação e
expoente de Hurst), usando o dataset sintético do próprio hb.

## Como rodar

```
python -m venv venv
venv\Scripts\pip install -r requirements.txt
venv\Scripts\python compare_features.py C:\Users\PC\projetos\hb\hb_connector resultados
venv\Scripts\python vol_test.py C:\Users\PC\projetos\hb\hb_connector
```

`compare_features.py` regenera os preços com as mesmas sementes do
`make_dataset.py` e para se eles não baterem com o dataset publicado. Depois
calcula os indicadores clássicos na mesma janela de 48 cotações de cada linha.
O modelo (logístico ou boosting) é escolhido na validação e avaliado uma vez no
teste, com intervalo de confiança de Wilson a 95%.

`vol_test.py` troca o alvo: em vez da direção, tenta prever se o movimento dos
próximos 10 passos será maior que a mediana do treino.

## Resultados

- `resultados/comparacao_completa.csv`: direção em h1, h10 e h60, por regime e conjunto de features.
- `resultados/volatilidade.txt`: teste de volatilidade futura.

## Resumo

- O 99,3% do `bid_ask_bounce` em h1 também é alcançado por um chute fixo: 99% dos rótulos de teste são "sobe".
- No `momentum`, o ganho do Tensegrity vem do `st_ymax_t`, que tem correlação de 0,993 com o último retorno. Sem ele, o resultado fica igual ao chute. O último retorno sozinho acerta 61,8%.
- No `random_walk`, nenhum conjunto passa do chute, o que indica que não há vazamento de rótulo.
- Volatilidade futura no `vol_cluster`: Tensegrity 57,8% contra 55,1% do chute. A diferença está dentro da margem de erro.
- Cada teste tem 301 janelas (margem de cerca de ±5,6 pontos) e foram feitas cerca de 120 comparações. Os dados são sintéticos.

## Validação do q (`validar_q.py`)

Três testes pedidos pelo `tensegrity_em_teste.html`: janela inteira (46
triângulos), limites recalibrados por tercis do q no treino e uma variante
contínua do q. Rodado nos 5 ambientes sintéticos (5 sementes cada) e em dados
reais diários (AAPL, BTCUSD, EURUSD, MSFT, SPY; 495 janelas de teste).

```
venv\Scripts\python validar_q.py C:\Users\PC\projetos\hb\hb_connector --real dados_reais\AAPL_diario.csv dados_reais\BTCUSD_diario.csv dados_reais\EURUSD_diario.csv dados_reais\MSFT_diario.csv dados_reais\SPY_diario.csv
```

Resultados em `resultados/validacao_q.txt` e `resultados/validacao_q_*.csv`.

### Conclusões

- **Direção:** o q do motor não prevê. Fica em 49–51% nos ambientes
  sintéticos, igual ao chute. Onde há sinal de direção (momentum, reversão,
  rompimento), quem acerta são os dois últimos passos e os indicadores
  clássicos; no rompimento a 10 passos, 72% contra 49% do q.
- **Dados reais:** no teste de 1 passo o q acerta 57,0% contra 53,5% do chute,
  mas o intervalo de 95% ([52,6%; 61,3%]) inclui o chute. Em 10 passos e em
  volatilidade, nenhum conjunto de features supera o chute. Com 495 janelas, a
  margem é de cerca de ±4,4 pontos e foram feitas dezenas de comparações:
  não há evidência de que o q preveja algo em dados reais.
- **Volatilidade (sintético):** só no ambiente de rompimento a janela inteira
  chega a 62% contra 51% do chute. Falta confirmar se isso é próprio do
  Tensegrity ou se as clássicas fazem o mesmo nesse alvo.
- **Descontinuidade:** o q do motor salta de 0,25 para 0,55 quando o último
  passo vai de 1,000 para 1,001 (degenerescência do lado de fechamento). O q
  contínuo corrige isso, sem ganho de previsão.
- **Ressalvas:** cerca de 120 comparações sem correção para múltiplos testes;
  alguns asteriscos isolados são esperados por acaso.

### O que falta

- Mais janelas reais (mais ativos, ou janelas com sobreposição controlada) para
  estreitar os intervalos.
- Comparar clássicas × Tensegrity no alvo de volatilidade do ambiente de
  rompimento.
- Correção para comparações múltiplas.

## Treino XGBoost no EUR/USD tick a tick (`treino_xgb.py`)

Alvos de direção e volatilidade e treino XGBoost sobre 1,28 milhão de cotações
reais, comparando Tensegrity, 2 últimos passos e indicadores clássicos.
Relatório em [`relatorio_xgb.md`](relatorio_xgb.md).

```
venv\Scripts\python treino_xgb.py C:\Users\PC\projetos\hb\hb_connector
```
