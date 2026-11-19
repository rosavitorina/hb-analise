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
