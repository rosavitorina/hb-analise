# Treino XGBoost com a Tensegrity no EUR/USD tick a tick

Rodado em 08/12/2026 com `treino_xgb.py`. Saída completa em
`resultados/xgb/saida_completa.txt` e tabela em `resultados/xgb/resultados.csv`.

## Resumo

- **Direção do preço:** há um sinal fraco no passo seguinte (AUC 0,59 a 0,62), e
  ele já aparece só com os 2 últimos passos. A Tensegrity fica um pouco abaixo
  dessa base. Em 10 e 60 passos, todos os conjuntos ficam perto do chute.
- **Volatilidade:** é onde existe sinal de verdade. Os indicadores clássicos
  chegam a AUC 0,72 (10 passos) e 0,76 (60 passos). A Tensegrity chega a 0,64 e
  0,67.
- **Ponto a favor da Tensegrity:** na volatilidade em 60 passos ela supera a
  base dos 2 últimos passos (0,671 contra 0,634, diferença entre +0,021 e
  +0,055). É o único alvo em que isso acontece.
- **Tensegrity + clássicos:** fica de 0,000 a 0,005 de AUC acima dos clássicos
  sozinhos. Essa diferença não teve margem de erro calculada e é pequena perto
  das margens de cada conjunto.

Conclusão: neste mês de dados, a Tensegrity não prevê direção melhor do que os
2 últimos passos, e na volatilidade ela tem sinal, mas menos do que indicadores
clássicos simples calculados na mesma janela.

## O que foi feito

| Item | Escolha |
|---|---|
| Dados | `Features/eurusd_forex_converted.tsv` do hb: EUR/USD, dezembro de 2025, 1.283.104 cotações |
| Features de Tensegrity | `tensegrid_compute_ta()` do `compute_ta.py` do hb, janela de 48 cotações, 1.283.057 janelas |
| Colunas usadas | as 11 que sobram do CSV do `hb_console` sem metadados e duplicatas |
| Split | temporal 60/20/20, com folga de 108 cotações (janela + maior horizonte) nas fronteiras |
| Tamanhos | treino 769.690, validação 256.491, teste 256.600 |
| Modelo | XGBoost 3.x, `binary:logistic`, eta 0,1, profundidade 4, até 400 rounds, parada pela validação |
| Margem de erro | bootstrap por blocos de 5.000 cotações no teste, 200 reamostragens, IC de 95% |

### Alvos

Seguem a seção 6.3 do `features_documentation.md` do hb.

- `dir_hN`: 1 se o preço médio N cotações à frente é maior que o atual
  (N = 1, 10, 60).
- `vol_hN`: 1 se o desvio padrão dos próximos N retornos passa da mediana do
  treino (N = 10, 60).

O alvo de mudança de estado não foi feito: com os limiares atuais, 92% das
janelas ficam em "instável" e "consolidação" nunca ocorre.

### Conjuntos de features

| Conjunto | Colunas |
|---|---|
| 2 últimos passos (base) | 2 últimos retornos e 2 últimos intervalos de tempo |
| Tensegrity | `g_sin`, `g_tensegrity`, `st_grad`, `st_sin`, `st_tensegrity`, `st_v_grad`, `st_y0`, `st_y1`, `st_ymax`, `st_ymin`, `st_ymax_t` |
| Clássicas | 5 últimos retornos, momentum, volatilidade, RSI 14, z-score, autocorrelação e 2 intervalos de tempo |
| Tensegrity + Clássicas | os dois juntos |

## Resultados no teste

AUC 0,5 equivale a chute. "Vs base" é o IC de 95% da diferença de AUC para os
2 últimos passos; quando o intervalo não inclui zero, a diferença é
distinguível do acaso neste teste.

### Direção em 1 passo (chute fixo acerta 50,5%)

| Features | Acerto | AUC [IC 95%] | Vs base |
|---|---|---|---|
| 2 últimos passos | 57,1% | 0,599 [0,587; 0,610] | |
| Tensegrity | 56,4% | 0,593 [0,582; 0,603] | [-0,009; -0,001] |
| Clássicas | 58,5% | 0,619 [0,609; 0,627] | [+0,009; +0,032] |
| Tensegrity + Clássicas | 58,7% | 0,624 [0,613; 0,632] | [+0,013; +0,038] |

### Direção em 10 passos (chute fixo acerta 52,9%)

| Features | Acerto | AUC [IC 95%] | Vs base |
|---|---|---|---|
| 2 últimos passos | 53,1% | 0,522 [0,517; 0,528] | |
| Tensegrity | 52,9% | 0,519 [0,511; 0,525] | [-0,009; +0,001] |
| Clássicas | 53,3% | 0,530 [0,522; 0,540] | [-0,001; +0,020] |
| Tensegrity + Clássicas | 53,3% | 0,530 [0,522; 0,540] | [-0,001; +0,019] |

### Direção em 60 passos (chute fixo acerta 48,5%)

| Features | Acerto | AUC [IC 95%] | Vs base |
|---|---|---|---|
| 2 últimos passos | 51,0% | 0,508 [0,502; 0,515] | |
| Tensegrity | 50,2% | 0,507 [0,502; 0,512] | [-0,010; +0,007] |
| Clássicas | 51,0% | 0,508 [0,499; 0,518] | [-0,010; +0,009] |
| Tensegrity + Clássicas | 51,0% | 0,511 [0,502; 0,522] | [-0,007; +0,012] |

### Volatilidade em 10 passos (chute fixo acerta 52,0%)

| Features | Acerto | AUC [IC 95%] | Vs base |
|---|---|---|---|
| 2 últimos passos | 59,9% | 0,637 [0,616; 0,656] | |
| Tensegrity | 60,4% | 0,640 [0,627; 0,650] | [-0,009; +0,016] |
| Clássicas | 65,9% | 0,715 [0,689; 0,739] | [+0,071; +0,085] |
| Tensegrity + Clássicas | 66,2% | 0,718 [0,691; 0,743] | [+0,074; +0,087] |

### Volatilidade em 60 passos (chute fixo acerta 52,9%)

| Features | Acerto | AUC [IC 95%] | Vs base |
|---|---|---|---|
| 2 últimos passos | 59,4% | 0,634 [0,612; 0,653] | |
| Tensegrity | 62,6% | 0,671 [0,655; 0,688] | [+0,021; +0,055] |
| Clássicas | 69,3% | 0,755 [0,726; 0,781] | [+0,107; +0,134] |
| Tensegrity + Clássicas | 69,6% | 0,759 [0,732; 0,786] | [+0,112; +0,138] |

## Quais features da Tensegrity o modelo usa

As três com mais ganho em cada modelo só de Tensegrity:

| Alvo | Features |
|---|---|
| `dir_h1` | `st_ymax_t`, `st_v_grad`, `st_grad` |
| `dir_h10` | `st_ymax_t`, `st_ymin`, `st_v_grad` |
| `dir_h60` | `st_ymax_t`, `st_y0`, `st_y1` |
| `vol_h10` | `st_ymax_t`, `st_y1`, `st_sin` |
| `vol_h60` | `st_ymax_t`, `st_y1`, `st_sin` |

A primeira é sempre `st_ymax_t`, que é o último passo de preço escalado pela
janela. O quociente `st_tensegrity` não aparece entre as três em nenhum alvo.
Na volatilidade entra o torque ponderado `st_y1`, que é calculado sobre a
janela inteira; isso combina com a Tensegrity superar a base justamente em
`vol_h60`.

## Leitura (interpretação nossa)

- O sinal de direção em 1 passo provavelmente é microestrutura: o preço médio
  de cotações consecutivas tende a voltar. Um AUC de 0,60 nesse alvo não
  significa lucro, porque o teste não considera o spread.
- A Tensegrity do último triângulo é função dos 2 últimos passos escalados,
  então é esperado que ela não passe da base em direção. O que ela tem a mais
  é o torque, que olha a janela inteira.
- Os clássicos ganham na volatilidade porque incluem a volatilidade recente da
  janela, que é um bom previsor da volatilidade seguinte.

## Limitações

- Um ativo e um mês. O teste são os últimos 20% de dezembro de 2025, período de
  fim de ano.
- 20 comparações sem correção para múltiplos testes.
- Hiperparâmetros iguais para todos os conjuntos, sem ajuste fino.
- A diferença entre "Tensegrity + Clássicas" e "Clássicas" não teve IC próprio.
- As features vêm do `compute_ta.py`. Nele, o q do último triângulo ainda usa os
  pesos antigos (rigidez 0,25), enquanto o `BENCHMARK.md` do hb fala em 0,10.
  Como o modelo recebe também as cinco métricas separadas, o efeito disso no
  resultado deve ser pequeno, mas não foi medido. Não comparamos com o CSV
  gerado pelo `hb_console` em C.
- Um teste preliminar com as primeiras 60 mil cotações deu a Tensegrity abaixo
  da base em volatilidade. A rodada completa não confirmou isso.

## Próximos passos sugeridos

1. Acrescentar features de janela inteira à Tensegrity (o torque é a única
   hoje) e repetir o teste de volatilidade.
2. Rodar em outros meses e ativos para ver se `vol_h60` se mantém.
3. Calcular o IC de "Tensegrity + Clássicas" contra "Clássicas".
4. Se o alvo passar a ser volatilidade, trocar o stub do `hb_predictor` por um
   modelo desse alvo, não de direção.

## Como reproduzir

```
venv\Scripts\pip install -r requirements.txt
venv\Scripts\python treino_xgb.py C:\Users\PC\projetos\hb\hb_connector
```

A primeira rodada calcula as features (cerca de 4 minutos em 4 núcleos) e
guarda em `dados_reais/`; o treino leva cerca de 20 minutos. Com
`--max-ticks 60000` roda em 2 minutos.

Os modelos só de Tensegrity são salvos em `resultados/xgb/modelos/` no formato
JSON nativo do XGBoost, que é o formato que o `hb_training` do hb lê. Eles não
vão para o repositório e não foram testados no `hb_training`.
