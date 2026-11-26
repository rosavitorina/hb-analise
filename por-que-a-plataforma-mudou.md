# Por que o hb-ctb mudou

Data: 26/11/2026. Site: https://hb-t8z4.onrender.com (repositório `rosavitorina/hb-ctb`).

## Resumo

O hb-ctb nasceu para mostrar o estado Tensegrity e o quociente `q` do motor
do `rootmese/hb`, com a ideia de que eles ajudariam a prever o mercado. Os testes
deste repositório mostraram que o `q` não prevê nada além do que um chute fixo
ou indicadores simples já preveem. Por isso o site deixou o `q` de lado, por
enquanto, e virou uma plataforma **só de consulta** de dados financeiros.

## O que os testes mostraram

Os números abaixo vêm de `README.md` e de `resultados/` (`validacao_q.txt`,
`ambientes.txt`, `ambientes_estados.csv`, `ambientes_q_2passos.csv` e a pasta
`resultados/reais/`).

1. **O `q` é uma conta dos 2 últimos passos de preço.** Recalculando o `q` só
   com os dois últimos passos, a diferença máxima para o `q` do motor foi de
   cerca de 10⁻¹¹ nos ambientes sintéticos e 10⁻¹³ nos dados reais, ou seja,
   igual até o erro de arredondamento. A janela de 48 cotações não entra no
   resultado.
2. **Quase tudo cai em "instável".** Com os limites atuais (0,2 e 0,5), 100% das
   janelas ficam em "instável" em cinco dos seis ambientes sintéticos e 96,6%
   no sexto (tempo irregular). Nos dados reais diários (AAPL, BTCUSD, EURUSD,
   MSFT e SPY) ficam entre 99,4% e 100%. O `q` médio da janela fica entre 0,57
   e 0,68 em todos os casos, sempre acima de 0,5. Um estado que quase nunca
   muda não informa nada.
3. **Direção do preço:** nos ambientes sintéticos o `q` acerta de 49% a 51%,
   igual ao chute. Onde existe sinal (momentum, reversão, rompimento), quem
   acerta são os dois últimos passos e os indicadores clássicos. No rompimento,
   10 passos à frente: clássicos 72,2%, `q` 48,9%, chute 47,6%.
4. **Dados reais** (495 janelas de teste):
   - 1 passo: `q` 57,0% contra 53,5% do chute, mas o intervalo de 95%
     ([52,6%; 61,3%]) inclui o chute;
   - 10 passos: `q` 55,6% contra 55,8% do chute;
   - volatilidade em 10 passos: `q` 47,5%, abaixo do chute (60,6%).

   Com cerca de 120 comparações sem correção, um acerto isolado como o de 1
   passo é esperado por acaso.
5. **Volatilidade no ambiente de rompimento:** a janela inteira da Tensegrity
   chega a 62,3% (chute 50,9%), mas os indicadores clássicos chegam a 71,0%
   no mesmo alvo. Então nem esse caso é mérito próprio da Tensegrity.
6. **Descontinuidade:** o `q` do motor salta de 0,25 para 0,55 quando o último
   passo vai de 1,000 para 1,001. A versão contínua do `q` corrige o salto, mas
   não melhora a previsão.

Ressalvas: os ambientes são sintéticos e os dados reais são diários, de cinco
ativos (o plano da FMP usado não tem dados intradiários). Pode existir algum
uso do `q` que não testamos. Por enquanto, porém, não há evidência de que ele
preveja direção ou volatilidade.

## O que foi aproveitado do projeto do pai

- O **Broker monitor** e o painel da Tensegrity (estado, `q` e limites 0,2 e
  0,5 do `hb_connector_api.h`) continuam no site, sem mudanças, em
  **Mais → Arquivo**. Também continuam o encaminhador `scripts/hb_forwarder.py`
  e o simulador `scripts/mock_hb_monitor.py`. Se o motor mudar e o `q` passar
  nos testes, dá para trazer o painel de volta.
- Ficaram também o backend em FastAPI, o login com Google (sem MongoDB) e a
  integração com a FMP, que agora é o primeiro provedor da plataforma nova.
- O repositório `rootmese/hb` não foi alterado.

## O que a plataforma nova faz

- **Busca de ativos** em duas fontes: FMP (ações e ETFs dos EUA, índices,
  câmbio e cripto) e CoinGecko (criptomoedas, sem chave).
- **Lista pessoal** salva no navegador, com preço, variação do dia, posição
  do preço entre a mínima e a máxima do dia, ordem por maiores altas e quedas,
  e uma faixa de cotações correndo no topo.
- **Página do ativo:** preço, gráfico diário de 1 mês até o histórico máximo,
  em linha ou candles, com médias móveis de 20 e 50 dias e volume. Ao passar o
  dedo ou o mouse no gráfico aparecem o fechamento e a variação de cada dia.
  Mostra ainda os dados do dia, as faixas do dia e de 52 semanas, o desempenho
  em 1 semana, 1, 3 e 6 meses, no ano e em 1 ano, a volatilidade anual, a maior
  queda e o perfil da empresa ou da moeda.
- **Comparação** de até 5 ativos, mesmo de fontes diferentes: todos partem de
  0% no mesmo dia. Mostra o ranking de retorno, a volatilidade, a maior queda
  e a correlação dos retornos diários.
- Funciona no celular, com abas embaixo da tela.
- Para incluir outra API, basta escrever um provedor novo em
  `app/market/` seguindo a interface comum.

## O que ela não faz

- Não compra, não vende e não dá recomendação de investimento.
- Não tem dados intradiários: o plano atual da FMP só tem dados diários (o
  intradiário responde HTTP 402). Ações fora dos EUA, como PETR4.SA, também
  ficam fora desse plano.
- A CoinGecko sem chave só fornece o último ano de histórico.
- As cotações não atualizam sozinhas por padrão, para não gastar a cota
  diária das APIs. Há uma opção em **Mais** para atualizar a cada minuto.
- Não usa o `q` nem a Tensegrity em nenhuma tela de mercado.
