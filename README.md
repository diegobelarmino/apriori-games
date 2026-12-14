# Apriori nos games: regras existem, associações não

[![CI](https://github.com/diegobelarmino/apriori-games/actions/workflows/ci.yml/badge.svg)](https://github.com/diegobelarmino/apriori-games/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![mlxtend](https://img.shields.io/badge/mlxtend-0.23%2B-orange.svg)](https://rasbt.github.io/mlxtend/)

Análise de regras de associação com **Apriori** sobre 10.000 compras de games:
EDA, matriz de cestas, itemsets, regras por confiança/lift/convicção, teste nulo
que preserva o tamanho da cesta, validação em holdout e leitura para o negócio.

Desafio da jornada de Machine Learning da
[Rocketseat](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-apriori).
Dataset oficial do repositório
[`rocketseat-education/Desenvolvimento-de-IA`](https://github.com/rocketseat-education/Desenvolvimento-de-IA/tree/main/ia-para-produtos-desafio-apriori).

## O achado principal

A resolução oficial roda Apriori com `min_support = 0,35` e encontra **173
itemsets** (33 jogos + 140 pares), **280 regras** com confiança ≥ 0,40 e **12
regras** com lift ≥ 1,35. Os números são reproduzíveis — e este projeto os
reproduz.

Mas as regras **não sobrevivem a um teste nulo adequado**. O dataset tem 591
clientes e cestas de 1 a 33 jogos, com distribuição praticamente uniforme:

| Evidência | Resultado |
| --- | ---: |
| Tamanho médio da cesta | 16,92 jogos (51,3% do catálogo) |
| χ² de aderência a Uniforme(1..33) | p = 0,184 |
| χ² de popularidade uniforme dos 33 jogos | p = 0,998 |
| Suporte médio dos 528 pares | 0,3387 |
| Suporte esperado pelo nulo de tamanhos | 0,3387 |
| Lift clássico médio | 1,2891 |
| Lift condicional ao tamanho (médio / máximo) | 1,0000 / 1,1290 |
| Pares com lift clássico > 1,35 | 26 de 528 |
| Nulo (500 simulações): p do maior lift clássico | 0,916 |
| Nulo: p do maior lift condicional | 0,523 |
| Nulo: p de ter mais pares com lift > 1,35 | 0,760 |
| Holdout: correlação lift treino × teste | **−0,020** |
| Holdout repetido em 20 splits: correlação média | **−0,042** (p05 −0,135; p95 0,147) |
| Holdout: lift médio no teste | 1,2872 |
| Recomendação HitRate@5: popularidade / Apriori / aleatório | 40,6% / 41,0% / **43,5%** |

A regra de maior lift é **Far Cry 6 → Roblox** (suporte 0,3503, confiança
0,7263, lift 1,3892). Parece forte até comparar com o nulo: o produto das
marginais é 0,2629, mas o nulo que preserva o tamanho da cesta já prevê 0,3387
para qualquer par. **O lift de 1,29 é um artefato de clientes que compram de 1
a 33 jogos**, não evidência de afinidade.

No holdout, regras descobertas em metade dos clientes têm lift praticamente
igual ao acaso na outra metade: correlação de **−0,020** e top 10 do treino com
lift teste médio 1,2832, abaixo da média geral do teste (1,2872). Repetindo em
**20 splits**, a correlação média é **−0,042** (p05 −0,135; p95 0,147) e 80%
dos splits têm correlação negativa.

No teste de próximo item, escondendo um jogo comprado por cliente, o HitRate@5
da popularidade é **40,6%**, o do Apriori + popularidade é **41,0%** e o do
aleatório é **43,5%**. As regras não superam o aleatório e não há ganho prático
em recomendação.

**Conclusão:** o Apriori funciona, mas este dataset não contém evidência de
associação entre jogos. Usar essas regras para bundles ou recomendações seria
agir sobre ruído.

## O que o projeto entrega

| Etapa | O que foi feito |
| --- | --- |
| EDA | 591 clientes, 33 jogos, cestas, popularidade, penetração, χ² e correlação |
| Apriori | Itemsets com suporte 0,35 e grade de sensibilidade 0,40–0,25 |
| Regras | Confiança, lift, leverage, convicção e comparação dos três filtros oficiais |
| Métrica crítica | Lift condicional ao tamanho da cesta e confiança nula |
| Teste nulo | 500 simulações preservando o tamanho de cada cesta |
| Holdout | 50/50, descoberta no treino e validação no teste, repetido em 20 splits |
| Recomendação | próximo item: popularidade × Apriori × aleatório, com HitRate e MRR |
| Visualização | 18 figuras, do funil de suporte à recomendação |
| Engenharia | Pacote, CLI, 116 testes, `ruff`, CI e notebook executado |

## Comparação com a resolução oficial

| Item | Resolução oficial | Este projeto |
| --- | --- | --- |
| Matriz | Pivot de clientes × jogos | Equivalente booleana, com validação |
| Itemsets | Apriori com suporte 0,35 | Reprodução exata + grade 0,40–0,25 |
| Regras | Confiança, lift e convicção | Reprodução + leverage, lift condicional e confiança nula |
| Interpretação | tabelas, sem conclusão | achado central: regras não sobrevivem ao nulo |
| Estatística | não testada | 500 simulações com p-valores empíricos |
| Generalização | não testada | holdout 50/50, 20 splits e correlação treino × teste |
| Negócio | sem recomendação | próximo item: popularidade × Apriori × aleatório; próximo passo com A/B |
| Execução | notebook manual | pacote + CLI + relatório + notebook na CI |
| Testes | nenhum | 116 testes, `ruff` e CI |

## Tarefas do desafio

| Tarefa | Onde |
| --- | --- |
| Carregar e validar o `game_sales.csv` | `dados.carregar`, SHA-256 conferido |
| EDA: nomes únicos, mais vendidos, penetração | `perfil.*`, seções 3.1–3.2 |
| Preparar a pivot table booleana | `cestas.construir_cestas` |
| Aplicar Apriori | `regras.itemsets_frequentes` |
| Regras por confiança, lift e convicção | `regras.gerar_regras`, `regras.filtrar_regras` |
| Interpretar suporte/confiança/lift | `regras.resumo_pares`, `regras.ajustar_regras_cesta` |
| Testar se as regras são reais | `nulo.*`, `validacao.*` |
| Avaliar uso em recomendação | `recomendacao.avaliar` |
| Gerar relatório e figuras | `relatorio.gerar`, `graficos.gerar_todas` |

## Como rodar

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -e ".[dev]"

apriori-games resumo       # números principais no terminal
apriori-games relatorio    # reports/relatorio.md + 18 figuras
apriori-games regras --min-support 0.35 --min-lift 1.35 \
  --saida reports/regras_oficiais.csv
```

Sem o console script: `python -m apriori_games relatorio`.

## Notebook

`notebooks/desafio.ipynb` — 35 células, execução passo a passo com as saídas
salvas e a narrativa do desafio. A CI executa o notebook inteiro a cada push:
se uma célula quebrar, o build fica vermelho.

## Estrutura

```text
src/apriori_games/
  dados.py         carga, validação e SHA-256
  cestas.py        matriz booleana, tamanhos e probabilidades sob o nulo
  perfil.py        EDA, frequências, penetração e testes χ²
  regras.py        Apriori, regras, lift condicional e confiança nula
  nulo.py          simulação que preserva o tamanho das cestas
  validacao.py     holdout, múltiplos splits e resumo da generalização
  recomendacao.py  próximo item: popularidade × Apriori × aleatório
  experimentos.py  reprodução oficial e grade de suporte
  analise.py       execução completa
  graficos.py      18 figuras
  relatorio.py     reports/relatorio.md
  cli.py           resumo | relatorio | regras
tests/             116 testes
reports/           relatorio.md + figuras
notebooks/         desafio.ipynb executado
```

## Decisões de método

- **A resolução oficial é reproduzida literalmente** (suporte 0,35; confiança
  0,40; lift 1,35; convicção 1,6) para que os números sejam comparáveis.
- **O teste nulo preserva o tamanho de cada cesta.** É o modelo que separa
  "jogo comprado junto por afinidade" de "cliente que compra metade do
  catálogo".
- **Lift clássico e lift condicional são reportados juntos.** A diferença entre
  eles é o achado, não um detalhe.
- **Confiança é comparada com a confiança nula**, não com zero. Uma confiança
  de 70% com um consequente de 52% de penetração não é um efeito de 70%.
- **O holdout existe para testar generalização**, mesmo que o resultado seja
  negativo. Um resultado negativo bem medido vale mais que uma regra bonita.
- **Nenhum número do relatório é digitado à mão.**
- **Mudança de comportamento exige teste.**

## Limitações

- O dataset parece sintético: cestas quase uniformes de 1 a 33 jogos e jogos
  quase equiprováveis. As conclusões valem para ele, não para um e-commerce
  real.
- O nulo assume escolha uniforme dentro de cada tamanho de cesta; é um modelo
  plausível, não a única explicação possível.
- O holdout usa ~295 clientes por split; a repetição em 20 splits mostra
  correlação média próxima de zero, mas o poder para efeitos muito fracos é
  limitado.
- Apriori é sensível ao `min_support`; os cálculos de suporte, confiança e lift
  são exatos, mas a seleção de regras é uma decisão humana.
- Associação não é causalidade. Mesmo que houvesse lift, ele não provaria que
  comprar A faz comprar B.
- Com 591 clientes, o poder para detectar associações muito fracas é limitado:
  o estudo mostra ausência de evidência relevante, não prova ausência absoluta.

## Relatório

O relatório completo, com todas as tabelas e as 18 figuras, está em
[`reports/relatorio.md`](reports/relatorio.md).

## Licença

MIT.
