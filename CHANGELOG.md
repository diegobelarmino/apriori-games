# Changelog

Todas as mudanças relevantes deste projeto são registradas aqui.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e o
projeto adere ao [Versionamento Semântico](https://semver.org/lang/pt-BR/).

## [Não lançado]

## [0.1.0] - 2026-12-14

### Adicionado

- Carga e validação do `game_sales.csv` (10.000 compras, 591 clientes, 33
  jogos), com snapshot conferido por SHA-256.
- EDA com tamanhos de cesta, frequência e penetração dos jogos, correlação
  binária e testes χ² de uniformidade.
- Matriz booleana de cestas e probabilidades exatas sob o nulo que preserva o
  tamanho de cada cliente.
- Reprodução fiel da resolução oficial: 173 itemsets (33 singles + 140 pares),
  280 regras com confiança ≥ 0,40, 12 com lift ≥ 1,35 e 19 com convicção ≥ 1,6.
- Grade de sensibilidade de suporte (0,40–0,25) mostrando a explosão de
  itemsets.
- Métricas clássicas e o contraste entre lift clássico e lift condicional ao
  tamanho da cesta; confiança nula e excesso de confiança.
- Teste nulo com 500 simulações, preservando os tamanhos das cestas, com
  p-valores empíricos para seis estatísticas.
- Validação em holdout 50/50 com 262 regras descobertas no treino, correlação
  treino × teste e análise das top 10 regras.
- Repetição do holdout em 20 splits, com distribuição da correlação treino ×
  teste.
- Avaliação de próximo item comparando popularidade, Apriori + popularidade e
  aleatório, com HitRate@1, HitRate@5 e MRR@5.
- Relatório em Markdown e 18 figuras geradas por código.
- CLI `apriori-games resumo | relatorio | regras`.
- Notebook executável de 35 células, validado pela CI.
- 116 testes, `ruff` e CI em Python 3.12–3.13.

[Não lançado]: https://github.com/diegobelarmino/apriori-games/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/diegobelarmino/apriori-games/releases/tag/v0.1.0
