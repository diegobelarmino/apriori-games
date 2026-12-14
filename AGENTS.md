# AGENTS.md

Instruções para agentes que trabalharem neste repositório.

## Comandos

```bash
pip install -e ".[dev]"
apriori-games resumo
apriori-games relatorio
apriori-games regras --min-support 0.35 --min-lift 1.35
pytest
ruff check .
ruff format .
```

## Regras

- **A resolução oficial é reproduzida literalmente.** Suporte 0,35, confiança
  0,40, lift 1,35 e convicção 1,6. Não troque os thresholds dentro de
  `experimentos.reproduzir_resolucao_oficial`; a crítica vive nas seções
  seguintes.
- **O teste nulo preserva o tamanho de cada cesta.** Ele existe porque o lift
  clássico confunde afinidade com tamanho de cesta. Não remova o lift
  condicional nem a confiança nula do relatório.
- **Lift clássico e condicional são métricas diferentes.** O primeiro usa o
  produto das marginais; o segundo usa a probabilidade esperada sob o nulo de
  tamanhos. A diferença é o achado principal.
- **A confiança nula usa a base do modelo, não zero.** Para uma regra A → B,
  compare `confidence` com `E[P(A∪B)] / E[P(A)]`, não com a margem observada
  do consequente.
- **Holdout não é opcional.** Se uma regra não se repete em clientes que não
  participaram da descoberta, ela não deve ser usada em produção.
- **Não otimizar thresholds para produzir regras bonitas.** A conclusão é
  negativa de propósito; escolher `min_lift` até sobrar uma regra seria
  exatamente o erro que o projeto critica.
- **Nenhum número do relatório é digitado à mão.** Tudo vem de
  `src/apriori_games/`.
- **Mudança de comportamento exige teste.**
- **O notebook é executado pela CI.** Mantenha-o executável e com saídas
  atualizadas.

## Estrutura

```text
src/apriori_games/dados.py         carga, validação e SHA-256
src/apriori_games/cestas.py        pivot booleana, tamanhos e probabilidades nulas
src/apriori_games/perfil.py        EDA, frequências, penetração e χ²
src/apriori_games/regras.py        Apriori, regras, lift condicional, confiança nula
src/apriori_games/nulo.py          simulação preservando tamanhos de cesta
src/apriori_games/validacao.py     holdout, múltiplos splits e generalização
src/apriori_games/recomendacao.py  próximo item: popularidade × Apriori × aleatório
src/apriori_games/experimentos.py  reprodução oficial e grade de suporte
src/apriori_games/analise.py       execução completa
src/apriori_games/graficos.py      18 figuras
src/apriori_games/relatorio.py     reports/relatorio.md
src/apriori_games/cli.py           argparse
```

## Armadilhas conhecidas

- A soma dos suportes de pares não é a soma dos suportes individuais; não
  misture as escalas.
- `lift` clássico é sempre > 1 neste dataset por causa da heterogeneidade de
  tamanhos. Se você rodar Apriori e olhar só o lift, vai "descobrir" regras que
  não existem.
- O suporte de um par é a média dos tamanhos de interseção, não o produto das
  marginais. A diferença entre essas duas contas é quantificada em
  `origem_do_lift`.
- A regra com maior lift (`Far Cry 6 → Roblox`) não é a com maior excesso de
  confiança; não confunda "lift" com "efeito prático".
- O holdout usa uma semente fixa (7) e divide por cliente, nunca por compra.
  Dividir por compra vazaria o mesmo cliente para treino e teste.
- A recomendação esconde um jogo comprado e ranqueia candidatos; compare com
  popularidade **e** com aleatório. O aleatório costuma ser um baseline forte
  quando as cestas são grandes — ignorá-lo exagera o valor das regras.
- O suporte mínimo de 0,35 não encontra triplos; baixar para 0,25 gera 3.189
  triplos e explosão combinatória. Não aumente a grade sem medir o custo.
- A resolução oficial tem comentário de convicção 7, mas código 1,6. O projeto
  reproduz o código, não o comentário.
- O notebook está fora do `ruff`; a CI o valida executando-o.
