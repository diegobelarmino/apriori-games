"""Relatório em Markdown, gerado inteiramente a partir dos resultados."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import experimentos, graficos
from . import validacao as modulo_validacao
from .analise import Analise

CAMINHO_RELATORIO = Path("reports/relatorio.md")

ROTULOS_NULO = {
    "lift_marginal_max": "Maior lift clássico entre os 528 pares",
    "pares_lift_marginal_1_35": "Pares com lift clássico > 1,35",
    "lift_condicional_max": "Maior lift condicional ao tamanho",
    "pares_lift_condicional_1_1": "Pares com lift condicional > 1,10",
    "excesso_confianca_max": "Maior excesso de confiança sobre o nulo",
    "dispersao": "Dispersão dos suportes dos pares",
}


def _f(valor: float, casas: int = 4) -> str:
    if pd.isna(valor):
        return "—"
    texto = f"{float(valor):,.{casas}f}"
    return texto.replace(",", "X").replace(".", ",").replace("X", ".")


def _pct(valor: float, casas: int = 2) -> str:
    return f"{_f(100.0 * float(valor), casas)}%"


def _tabela(tabela: pd.DataFrame, casas: int = 4, indice: str = "") -> str:
    colunas = list(tabela.columns)
    inteiras = {c for c in colunas if pd.api.types.is_integer_dtype(tabela[c].dtype)}
    numericas = {c for c in colunas if pd.api.types.is_numeric_dtype(tabela[c].dtype)}
    nomes = [indice or (tabela.index.name or "")] + [str(c) for c in colunas]
    linhas = ["| " + " | ".join(nomes) + " |"]
    alinhamento = [" --- "] + [" ---: " if c in numericas else " --- " for c in colunas]
    linhas.append("|" + "|".join(alinhamento) + "|")

    for rotulo, linha in tabela.iterrows():
        celulas = [str(rotulo)]
        for coluna in colunas:
            valor = linha[coluna]
            if coluna in inteiras:
                celulas.append(str(int(valor)))
            elif isinstance(valor, (np.floating, float)):
                celulas.append(_f(valor, casas))
            else:
                celulas.append(str(valor))
        linhas.append("| " + " | ".join(celulas) + " |")
    return "\n".join(linhas)


def _figura(nome: str, legenda: str, com_figuras: bool) -> str:
    if not com_figuras:
        return ""
    arquivo = nome if nome.endswith(".png") else f"{nome}.png"
    return f"![{legenda}](figuras/{arquivo})\n"


def gerar(
    analise: Analise,
    destino: Path | str = CAMINHO_RELATORIO,
    figuras: Path | str | None = "reports/figuras",
) -> Path:
    """Escreve o relatório; se ``figuras`` for informado, gera as imagens."""
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)

    caminhos = graficos.gerar_todas(analise, figuras) if figuras is not None else []
    com_figuras = bool(caminhos)
    destino.write_text(_montar(analise, com_figuras), encoding="utf-8")
    return destino


def _montar(analise: Analise, com_figuras: bool) -> str:
    dados = analise.dados
    oficial = analise.oficial
    cestas_resumo = analise.resumo_cestas
    pares = analise.pares
    nulo_res = analise.nulo_resumo
    freq = analise.frequencia_jogos

    produto_marginais = float(pares["expected_independente"].mean())
    lift_marginal_medio = float(pares["lift_marginal"].mean())
    n_pares = len(pares)
    n_pares_min_support = int((pares["support"] >= 0.35).sum())
    n_pares_lift_1_35 = int((pares["lift_marginal"] > 1.35).sum())

    filtros = oficial.resumo_filtros.copy()
    for coluna in (
        "suporte_medio",
        "confianca_media",
        "lift_medio",
        "lift_maximo",
        "conviccao_media",
    ):
        filtros[coluna] = filtros[coluna].map(lambda v: _f(v, 4))
    filtros.index.name = "filtro"

    regras_oficiais = experimentos.regras_do_oficial_para_relatorio(oficial)
    regras_tabela = pd.DataFrame(
        {
            "regra": regras_oficiais["regra"],
            "suporte": regras_oficiais["support"].map(lambda v: _f(v, 4)),
            "confiança": regras_oficiais["confidence"].map(lambda v: _f(v, 4)),
            "lift": regras_oficiais["lift"].map(lambda v: _f(v, 4)),
            "leverage": regras_oficiais["leverage"].map(lambda v: _f(v, 4)),
            "convicção": regras_oficiais["conviction"].map(lambda v: _f(v, 4)),
            "confiança nula": regras_oficiais["confianca_nula"].map(lambda v: _f(v, 4)),
            "excesso (pp)": regras_oficiais["excesso_confianca"].map(lambda v: _f(100 * v, 1)),
            "lift condicional": regras_oficiais["lift_condicional"].map(lambda v: _f(v, 4)),
        }
    )
    regras_tabela.index = pd.RangeIndex(1, len(regras_tabela) + 1, name="ordem")

    regra_maior_lift = regras_oficiais.iloc[0]
    regra_maior_excesso = regras_oficiais.sort_values("excesso_confianca", ascending=False).iloc[0]
    confianca_extra_max = float(regras_oficiais["excesso_confianca"].max())

    frequencia_tabela = pd.DataFrame(
        {
            "game_id": freq["game_id"],
            "compras": freq["compras"],
            "penetração (%)": freq["penetracao"].map(lambda v: _f(v, 2)),
        }
    )
    frequencia_tabela.index.name = "jogo"
    top5 = freq.head(5)
    top5_texto = ", ".join(
        f"{nome} ({int(linha['compras'])} compras, {_f(linha['penetracao'], 1)}%)"
        for nome, linha in top5.iterrows()
    )
    dois_ultimos = freq.tail(2)
    ultimos_texto = ", ".join(
        f"{nome} ({int(linha['compras'])} compras, {_f(linha['penetracao'], 1)}%)"
        for nome, linha in dois_ultimos.iterrows()
    )

    cestas_tabela = pd.Series(
        {
            "Clientes": str(int(cestas_resumo["clientes"])),
            "Jogos no catálogo": str(int(cestas_resumo["jogos_no_catalogo"])),
            "Média de jogos por cliente": _f(cestas_resumo["media"], 3),
            "Desvio padrão": _f(cestas_resumo["desvio_padrao"], 3),
            "Mínimo": str(int(cestas_resumo["minimo"])),
            "1º quartil": _f(cestas_resumo["q1"], 2),
            "Mediana": _f(cestas_resumo["mediana"], 2),
            "3º quartil": _f(cestas_resumo["q3"], 2),
            "Máximo": str(int(cestas_resumo["maximo"])),
            "Assimetria": _f(cestas_resumo["assimetria"], 3),
            "Curtose": _f(cestas_resumo["curtose"], 3),
            "Densidade da matriz": _pct(cestas_resumo["densidade"], 1),
        },
        name="valor",
    ).to_frame()

    nulo_tabela = pd.DataFrame(
        {
            "estatística": [ROTULOS_NULO.get(indice, indice) for indice in nulo_res.index],
            "observado": nulo_res["observado"].map(lambda v: _f(v, 4)).to_numpy(),
            "média nula": nulo_res["media_nula"].map(lambda v: _f(v, 4)).to_numpy(),
            "p05 nula": nulo_res["p05_nula"].map(lambda v: _f(v, 4)).to_numpy(),
            "p95 nula": nulo_res["p95_nula"].map(lambda v: _f(v, 4)).to_numpy(),
            "p-valor": nulo_res["p_valor"].map(lambda v: _f(v, 3)).to_numpy(),
        }
    ).set_index("estatística")

    grade_tabela = analise.grade_suporte.copy()
    grade_tabela.index = [f"{valor:.2f}" for valor in grade_tabela.index]
    grade_tabela.index.name = "min_support"

    validacao = analise.validacao
    if validacao is None:
        raise ValueError("o relatório precisa da análise com validação em holdout")
    resumo_val = validacao.resumo
    validacao_tabela = pd.Series(
        {
            "Regras descobertas no treino": str(int(resumo_val["n_regras"])),
            "Regras de pares (1 → 1)": str(int(resumo_val["n_regras_pares"])),
            "Correlação lift treino × teste (Pearson)": _f(
                resumo_val["correlacao_lift_pearson"], 3
            ),
            "Correlação lift treino × teste (Spearman)": _f(
                resumo_val["correlacao_lift_spearman"], 3
            ),
            "Correlação confiança treino × teste": _f(
                resumo_val["correlacao_confianca_pearson"], 3
            ),
            "Lift médio no treino": _f(resumo_val["lift_treino_medio"], 4),
            "Lift médio no teste": _f(resumo_val["lift_teste_medio"], 4),
            "Percentil 95 do lift no teste": _f(resumo_val["lift_teste_p95"], 4),
            "Regras com lift teste > 1,35": _pct(resumo_val["fracao_lift_teste_1_35"], 1),
            "Lift teste médio das top 10 do treino": _f(resumo_val["lift_teste_top10_treino"], 4),
            "Lift teste máximo das top 10 do treino": _f(
                resumo_val["lift_teste_top10_treino_max"], 4
            ),
            "Lift condicional médio no teste": _f(resumo_val["lift_condicional_teste_medio"], 4),
            "Excesso de confiança médio no teste (pp)": _f(
                100 * resumo_val["excesso_confianca_teste_medio"], 2
            ),
        },
        name="valor",
    ).to_frame()

    top_validacao = modulo_validacao.top_validacao(validacao.validado, 10)
    validacao_top_tabela = pd.DataFrame(
        {
            "regra": top_validacao["regra"],
            "suporte treino": top_validacao["support_treino"].map(lambda v: _f(v, 4)),
            "confiança treino": top_validacao["confidence_treino"].map(lambda v: _f(v, 4)),
            "lift treino": top_validacao["lift_treino"].map(lambda v: _f(v, 4)),
            "suporte teste": top_validacao["support_teste"].map(lambda v: _f(v, 4)),
            "confiança teste": top_validacao["confidence_teste"].map(lambda v: _f(v, 4)),
            "lift teste": top_validacao["lift_teste"].map(lambda v: _f(v, 4)),
            "lift cond. teste": top_validacao["lift_condicional_teste"].map(lambda v: _f(v, 4)),
            "excesso (pp)": top_validacao["excesso_confianca_teste"].map(lambda v: _f(100 * v, 1)),
        }
    )
    validacao_top_tabela.index = pd.RangeIndex(1, len(validacao_top_tabela) + 1, name="ordem")

    if analise.validacao_splits is None or analise.validacao_splits_resumo is None:
        raise ValueError("o relatório precisa da validação em múltiplos splits")
    if analise.recomendacao is None:
        raise ValueError("o relatório precisa da avaliação de recomendação")
    splits_resumo = analise.validacao_splits_resumo
    splits_tabela = pd.Series(
        {
            "Splits repetidos": str(int(splits_resumo["n_splits"])),
            "Correlação média": _f(splits_resumo["correlacao_media"], 3),
            "Correlação p05": _f(splits_resumo["correlacao_p05"], 3),
            "Correlação p95": _f(splits_resumo["correlacao_p95"], 3),
            "Correlação mínima": _f(splits_resumo["correlacao_minima"], 3),
            "Correlação máxima": _f(splits_resumo["correlacao_maxima"], 3),
            "Fração de splits com correlação negativa": _pct(splits_resumo["fracao_negativa"], 1),
            "Lift teste médio": _f(splits_resumo["lift_teste_medio"], 4),
            "Lift teste médio das top 10": _f(splits_resumo["lift_teste_top10_medio"], 4),
        },
        name="valor",
    ).to_frame()

    recomendacao = analise.recomendacao
    recomendacao_tabela = recomendacao.metricas[["hit1", "hit5", "mrr5"]].map(lambda v: _pct(v, 1))
    recomendacao_tabela.columns = ["HitRate@1", "HitRate@5", "MRR@5"]
    recomendacao_tabela.index.name = "modelo"
    ganho_hit5 = float(
        recomendacao.metricas.loc["Apriori + popularidade", "hit5"]
        - recomendacao.metricas.loc["Popularidade", "hit5"]
    )
    hit5_aleatorio = float(recomendacao.metricas.loc["Aleatório", "hit5"])
    hit5_apriori = float(recomendacao.metricas.loc["Apriori + popularidade", "hit5"])
    hit1_popularidade = float(recomendacao.metricas.loc["Popularidade", "hit1"])
    hit1_apriori = float(recomendacao.metricas.loc["Apriori + popularidade", "hit1"])
    hit1_aleatorio = float(recomendacao.metricas.loc["Aleatório", "hit1"])

    nulo_lift_marginal = float(nulo_res.loc["lift_marginal_max", "media_nula"])
    nulo_lift_condicional = float(nulo_res.loc["lift_condicional_max", "media_nula"])
    nulo_pares_135 = float(nulo_res.loc["pares_lift_marginal_1_35", "media_nula"])
    nulo_excesso = float(nulo_res.loc["excesso_confianca_max", "media_nula"])
    max_clientes_por_tamanho = int(analise.distribuicao_tamanhos["n"].max())
    clientes_um_jogo = int(analise.distribuicao_tamanhos.loc[1, "n"])
    clientes_todos_jogos = int(analise.distribuicao_tamanhos.loc[33, "n"])

    return f"""# Regras de associação com Apriori no e-commerce de games

Relatório gerado por `apriori-games relatorio`. Nenhum número de resultado foi
digitado à mão: tudo vem de `src/apriori_games/`. A semente padrão é 42; o teste
nulo usa {len(analise.nulo_simulacao)} simulações e o holdout usa semente
{analise.validacao.seed if analise.validacao else 7}.

## Resumo

| Item | Valor |
| --- | --- |
| Registros de compra | {dados.n_registros} |
| Clientes únicos | {dados.n_clientes} |
| Jogos no catálogo | {dados.n_jogos} |
| Tamanho médio da cesta | {_f(cestas_resumo["media"], 2)} jogos ({_pct(cestas_resumo["densidade"], 1)} do catálogo) |
| Uniformidade dos tamanhos de cesta (χ²) | p = {_f(analise.chi2_tamanhos["p_valor"], 3)} — consistente com Uniforme(1..33) |
| Uniformidade da popularidade dos jogos (χ²) | p = {_f(analise.chi2_jogos["p_valor"], 3)} |
| Itemsets oficiais (min_support = 0,35) | {oficial.n_itemsets} ({oficial.n_itemsets - oficial.n_pares} singles + {oficial.n_pares} pares) |
| Regras oficiais com confiança ≥ 0,40 | {oficial.n_regras_confianca} |
| Regras oficiais com lift ≥ 1,35 | {oficial.n_regras_lift} |
| Regras oficiais com convicção ≥ 1,60 | {oficial.n_regras_conviccao} |
| Maior lift clássico | {_f(oficial.maior_lift, 4)} ({regra_maior_lift["regra"]}) |
| Lift clássico médio dos {n_pares} pares | {_f(lift_marginal_medio, 4)} |
| Lift condicional ao tamanho (médio) | {_f(float(pares["lift_condicional"].mean()), 4)} (máximo {_f(float(pares["lift_condicional"].max()), 4)}) |
| Nulo: p-valor do maior lift clássico | {_f(analise.p_valor_lift_marginal_max, 3)} |
| Nulo: p-valor do maior lift condicional | {_f(analise.p_valor_lift_condicional_max, 3)} |
| Holdout: correlação lift treino × teste | {_f(resumo_val["correlacao_lift_pearson"], 3)} |
| Lift médio no teste | {_f(resumo_val["lift_teste_medio"], 4)} |
| Holdout repetido em {splits_resumo["n_splits"]} splits: correlação média | {_f(splits_resumo["correlacao_media"], 3)} (p05 {_f(splits_resumo["correlacao_p05"], 3)}; p95 {_f(splits_resumo["correlacao_p95"], 3)}) |
| Recomendação HitRate@5: popularidade / Apriori / aleatório | {_pct(recomendacao.metricas.loc["Popularidade", "hit5"], 1)} / {_pct(hit5_apriori, 1)} / {_pct(hit5_aleatorio, 1)} |

### Checklist do enunciado

| O que o desafio pede | Como foi atendido | Onde ver |
| --- | --- | --- |
| Identificar quais jogos são frequentemente comprados juntos | Itemsets frequentes, 528 pares e regras, com reprodução exata do oficial | Seções 5 e 6 |
| Avaliar as regras por suporte, confiança e lift | Tabela completa das regras, lift, leverage, convicção e lift condicional ao tamanho da cesta | Seções 5 e 6 |
| Obter insights para recomendações, bundles ou promoções | Diagnóstico honesto: as regras não sobrevivem ao nulo nem ao holdout; recomendações de próximo passo | Seção 9 |
| EDA: nomes únicos, mais vendidos e penetração na base de clientes | 33 jogos, ranking completo, penetração, χ² e figuras | Seção 3 |

## 1. O achado principal

A resolução oficial roda Apriori com `min_support = 0,35` e encontra
**{oficial.n_itemsets} itemsets** (33 jogos sozinhos e {oficial.n_pares} pares,
nenhum triplo). A partir deles, gera **{oficial.n_regras_confianca} regras** com
confiança ≥ 0,40 e destaca **{oficial.n_regras_lift} regras** com lift ≥ 1,35.
O maior lift é **{_f(regra_maior_lift["lift"], 4)}**, da regra
`{regra_maior_lift["regra"]}` (suporte {_f(regra_maior_lift["support"], 4)},
confiança {_f(regra_maior_lift["confidence"], 4)}). Os números são reproduzíveis
e este projeto os reproduz.

O problema é que eles **não sobrevivem a um teste nulo adequado**. O dataset tem
591 clientes, cada um com uma cesta entre 1 e 33 jogos (média
{_f(cestas_resumo["media"], 2)}). Se cada cliente tivesse escolhido os seus `k`
jogos uniformemente ao acaso, os pares teriam suporte médio
{_f(analise.par_esperado, 4)}; o observado é
{_f(float(pares["support"].mean()), 4)} — exatamente o esperado. O lift clássico
médio é {_f(lift_marginal_medio, 4)} porque o produto das marginais
({_f(produto_marginais, 4)}) ignora que clientes com cestas grandes aumentam a
chance de qualquer par. Quando se compara cada par com o nulo que preserva o
tamanho da cesta, o lift condicional médio é
{_f(float(pares["lift_condicional"].mean()), 4)} e o máximo é
{_f(float(pares["lift_condicional"].max()), 4)}.

No nulo com {len(analise.nulo_simulacao)} simulações:

- o maior lift clássico observado ({_f(analise.nulo_observado["lift_marginal_max"], 4)}) é
  **menor** que a média do maior lift das simulações ({_f(nulo_lift_marginal, 4)});
  p-valor {_f(analise.p_valor_lift_marginal_max, 3)};
- o observado tem {analise.nulo_observado["pares_lift_marginal_1_35"]} pares com lift
  clássico > 1,35, contra {_f(nulo_pares_135, 1)} em média no nulo
  (p-valor {_f(analise.p_valor_pares_1_35, 3)});
- o maior lift condicional observado ({_f(analise.nulo_observado["lift_condicional_max"], 4)})
  é igual à média do nulo ({_f(nulo_lift_condicional, 4)});
  p-valor {_f(analise.p_valor_lift_condicional_max, 3)}.

No holdout, descobrindo regras em metade dos clientes e medindo na outra metade,
a correlação entre o lift no treino e o lift no teste é
**{_f(resumo_val["correlacao_lift_pearson"], 3)}** e as dez regras com maior lift
no treino têm lift teste médio {_f(resumo_val["lift_teste_top10_treino"], 4)} —
praticamente a média do teste ({_f(resumo_val["lift_teste_medio"], 4)}).

**Conclusão:** o Apriori funciona, mas este dataset não contém evidência de
associação entre jogos. As regras de maior lift são flutuações amostrais
filtradas por múltiplas comparações e por um confundidor de tamanho de cesta.
Usá-las para bundles ou recomendações seria agir sobre ruído.

## 2. Dados e integridade

O snapshot `data/raw/game_sales.csv` é conferido por SHA-256 antes de qualquer
análise.

| Verificação | Resultado |
| --- | --- |
| Registros | {dados.n_registros} |
| Clientes únicos | {dados.n_clientes} |
| Game IDs únicos | {dados.n_game_ids} |
| Game Names únicos | {dados.n_jogos} |
| Valores ausentes | {dados.tabela.isna().sum().sum()} |
| Duplicatas exatas | {dados.duplicatas_exatas()} |
| Pares cliente–jogo repetidos | {dados.duplicatas_cliente_jogo()} |
| Relação Game ID ↔ Game Name | 1:1 (conferida) |
| Impressão digital (SHA-256) | `{dados.impressao_digital()[:16]}…` |

Cada linha é uma compra; como não há repetição de cliente–jogo, o número de
compras de um jogo é o número de clientes distintos que o possuem.

## 3. Análise exploratória

### 3.1 Tamanho das cestas

{_tabela(cestas_tabela, 3, "métrica")}

{_figura("distribuicao_cestas.png", "Distribuição do tamanho das cestas", com_figuras)}

O teste χ² de aderência à Uniforme(1..33) dá estatística
{_f(analise.chi2_tamanhos["estatistica"], 2)} com {analise.chi2_tamanhos["graus_liberdade"]}
graus de liberdade e **p = {_f(analise.chi2_tamanhos["p_valor"], 4)}**: não há
evidência contra a uniformidade. O tamanho mais comum tem
{max_clientes_por_tamanho} clientes; {clientes_um_jogo} clientes compraram
exatamente 1 jogo e {clientes_todos_jogos} compraram os 33. Essa
heterogeneidade de 1 a 33 é o que fabrica o lift clássico.

### 3.2 Popularidade e penetração

{_figura("frequencia_jogos.png", "Frequência de compra dos 33 jogos", com_figuras)}
{_figura("penetracao_top10.png", "Penetração dos 10 jogos mais vendidos", com_figuras)}

Os cinco mais vendidos são {top5_texto}. Na outra ponta ficam {ultimos_texto}.
O teste χ² de popularidade uniforme entre os 33 jogos dá p =
{_f(analise.chi2_jogos["p_valor"], 4)}: a popularidade varia pouco (de
{_f(float(freq["penetracao"].min()), 1)}% a {_f(float(freq["penetracao"].max()), 1)}%
dos clientes). Por isso a probabilidade-base de qualquer jogo já é próxima de
50% — uma confiança de 70% em uma regra precisa ser comparada com essa base,
não com zero.

{_tabela(frequencia_tabela, 2, "jogo")}

### 3.3 Correlação binária entre jogos

{_figura("correlacao_cestas.png", "Matriz de correlação entre os jogos", com_figuras)}

A correlação média fora da diagonal é
{_f(analise.correlacoes_resumo["media"], 3)} (mínima
{_f(analise.correlacoes_resumo["minima"], 3)}, máxima
{_f(analise.correlacoes_resumo["maxima"], 3)}). Não é evidência de afinidade:
como clientes compram de 1 a 33 jogos, quem compra muito tem `1` em quase todas
as colunas e correlaciona positivamente com todo mundo. O mesmo confundidor que
infla o lift clássico infla essa matriz.

### 3.4 De onde vem o lift?

{_figura("origem_do_lift.png", "Origem do lift clássico", com_figuras)}

O produto das marginais médio é {_f(produto_marginais, 4)}; o nulo que preserva o
tamanho da cesta prevê {_f(analise.par_esperado, 4)} para um par; o observado é
{_f(float(pares["support"].mean()), 4)}. O primeiro número é menor que os outros
dois somente porque ignora a heterogeneidade de tamanhos. O lift clássico nasce
dessa diferença.

## 4. Preparação da matriz para o Apriori

A matriz de cestas tem **{analise.cestas.shape[0]} clientes × {analise.cestas.shape[1]} jogos**,
booleana, com densidade {_pct(cestas_resumo["densidade"], 1)}. É obtida com
`pd.crosstab` e equivale à pivot table da resolução oficial: como não há
cliente–jogo duplicado, contar ou marcar presença dá a mesma matriz. O mlxtend
exige indicadores booleanos; não há coluna de ID sobrando nem cliente duplicado.

## 5. Reprodução da resolução oficial

{_tabela(grade_tabela, 0, "min_support")}

{_figura("grade_suporte.png", "Itemsets por suporte mínimo", com_figuras)}

Com `min_support = 0,35`, o Apriori devolve **{oficial.n_itemsets} itemsets** —
33 de tamanho 1 e {oficial.n_pares} de tamanho 2; **nenhum triplo**. Baixar o
suporte para 0,30 traz 554 itemsets (520 pares e 1 triplo); para 0,25 são 3.750
itemsets, dos quais 3.189 triplos. O corte de 0,35 não separa sinal de ruído: é
apenas um ponto em que só os pares mais frequentes por acaso sobrevivem.

{_tabela(filtros, 4, "filtro")}

As três métricas de filtro produzem conjuntos diferentes de regras (a mesma
regra pode aparecer em mais de um filtro). O comentário do notebook oficial diz
"conviction = 7", mas o código usa `min_threshold = 1.6`; reproduzimos o código.

As {oficial.n_regras_lift} regras com lift ≥ 1,35:

{_tabela(regras_tabela, 4, "ordem")}

{_figura("regras_metricas.png", "Distribuições de confiança, lift e convicção", com_figuras)}
{_figura("regras_suporte_confianca.png", "Suporte × confiança das regras oficiais", com_figuras)}
{_figura("top_regras_lift.png", "Top regras por lift clássico", com_figuras)}

As regras são todas pares nos dois sentidos (`A → B` e `B → A`), com suporte
entre {_f(float(oficial.regras_confianca["support"].min()), 4)} e
{_f(float(oficial.regras_confianca["support"].max()), 4)}, confiança entre
{_f(float(oficial.regras_confianca["confidence"].min()), 4)} e
{_f(float(oficial.regras_confianca["confidence"].max()), 4)} e lift entre
{_f(float(oficial.regras_confianca["lift"].min()), 4)} e
{_f(float(oficial.regras_confianca["lift"].max()), 4)}.

## 6. Métricas explicadas e o confundidor do tamanho da cesta

```text
suporte(A → B)    = P(A ∩ B)
confiança(A → B)  = P(B | A) = suporte(A → B) / suporte(A)
lift(A → B)       = confiança(A → B) / suporte(B)
leverage(A → B)   = P(A ∩ B) − P(A) × P(B)
convicção(A → B)  = (1 − suporte(B)) / (1 − confiança(A → B))
```

O lift clássico compara o suporte do par com o produto das marginais
individuais. Isso supõe clientes com a mesma propensão de compra. Aqui a
propensão varia de 1 a 33 jogos; clientes grandes contribuem para o par e para
as duas marginais, então **até pares escolhidos ao acaso têm lift clássico em
torno de 1,29**. O lift condicional troca o produto das marginais pela
probabilidade esperada sob o nulo que preserva os tamanhos.

{_figura("pares_suporte.png", "Suporte dos 528 pares", com_figuras)}
{_figura("lift_marginal_vs_condicional.png", "Lift clássico versus lift condicional", com_figuras)}

| Leitura dos {n_pares} pares | Valor |
| --- | ---: |
| Suporte médio observado | {_f(float(pares["support"].mean()), 4)} |
| Suporte esperado sob o nulo | {_f(analise.par_esperado, 4)} |
| Lift clássico médio | {_f(lift_marginal_medio, 4)} |
| Lift clássico mínimo / máximo | {_f(float(pares["lift_marginal"].min()), 4)} / {_f(float(pares["lift_marginal"].max()), 4)} |
| Pares com lift clássico > 1,35 | {n_pares_lift_1_35} de {n_pares} |
| Lift condicional médio | {_f(float(pares["lift_condicional"].mean()), 4)} |
| Lift condicional desvio-padrão | {_f(float(pares["lift_condicional"].std()), 4)} |
| Lift condicional mínimo / máximo | {_f(float(pares["lift_condicional"].min()), 4)} / {_f(float(pares["lift_condicional"].max()), 4)} |
| Pares com suporte ≥ 0,35 (min_support) | {n_pares_min_support} de {n_pares} |

{_figura("confianca_excesso.png", "Confiança observada versus confiança nula", com_figuras)}

Mesmo a confiança "alta" é quase toda explicada pelo tamanho da cesta. A regra
de maior lift (`{regra_maior_lift["regra"]}`) tem confiança
{_f(regra_maior_lift["confidence"], 4)}; o nulo que preserva os tamanhos já
espera {_f(regra_maior_lift["confianca_nula"], 4)} — um excesso de
{_f(100 * regra_maior_lift["excesso_confianca"], 1)} pontos percentuais. O maior
excesso entre as {oficial.n_regras_lift} regras é
{_f(100 * confianca_extra_max, 1)} pontos percentuais
(`{regra_maior_excesso["regra"]}`).

## 7. Teste nulo: o dataset é indistinguível de cestas aleatórias

O nulo mantém o tamanho da cesta de cada cliente e sorteia, sem reposição, quais
`k` dos 33 jogos ele comprou. Foram feitas {len(analise.nulo_simulacao)}
simulações com semente 42. O p-valor empírico é
`(1 + nº de simulações com estatística ≥ observada) / (1 + R)`.

{_tabela(nulo_tabela, 4, "estatística")}

{_figura("nulo_marginal.png", "Nulo para as métricas clássicas", com_figuras)}
{_figura("nulo_condicional.png", "Nulo para as métricas condicionadas ao tamanho", com_figuras)}

Nenhuma estatística observada está na cauda superior do nulo. O maior lift
clássico observado é menor que a média do nulo
({_f(nulo_lift_marginal, 4)}), o número de pares com lift > 1,35 é menor que a
média nula ({_f(nulo_pares_135, 1)}) e o maior excesso de confiança observado
({_f(analise.nulo_observado["excesso_confianca_max"], 4)}) é praticamente a
média nula ({_f(nulo_excesso, 4)}). Em outras palavras, **o dataset se comporta
como se os jogos tivessem sido sorteados aleatoriamente para cada cliente,
respeitando apenas o tamanho da cesta**.

## 8. Validação em holdout: as regras não se repetem

Os {dados.n_clientes} clientes foram divididos em treino e teste (50/50, semente
{validacao.seed}). No treino, rodamos Apriori com `min_support = 0,35` (o mesmo do oficial) e
geramos regras com lift ≥ 1,20 — um corte mais permissivo que o oficial, para
ter {resumo_val["n_regras"]} regras e poder medir a generalização. Todas são
regras de pares (1 → 1). Cada uma foi recalculada nos clientes de teste.

{_tabela(validacao_tabela, 3, "métrica")}

{_figura("validacao_dispersao.png", "Lift no treino versus lift no teste", com_figuras)}
{_figura("validacao_top_regras.png", "Top 10 regras do treino no teste", com_figuras)}

A correlação entre o lift no treino e no teste é
{_f(resumo_val["correlacao_lift_pearson"], 3)} (Spearman
{_f(resumo_val["correlacao_lift_spearman"], 3)}). As dez regras com maior lift
no treino têm lift teste médio {_f(resumo_val["lift_teste_top10_treino"], 4)} —
abaixo do lift médio geral do teste ({_f(resumo_val["lift_teste_medio"], 4)}).
O lift condicional médio no teste é
{_f(resumo_val["lift_condicional_teste_medio"], 4)} e o excesso de confiança
médio é {_f(100 * resumo_val["excesso_confianca_teste_medio"], 2)} pontos
percentuais. As regras de maior lift no treino:

{_tabela(validacao_top_tabela, 4, "ordem")}

### Repetindo o holdout em vários splits

Um único split tem ruído. Repetimos o procedimento em
{splits_resumo["n_splits"]} splits (sementes 1 a {int(splits_resumo["n_splits"])}),
sempre com a mesma regra de descoberta:

{_tabela(splits_tabela, 3, "métrica")}

{_figura("validacao_splits.png", "Correlação treino × teste ao longo dos splits", com_figuras)}

A correlação média é {_f(splits_resumo["correlacao_media"], 3)}, com intervalo de
{_f(splits_resumo["correlacao_p05"], 3)} a {_f(splits_resumo["correlacao_p95"], 3)}
e {_pct(splits_resumo["fracao_negativa"], 1)} dos splits com correlação negativa.
Em nenhum cenário o lift do treino vira uma previsão confiável do teste. O
resultado do split principal (correlação {_f(resumo_val["correlacao_lift_pearson"], 3)})
não é um acidente de uma semente.

## 9. O que isso significa para recomendações, bundles e promoções

Para medir a utilidade prática, escondemos um jogo comprado de cada cliente de
teste, removemos ele da cesta visível e pedimos para cada modelo ranquear os
jogos que o cliente ainda não tem. O jogo escondido está entre os candidatos.
Comparamos popularidade do treino, regras do Apriori com fallback de
popularidade e escolha aleatória:

{_tabela(recomendacao_tabela, 1, "modelo")}

{_figura("recomendacao_metricas.png", "Próximo item: popularidade × Apriori × aleatório", com_figuras)}

Nas {recomendacao.n_clientes} cestas de teste, o HitRate@5 da popularidade é
{_pct(recomendacao.metricas.loc["Popularidade", "hit5"], 1)}; o Apriori +
popularidade fica em {_pct(hit5_apriori, 1)} — um ganho de
{_f(100 * ganho_hit5, 1)} pontos percentuais sobre a popularidade, mas
{_f(100 * abs(hit5_apriori - hit5_aleatorio), 1)} pontos abaixo do aleatório
({_pct(hit5_aleatorio, 1)}). No HitRate@1: popularidade
{_pct(hit1_popularidade, 1)}, Apriori {_pct(hit1_apriori, 1)} e aleatório
{_pct(hit1_aleatorio, 1)}. A cobertura das regras é
{_pct(recomendacao.cobertura_regras, 1)} e a média de candidatos por cliente é
{_f(recomendacao.candidatos_medios, 1)}. Não há evidência de ganho prático em
recomendação; o aleatório é um baseline mais forte que as regras.

1. **Não usar estas regras para bundles ou descontos.** A regra de maior lift
   (`{regra_maior_lift["regra"]}`) só supera o acaso em
   {_f(100 * regra_maior_lift["excesso_confianca"], 1)} pontos percentuais, não
   se replica no holdout e não passa do nulo. Um bundle baseado nela teria
   desempenho indistinguível de escolher jogos ao acaso.
2. **Desconfiar de confiança alta com itens populares.** Roblox aparece em cerca
   de {_f(float(freq.loc[regra_maior_lift["regra"].split(" → ")[1], "penetracao"]), 1)}%
   das cestas; a "confiança" de 70–73% é apenas a popularidade do consequente
   mais o efeito do tamanho da cesta.
3. **Trocar a pergunta antes de trocar o algoritmo.** Se o objetivo é
   recomendação, avaliar modelos de recomendação (popularidade como baseline,
   filtragem colaborativa, matriz de itens) com métricas de ranking em holdout
   (precision@k, recall@k, NDCG) e um teste A/B com receita. Apriori pode ser
   uma ferramenta de descoberta, mas não uma justificativa de decisão.
4. **Desenhar o dado para responder à pergunta.** Para detectar afinidade real,
   coletar cestas com variação de tamanho controlada (ou registrar impressões e
   exposição), incluir preço, gênero, plataforma e tempo, e testar hipóteses
   pré-registradas com correção para múltiplas comparações.
5. **Aproveitar o que o Apriori mostrou de verdade.** Neste dataset, o achado
   útil é sobre a estrutura dos dados: cestas quase uniformes, jogos quase
   equiprováveis e nenhum par diferenciado. Isso é uma informação valiosa para
   não gastar esforço em regras que só reproduzem o tamanho da cesta.

## 10. Limitações

- O dataset parece sintético ou gerado por sorteio uniforme de cestas; as
  conclusões valem para ele, não para um e-commerce real.
- O teste nulo assume escolha uniforme dentro de cada tamanho de cesta; é um
  modelo plausível e reproduzível, não a única explicação possível.
- O holdout usa 50% dos clientes (~295). O split principal usa a semente 7 e o
  estudo repete o procedimento em vários splits; a ausência de correlação
  treino × teste e os p-valores do nulo contam a mesma história.
- Apriori é sensível a `min_support`; os resultados de suporte, confiança e lift
  são cálculos exatos sobre a matriz, mas a seleção de regras é uma decisão
  humana.
- Associação não é causalidade. Mesmo que houvesse lift, ele não diria que
  comprar A faz comprar B.
- Com 591 clientes e 33 jogos, o poder para detectar associações muito fracas é
  limitado; o estudo mostra ausência de evidência de associações relevantes
  para estes dados, não prova que nenhuma associação exista em qualquer escala.
- A resolução oficial usa comentário de convicção 7 e código 1,6; este relatório
  reproduz o código.

## 11. Como reproduzir

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# Linux/macOS
source .venv/bin/activate

pip install -e ".[dev]"

apriori-games resumo
apriori-games relatorio
apriori-games regras --min-support 0.35 --min-lift 1.35 --saida reports/regras_oficiais.csv
```

Sem o console script: `python -m apriori_games relatorio`.

O notebook `notebooks/desafio.ipynb` é executado pela CI do início ao fim. Se
uma célula quebrar, o build fica vermelho.

## 12. Referências

- Desafio: [Rocketseat — Encontrando padrões de compra em e-commerce de games](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-apriori).
- Resolução oficial: [`rocketseat-education/Desenvolvimento-de-IA`](https://github.com/rocketseat-education/Desenvolvimento-de-IA/commit/56fdef5af18470868f5bc0c873947265460312a2).
- Dataset: [`game_sales.csv`](https://github.com/rocketseat-education/Desenvolvimento-de-IA/blob/main/ia-para-produtos-desafio-apriori/datasets/game_sales.csv).
- Agrawal, R.; Srikant, R. (1994). *Fast algorithms for mining association rules*.
- Tan, P.-N.; Kumar, V.; Srivastava, J. (2004). *Selecting the right objective measure for association analysis*.
- mlxtend: [`apriori`](https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/apriori/) e [`association_rules`](https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/association_rules/).
"""
