"""Avaliação de próximo item: as regras ajudam a recomendar algo?

O experimento esconde um jogo comprado de cada cliente de teste, remove-o da
cesta visível e pede para cada modelo ranquear os jogos que o cliente ainda não
tem. O jogo escondido está entre os candidatos. Comparam-se popularidade,
regras do Apriori (com fallback de popularidade) e escolha aleatória.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import regras as modulo_regras


@dataclass(frozen=True)
class ResultadoRecomendacao:
    metricas: pd.DataFrame
    cobertura_regras: float
    n_clientes: int
    n_repeticoes_aleatorio: int
    candidatos_medios: float


def _ranking(scores: pd.Series, popularidade: pd.Series) -> list[str]:
    tabela = pd.DataFrame(
        {
            "score": scores,
            "popularidade": popularidade.reindex(scores.index),
        }
    )
    tabela = tabela.sort_values(
        ["score", "popularidade"], ascending=[False, False], kind="mergesort"
    )
    return list(tabela.index)


def _metricas(ranking: list[str], oculto: str) -> dict[str, float]:
    if oculto not in ranking:
        return {"hit1": 0.0, "hit5": 0.0, "mrr5": 0.0}
    posicao = ranking.index(oculto) + 1
    return {
        "hit1": 1.0 if posicao <= 1 else 0.0,
        "hit5": 1.0 if posicao <= 5 else 0.0,
        "mrr5": 1.0 / posicao if posicao <= 5 else 0.0,
    }


def avaliar(
    treino: pd.DataFrame,
    teste: pd.DataFrame,
    regras_treino: pd.DataFrame,
    seed: int = 11,
    n_repeticoes_aleatorio: int = 100,
) -> ResultadoRecomendacao:
    """Compara popularidade, Apriori + popularidade e aleatório no próximo item."""
    if n_repeticoes_aleatorio < 1:
        raise ValueError("n_repeticoes_aleatorio precisa ser positivo")
    jogos = list(treino.columns)
    popularidade = treino.mean(axis=0)
    regras_validas = modulo_regras.rotular_regras(regras_treino)
    gerador = np.random.default_rng(seed)

    acumulado = {
        "Popularidade": {"hit1": 0.0, "hit5": 0.0, "mrr5": 0.0},
        "Apriori + popularidade": {"hit1": 0.0, "hit5": 0.0, "mrr5": 0.0},
        "Aleatório": {"hit1": 0.0, "hit5": 0.0, "mrr5": 0.0},
    }
    n_clientes = 0
    n_com_regra = 0
    candidatos_total = 0

    for _cliente, linha in teste.iterrows():
        comprados = list(teste.columns[linha.to_numpy(dtype=bool)])
        if len(comprados) < 2:
            continue
        oculto = str(gerador.choice(comprados))
        visiveis = set(comprados) - {oculto}
        candidatos = pd.Index([jogo for jogo in jogos if jogo not in visiveis])

        score_popularidade = popularidade.reindex(candidatos)
        ranking_popularidade = _ranking(score_popularidade, popularidade)
        for chave, valor in _metricas(ranking_popularidade, oculto).items():
            acumulado["Popularidade"][chave] += valor

        score_regras = pd.Series(0.0, index=candidatos)
        for _, regra in regras_validas.iterrows():
            if not set(regra["antecedents"]).issubset(visiveis):
                continue
            for consequente in regra["consequents"]:
                if consequente in score_regras.index:
                    score_regras.loc[consequente] = max(
                        score_regras.loc[consequente], float(regra["confidence"])
                    )
        if (score_regras > 0).any():
            n_com_regra += 1
        ranking_regras = _ranking(score_regras, popularidade)
        for chave, valor in _metricas(ranking_regras, oculto).items():
            acumulado["Apriori + popularidade"][chave] += valor

        randomico = {chave: 0.0 for chave in ("hit1", "hit5", "mrr5")}
        for _ in range(n_repeticoes_aleatorio):
            scores = pd.Series(gerador.random(len(candidatos)), index=candidatos)
            ranking = _ranking(scores, popularidade)
            for chave, valor in _metricas(ranking, oculto).items():
                randomico[chave] += valor
        for chave in randomico:
            acumulado["Aleatório"][chave] += randomico[chave] / n_repeticoes_aleatorio

        n_clientes += 1
        candidatos_total += len(candidatos)

    if n_clientes == 0:
        raise ValueError("nenhum cliente com duas ou mais compras no teste")

    metricas = pd.DataFrame(
        {
            modelo: {chave: valor / n_clientes for chave, valor in valores.items()}
            for modelo, valores in acumulado.items()
        }
    ).T
    metricas.index.name = "modelo"

    return ResultadoRecomendacao(
        metricas=metricas,
        cobertura_regras=n_com_regra / n_clientes,
        n_clientes=n_clientes,
        n_repeticoes_aleatorio=n_repeticoes_aleatorio,
        candidatos_medios=candidatos_total / n_clientes,
    )
