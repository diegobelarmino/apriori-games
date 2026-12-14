"""Testes da avaliação de próximo item (recomendação)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from apriori_games import recomendacao


def test_resultado_da_recomendacao(analise):
    resultado = analise.recomendacao
    assert resultado is not None
    assert resultado.n_clientes == 288
    assert resultado.metricas.shape == (3, 3)
    assert list(resultado.metricas.index) == [
        "Popularidade",
        "Apriori + popularidade",
        "Aleatório",
    ]
    assert list(resultado.metricas.columns) == ["hit1", "hit5", "mrr5"]
    assert resultado.metricas.to_numpy().min() >= 0
    assert resultado.metricas.to_numpy().max() <= 1
    assert 0 <= resultado.cobertura_regras <= 1
    assert resultado.cobertura_regras > 0.9
    assert 10 < resultado.candidatos_medios < 25


def test_aleatorio_e_baseline_forte(analise):
    resultado = analise.recomendacao
    assert resultado is not None
    assert (
        resultado.metricas.loc["Aleatório", "hit5"]
        >= resultado.metricas.loc["Popularidade", "hit5"]
    )
    assert (
        resultado.metricas.loc["Aleatório", "hit5"]
        >= resultado.metricas.loc["Apriori + popularidade", "hit5"]
    )


def test_recomendacao_reprodutivel(analise):
    assert analise.validacao is not None
    primeira = recomendacao.avaliar(
        analise.validacao.treino,
        analise.validacao.teste,
        analise.validacao.regras_treino,
        seed=11,
        n_repeticoes_aleatorio=5,
    )
    segunda = recomendacao.avaliar(
        analise.validacao.treino,
        analise.validacao.teste,
        analise.validacao.regras_treino,
        seed=11,
        n_repeticoes_aleatorio=5,
    )
    assert primeira.metricas.equals(segunda.metricas)
    assert primeira.cobertura_regras == segunda.cobertura_regras


def test_recomendacao_validacoes(analise):
    assert analise.validacao is not None
    with pytest.raises(ValueError, match="positivo"):
        recomendacao.avaliar(
            analise.validacao.treino,
            analise.validacao.teste,
            analise.validacao.regras_treino,
            n_repeticoes_aleatorio=0,
        )


def test_metricas_basicas():
    ranking = ["a", "b", "c", "d", "e", "f"]
    metricas = recomendacao._metricas(ranking, "b")
    assert metricas["hit1"] == 0.0
    assert metricas["hit5"] == 1.0
    assert metricas["mrr5"] == pytest.approx(0.5)
    metricas = recomendacao._metricas(ranking, "g")
    assert metricas["hit5"] == 0.0
    assert np.isclose(metricas["mrr5"], 0.0)


def test_ranking_usa_popularidade_no_empate():
    scores = pd.Series([0.0, 0.0], index=["a", "b"])
    popularidade = pd.Series([0.2, 0.8], index=["a", "b"])
    assert recomendacao._ranking(scores, popularidade) == ["b", "a"]
