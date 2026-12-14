"""Testes da validação em holdout."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from apriori_games import validacao as modulo


def test_dividir_cestas(cestas):
    treino, teste = modulo.dividir_cestas(cestas, seed=7)
    assert len(treino) + len(teste) == len(cestas)
    assert len(treino) == 296
    assert len(teste) == 295
    assert set(treino.index).isdisjoint(set(teste.index))
    assert set(treino.index) | set(teste.index) == set(cestas.index)
    assert treino.shape[1] == teste.shape[1] == 33


def test_dividir_reprodutivel(cestas):
    primeiro = modulo.dividir_cestas(cestas, seed=7)
    segundo = modulo.dividir_cestas(cestas, seed=7)
    assert primeiro[0].index.equals(segundo[0].index)
    assert primeiro[1].index.equals(segundo[1].index)


def test_dividir_validacoes(cestas):
    with pytest.raises(ValueError, match="fracao_treino"):
        modulo.dividir_cestas(cestas, fracao_treino=0)
    with pytest.raises(ValueError, match="quatro"):
        modulo.dividir_cestas(cestas.head(3))


def test_descobrir_regras(cestas):
    treino, _ = modulo.dividir_cestas(cestas, seed=7)
    itemsets, regras = modulo.descobrir_regras(treino)
    assert len(itemsets) == 166
    assert itemsets["tamanho"].value_counts().to_dict() == {1: 33, 2: 133}
    assert len(regras) == 262
    assert (regras["tamanho_antecedente"] == 1).all()
    assert (regras["tamanho_consequente"] == 1).all()
    assert (regras["lift"] >= 1.20).all()


def test_validar_regras(cestas):
    treino, teste = modulo.dividir_cestas(cestas, seed=7)
    _, regras = modulo.descobrir_regras(treino)
    validado = modulo.validar_regras(regras, teste)
    assert len(validado) == len(regras)
    for coluna in (
        "support_teste",
        "confidence_teste",
        "lift_teste",
        "lift_condicional_teste",
        "confianca_nula_teste",
        "excesso_confianca_teste",
    ):
        assert coluna in validado.columns
        assert validado[coluna].notna().all()
    assert validado["support_teste"].between(0, 1).all()
    assert validado["confidence_teste"].between(0, 1).all()
    assert validado["lift_teste"].between(0, 3).all()


def test_validacao_nao_repete_lift(cestas):
    treino, teste = modulo.dividir_cestas(cestas, seed=7)
    _, regras = modulo.descobrir_regras(treino)
    validado = modulo.validar_regras(regras, teste)
    correlacao = validado["lift_treino"].corr(validado["lift_teste"])
    assert correlacao == pytest.approx(-0.0204, abs=0.01)
    topo = modulo.top_validacao(validado, 10)
    assert topo["lift_teste"].mean() < validado["lift_teste"].mean() + 0.01


def test_resumo_validacao(cestas):
    treino, teste = modulo.dividir_cestas(cestas, seed=7)
    _, regras = modulo.descobrir_regras(treino)
    validado = modulo.validar_regras(regras, teste)
    resumo = modulo.resumo_validacao(validado)
    assert resumo["n_regras"] == 262
    assert resumo["n_regras_pares"] == 262
    assert resumo["correlacao_lift_pearson"] == pytest.approx(-0.0204, abs=0.01)
    assert resumo["correlacao_lift_spearman"] == pytest.approx(-0.0371, abs=0.01)
    assert resumo["lift_teste_medio"] == pytest.approx(1.2872, abs=0.01)
    assert resumo["lift_condicional_teste_medio"] == pytest.approx(1.0119, abs=0.02)
    assert 0 <= resumo["fracao_lift_teste_1_35"] <= 1


def test_resumo_vazio():
    assert modulo.resumo_validacao(pd.DataFrame()) == {"n_regras": 0}


def test_top_validacao(cestas):
    treino, teste = modulo.dividir_cestas(cestas, seed=7)
    _, regras = modulo.descobrir_regras(treino)
    validado = modulo.validar_regras(regras, teste)
    topo = modulo.top_validacao(validado, 7)
    assert len(topo) == 7
    assert topo["lift_treino"].is_monotonic_decreasing
    with pytest.raises(ValueError, match="positivo"):
        modulo.top_validacao(validado, 0)


def test_avaliar_holdout(cestas):
    resultado = modulo.avaliar_holdout(cestas, seed=7)
    assert resultado.seed == 7
    assert len(resultado.treino) == 296
    assert len(resultado.teste) == 295
    assert len(resultado.itemsets_treino) == 166
    assert len(resultado.regras_treino) == 262
    assert len(resultado.validado) == 262
    assert np.isfinite(list(resultado.resumo.values())).all()


def test_multiplos_splits(cestas):
    tabela = modulo.avaliar_multiplos_splits(cestas, n_splits=3)
    assert tabela.shape == (3, 8)
    assert list(tabela.index) == [1, 2, 3]
    assert list(tabela.columns) == [
        "n_regras",
        "correlacao_lift",
        "correlacao_spearman",
        "lift_teste_medio",
        "lift_teste_top10",
        "fracao_lift_teste_1_35",
        "lift_condicional_teste_medio",
        "excesso_confianca_teste_medio",
    ]
    assert np.isfinite(tabela.to_numpy()).all()
    assert (tabela["n_regras"] > 0).all()


def test_multiplos_splits_reprodutivel(cestas):
    primeira = modulo.avaliar_multiplos_splits(cestas, n_splits=2)
    segunda = modulo.avaliar_multiplos_splits(cestas, n_splits=2)
    assert primeira.equals(segunda)


def test_resumo_splits(cestas):
    tabela = modulo.avaliar_multiplos_splits(cestas, n_splits=3)
    resumo = modulo.resumo_splits(tabela)
    assert resumo["n_splits"] == 3
    assert resumo["correlacao_minima"] <= resumo["correlacao_media"] <= resumo["correlacao_maxima"]
    assert 0 <= resumo["fracao_negativa"] <= 1
    assert resumo["lift_teste_medio"] > 1
    assert resumo["lift_teste_top10_medio"] > 1


def test_resumo_splits_vazio():
    assert modulo.resumo_splits(pd.DataFrame()) == {"n_splits": 0}


def test_multiplos_splits_validacao(cestas):
    with pytest.raises(ValueError, match="positivo"):
        modulo.avaliar_multiplos_splits(cestas, n_splits=0)
