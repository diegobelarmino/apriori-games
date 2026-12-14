"""Testes do modelo nulo que preserva o tamanho das cestas."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from apriori_games import nulo


def test_simular_cestas_preserva_tamanhos(cestas):
    tamanhos = cestas.sum(axis=1).to_numpy()
    simulada = nulo.simular_cestas(tamanhos, cestas.shape[1], seed=3)
    assert simulada.shape == cestas.shape
    assert simulada.dtype == bool
    assert np.array_equal(simulada.sum(axis=1), tamanhos)


def test_simular_cestas_reprodutivel(cestas):
    tamanhos = cestas.sum(axis=1).to_numpy()
    primeira = nulo.simular_cestas(tamanhos, cestas.shape[1], seed=9)
    segunda = nulo.simular_cestas(tamanhos, cestas.shape[1], seed=9)
    assert np.array_equal(primeira, segunda)


def test_simular_cestas_validacoes():
    with pytest.raises(ValueError, match="inválidos"):
        nulo.simular_cestas(np.array([]), 33)
    with pytest.raises(ValueError, match="entre 1"):
        nulo.simular_cestas(np.array([0, 1]), 33)
    with pytest.raises(ValueError, match="entre 1"):
        nulo.simular_cestas(np.array([34]), 33)


def test_estatisticas_observadas(cestas):
    observado = nulo.estatisticas_observadas(cestas)
    assert set(nulo.ESTATISTICAS).issubset(observado)
    assert observado["suporte_par_medio"] == pytest.approx(0.3387139, abs=1e-6)
    assert observado["lift_marginal_max"] == pytest.approx(1.389167, abs=1e-5)
    assert observado["lift_condicional_max"] == pytest.approx(1.128984, abs=1e-5)
    assert observado["pares_lift_marginal_1_35"] == 26
    assert observado["excesso_confianca_max"] > 0


def test_simulacao_nula(cestas):
    tabela = nulo.simulacao_nula(cestas, n_repeticoes=5, seed=2)
    assert tabela.shape == (5, len(nulo.ESTATISTICAS))
    assert list(tabela.columns) == list(nulo.ESTATISTICAS)
    assert (tabela["suporte_par_medio"] - 0.3387139).abs().max() < 1e-6
    assert (tabela["dispersao"] > 0).all()


def test_simulacao_nula_validacoes(cestas):
    with pytest.raises(ValueError, match="positivo"):
        nulo.simulacao_nula(cestas, n_repeticoes=0)


def test_resumo_nulo(cestas):
    observado = nulo.estatisticas_observadas(cestas)
    simulacao = nulo.simulacao_nula(cestas, n_repeticoes=10, seed=1)
    resumo = nulo.resumo_nulo(observado, simulacao)
    assert set(resumo.index) == set(nulo.ESTATISTICAS_TESTE)
    assert list(resumo.columns) == [
        "observado",
        "media_nula",
        "p05_nula",
        "p95_nula",
        "maximo_nulo",
        "p_valor",
    ]
    assert resumo["p_valor"].between(0, 1).all()
    assert (resumo["p05_nula"] <= resumo["media_nula"]).all()
    assert (resumo["media_nula"] <= resumo["p95_nula"]).all()


def test_resumo_nulo_estatistica_desconhecida(cestas):
    observado = nulo.estatisticas_observadas(cestas)
    simulacao = nulo.simulacao_nula(cestas, n_repeticoes=3, seed=1)
    with pytest.raises(ValueError, match="ausente"):
        nulo.resumo_nulo(observado, simulacao, estatisticas=("inexistente",))


def test_resumo_nulo_vazio():
    with pytest.raises(ValueError, match="vazia"):
        nulo.resumo_nulo({}, pd.DataFrame())


def test_observado_e_tipico_do_nulo(cestas):
    observado = nulo.estatisticas_observadas(cestas)
    simulacao = nulo.simulacao_nula(cestas, n_repeticoes=30, seed=42)
    resumo = nulo.resumo_nulo(observado, simulacao)
    # O observado não deve estar na cauda superior do nulo.
    assert resumo.loc["lift_marginal_max", "p_valor"] > 0.5
    assert resumo.loc["lift_condicional_max", "p_valor"] > 0.2
