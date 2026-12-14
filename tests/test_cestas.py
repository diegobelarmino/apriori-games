"""Testes da matriz de cestas e das probabilidades sob o nulo."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from apriori_games import cestas as modulo


def test_formato_da_matriz(cestas):
    assert cestas.shape == (591, 33)
    assert cestas.dtypes.eq(bool).all()
    assert cestas.index.name == "Client ID"
    assert cestas.columns.name is None


def test_densidade(cestas):
    assert modulo.densidade(cestas) == pytest.approx(10000 / (591 * 33), abs=1e-12)


def test_tamanhos_sao_positivos_e_limitados(cestas):
    tamanhos = modulo.tamanhos(cestas)
    assert len(tamanhos) == 591
    assert tamanhos.min() == 1
    assert tamanhos.max() == 33
    assert tamanhos.sum() == 10000


def test_cada_linha_tem_ao_menos_um_jogo(cestas):
    assert (cestas.sum(axis=1) >= 1).all()


def test_probabilidade_conjunto(cestas):
    tamanhos = modulo.tamanhos(cestas)
    p1 = modulo.probabilidade_conjunto_esperada(tamanhos, 33, 1)
    p2 = modulo.probabilidade_conjunto_esperada(tamanhos, 33, 2)
    p33 = modulo.probabilidade_conjunto_esperada(tamanhos, 33, 33)
    assert p1 == pytest.approx(tamanhos.mean() / 33, abs=1e-12)
    assert p2 == pytest.approx(np.mean(tamanhos * (tamanhos - 1)) / (33 * 32), abs=1e-12)
    assert p33 == pytest.approx((tamanhos == 33).mean(), abs=1e-12)


def test_probabilidade_par_esperada(cestas):
    tamanhos = modulo.tamanhos(cestas)
    assert modulo.probabilidade_par_esperada(tamanhos, 33) == pytest.approx(
        0.33871391580782445, abs=1e-12
    )


def test_probabilidade_validacoes(cestas):
    tamanhos = modulo.tamanhos(cestas)
    with pytest.raises(ValueError, match="inválido"):
        modulo.probabilidade_conjunto_esperada(tamanhos, 33, -1)
    with pytest.raises(ValueError, match="inválido"):
        modulo.probabilidade_conjunto_esperada(tamanhos, 33, 34)
    with pytest.raises(ValueError, match="positivo"):
        modulo.probabilidade_conjunto_esperada(tamanhos, 0, 1)


def test_correlacoes_binarias(cestas):
    correlacoes = modulo.correlacoes_binarias(cestas)
    assert correlacoes.shape == (33, 33)
    assert np.allclose(np.diag(correlacoes), 1.0)
    fora = correlacoes.to_numpy()[~np.eye(33, dtype=bool)]
    assert np.allclose(fora, fora, atol=1e-12)
    assert np.all(fora > 0)
    assert correlacoes.equals(correlacoes.T)


def test_cestas_e_dados_consistentes(dados, cestas):
    assert int(cestas.to_numpy().sum()) == dados.n_registros
    assert cestas.loc["CLIENT-0001", "Minecraft"] in (True, False)
    # todo par cliente-jogo do CSV está marcado na matriz
    for _, linha in dados.tabela.head(50).iterrows():
        assert cestas.loc[linha["Client ID"], linha["Game Name"]]


def test_tamanhos_indice(cestas):
    tamanhos = modulo.tamanhos(cestas)
    assert tamanhos.index.name == "Client ID"
    assert tamanhos.name == "jogos"
    assert pd.api.types.is_integer_dtype(tamanhos)
