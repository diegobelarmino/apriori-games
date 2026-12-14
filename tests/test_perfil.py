"""Testes da análise exploratória."""

from __future__ import annotations

import pytest

from apriori_games import perfil


def test_resumo_cestas(dados):
    resumo = perfil.resumo_cestas(dados)
    assert resumo["clientes"] == 591
    assert resumo["jogos_no_catalogo"] == 33
    assert resumo["media"] == pytest.approx(16.920473773265652, rel=1e-9)
    assert resumo["desvio_padrao"] == pytest.approx(9.404765, abs=1e-5)
    assert resumo["minimo"] == 1
    assert resumo["mediana"] == 17
    assert resumo["maximo"] == 33
    assert resumo["densidade"] == pytest.approx(10000 / (591 * 33), abs=1e-12)


def test_distribuicao_tamanhos(dados):
    tabela = perfil.distribuicao_tamanhos(dados)
    assert tabela.shape == (33, 3)
    assert list(tabela.index) == list(range(1, 34))
    assert tabela["n"].sum() == 591
    assert tabela["percentual"].sum() == pytest.approx(100.0, abs=1e-9)
    assert (tabela["n"] > 0).all()
    assert tabela["esperado_uniforme"].nunique() == 1


def test_tamanhos_extremos(dados):
    assert perfil.clientes_com_um_jogo(dados) == 17
    assert perfil.clientes_com_todos_os_jogos(dados) == 22
    assert perfil.percentual_com_um_ou_todos(dados) == pytest.approx(100 * 39 / 591)


def test_frequencia_jogos(dados):
    tabela = perfil.frequencia_jogos(dados)
    assert tabela.shape == (33, 3)
    assert list(tabela.columns) == ["game_id", "compras", "penetracao"]
    assert tabela["compras"].sum() == 10000
    assert tabela["compras"].is_monotonic_decreasing
    assert tabela["compras"].max() == 331
    assert tabela["compras"].min() == 284
    assert tabela.iloc[0].name == "Call of Duty: Modern Warfare"
    assert tabela["penetracao"].between(40, 60).all()


def test_penetracao_e_percentual_de_clientes(dados):
    tabela = perfil.frequencia_jogos(dados)
    assert tabela.loc["Call of Duty: Modern Warfare", "penetracao"] == pytest.approx(
        100 * 331 / 591
    )
    assert tabela.loc["Roblox", "penetracao"] == pytest.approx(100 * 309 / 591)


def test_top_jogos(dados):
    tabela = perfil.top_jogos(dados, n=5)
    assert len(tabela) == 5
    assert list(tabela.index) == list(perfil.frequencia_jogos(dados).head(5).index)
    with pytest.raises(ValueError, match="positivo"):
        perfil.top_jogos(dados, n=0)


def test_teste_uniformidade_tamanhos(dados):
    resultado = perfil.teste_uniformidade_tamanhos(dados)
    assert resultado["graus_liberdade"] == 32
    assert resultado["p_valor"] == pytest.approx(0.183533, abs=1e-5)
    assert resultado["estatistica"] == pytest.approx(39.015228, abs=1e-5)
    assert resultado["esperado_por_tamanho"] == pytest.approx(591 / 33)


def test_teste_uniformidade_jogos(dados):
    resultado = perfil.teste_uniformidade_jogos(dados)
    assert resultado["graus_liberdade"] == 32
    assert resultado["p_valor"] == pytest.approx(0.998006, abs=1e-5)
    assert resultado["esperado_por_jogo"] == pytest.approx(10000 / 33)
