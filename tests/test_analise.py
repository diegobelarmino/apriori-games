"""Testes da execução completa da análise."""

from __future__ import annotations

import pytest

from apriori_games.analise import executar


def test_estrutura(analise):
    assert analise.dados.n_registros == 10000
    assert analise.cestas.shape == (591, 33)
    assert analise.frequencia_jogos.shape == (33, 3)
    assert analise.pares.shape == (528, 15)
    assert analise.correlacoes.shape == (33, 33)
    assert analise.nulo_simulacao.shape == (20, 10)
    assert analise.nulo_resumo.shape == (6, 6)


def test_resumo(analise):
    resumo = analise.resumo()
    assert resumo["registros"] == 10000
    assert resumo["clientes"] == 591
    assert resumo["jogos"] == 33
    assert resumo["itemsets_oficial"] == 173
    assert resumo["pares_oficial"] == 140
    assert resumo["regras_confianca"] == 280
    assert resumo["regras_lift"] == 12
    assert resumo["regras_conviccao"] == 19
    assert resumo["maior_lift"] == pytest.approx(1.389167, abs=1e-5)
    assert resumo["lift_condicional_medio_pares"] == pytest.approx(1.0, abs=1e-9)


def test_testes_de_uniformidade(analise):
    assert analise.chi2_tamanhos["p_valor"] > 0.05
    assert analise.chi2_jogos["p_valor"] > 0.05


def test_nulo_nao_rejeita(analise):
    assert analise.nulo_resumo.loc["lift_marginal_max", "p_valor"] > 0.5
    assert analise.nulo_resumo.loc["lift_condicional_max", "p_valor"] > 0.2


def test_correlacoes_resumo(analise):
    assert analise.correlacoes_resumo["minima"] > 0
    assert analise.correlacoes_resumo["maxima"] < 1
    assert analise.correlacoes_resumo["media"] == pytest.approx(0.33, abs=0.05)


def test_validacao(analise):
    assert analise.validacao is not None
    resumo = analise.validacao.resumo
    assert resumo["n_regras"] == 262
    assert resumo["correlacao_lift_pearson"] == pytest.approx(-0.02, abs=0.02)
    assert resumo["lift_teste_medio"] == pytest.approx(1.29, abs=0.02)


def test_splits_e_recomendacao(analise):
    assert analise.validacao_splits is not None
    assert analise.validacao_splits.shape == (3, 8)
    assert analise.validacao_splits_resumo is not None
    assert analise.validacao_splits_resumo["n_splits"] == 3
    assert analise.recomendacao is not None
    assert analise.recomendacao.metricas.shape == (3, 3)
    assert "hit5_apriori" in analise.resumo()
    assert "correlacao_media_splits" in analise.resumo()


def test_pares(analise):
    pares = analise.pares
    assert pares["lift_marginal"].between(1.1, 1.4).all()
    assert pares["lift_condicional"].between(0.8, 1.2).all()
    assert (pares["support"] > 0).all()


def test_tabelas_sem_nan(analise):
    for tabela in (
        analise.distribuicao_tamanhos,
        analise.frequencia_jogos,
        analise.correlacoes,
        analise.pares,
        analise.grade_suporte,
        analise.nulo_resumo,
        analise.oficial.regras_confianca,
        analise.validacao.validado,
    ):
        assert not tabela.isna().any().any()


def test_sem_validacao():
    resultado = executar(n_simulacoes=5, com_validacao=False)
    assert resultado.validacao is None
    assert resultado.validacao_splits is None
    assert resultado.validacao_splits_resumo is None
    assert resultado.recomendacao is None
    assert resultado.resumo()["itemsets_oficial"] == 173


def test_nulo_reprodutivel():
    primeiro = executar(n_simulacoes=5, com_validacao=False)
    segundo = executar(n_simulacoes=5, com_validacao=False)
    assert primeiro.nulo_simulacao.equals(segundo.nulo_simulacao)
    assert primeiro.nulo_resumo.equals(segundo.nulo_resumo)
