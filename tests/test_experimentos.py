"""Testes da reprodução da resolução oficial e da grade de suporte."""

from __future__ import annotations

import numpy as np
import pytest

from apriori_games import experimentos


def test_resultado_oficial(dados):
    resultado = experimentos.reproduzir_resolucao_oficial(dados)
    assert resultado.n_itemsets == 173
    assert resultado.n_pares == 140
    assert resultado.n_regras_confianca == 280
    assert resultado.n_regras_lift == 12
    assert resultado.n_regras_conviccao == 19
    assert resultado.min_support == 0.35


def test_itemsets_oficiais(dados):
    resultado = experimentos.reproduzir_resolucao_oficial(dados)
    assert resultado.itemsets["tamanho"].value_counts().to_dict() == {1: 33, 2: 140}
    assert len(resultado.itemsets_2) == 140


def test_maior_lift(dados):
    resultado = experimentos.reproduzir_resolucao_oficial(dados)
    assert resultado.maior_lift == pytest.approx(1.389167, abs=1e-5)
    topo = resultado.regras_lift.sort_values("lift", ascending=False).iloc[0]
    assert topo["regra"] == "Far Cry 6 → Roblox"


def test_filtros(dados):
    resultado = experimentos.reproduzir_resolucao_oficial(dados)
    filtros = resultado.resumo_filtros
    assert list(filtros.index) == ["Confiança ≥ 0,40", "Lift ≥ 1,35", "Convicção ≥ 1,60"]
    assert filtros.loc["Confiança ≥ 0,40", "n_regras"] == 280
    assert filtros.loc["Lift ≥ 1,35", "n_regras"] == 12
    assert filtros.loc["Convicção ≥ 1,60", "n_regras"] == 19
    assert filtros["lift_maximo"].max() == pytest.approx(1.389167, abs=1e-5)


def test_regras_ajustadas(dados):
    resultado = experimentos.reproduzir_resolucao_oficial(dados)
    ajustadas = resultado.regras_lift_ajustadas
    assert len(ajustadas) == 12
    assert ajustadas["confianca_nula"].nunique() == 1
    assert ajustadas["confianca_nula"].iloc[0] == pytest.approx(0.6606, abs=1e-3)
    assert (ajustadas["excesso_confianca"] > 0).all()
    assert (ajustadas["lift_condicional"] < 1.15).all()


def test_grade_suporte(dados):
    grade = experimentos.grade_suporte(dados)
    assert list(grade.index) == [0.40, 0.35, 0.30, 0.25]
    assert list(grade.columns) == [
        "itemsets",
        "tamanho_1",
        "tamanho_2",
        "tamanho_3",
        "tamanho_4_mais",
    ]
    assert grade.loc[0.35, "itemsets"] == 173
    assert grade.loc[0.35, "tamanho_1"] == 33
    assert grade.loc[0.35, "tamanho_2"] == 140
    assert grade.loc[0.35, "tamanho_3"] == 0
    assert grade.loc[0.30, "itemsets"] == 554
    assert grade.loc[0.25, "itemsets"] == 3750
    assert grade.loc[0.25, "tamanho_3"] == 3189


def test_grade_validacao(dados):
    with pytest.raises(ValueError, match="suporte"):
        experimentos.grade_suporte(dados, supports=(0.0,))


def test_regras_para_relatorio(dados):
    resultado = experimentos.reproduzir_resolucao_oficial(dados)
    tabela = experimentos.regras_do_oficial_para_relatorio(resultado)
    assert len(tabela) == 12
    assert list(tabela.columns) == [
        "regra",
        "support",
        "confidence",
        "lift",
        "leverage",
        "conviction",
        "confianca_nula",
        "excesso_confianca",
        "lift_condicional",
    ]
    assert tabela.iloc[0]["regra"] == "Far Cry 6 → Roblox"
    assert np.isfinite(tabela.select_dtypes("number").to_numpy()).all()
