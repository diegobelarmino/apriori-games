"""Testes de itemsets, regras e métricas de associação."""

from __future__ import annotations

import pandas as pd
import pytest

from apriori_games import regras as modulo


def test_itemsets_oficiais(cestas):
    itemsets = modulo.itemsets_frequentes(cestas, min_support=0.35)
    assert len(itemsets) == 173
    contagem = itemsets["tamanho"].value_counts().to_dict()
    assert contagem == {1: 33, 2: 140}
    pares = itemsets[itemsets["tamanho"] == 2]
    assert pares["support"].between(0.35, 0.40).all()


def test_itemsets_por_suporte(cestas):
    assert len(modulo.itemsets_frequentes(cestas, min_support=0.40)) == 33
    q30 = modulo.itemsets_frequentes(cestas, min_support=0.30)
    assert len(q30) == 554
    assert q30["tamanho"].value_counts().to_dict() == {1: 33, 2: 520, 3: 1}
    q25 = modulo.itemsets_frequentes(cestas, min_support=0.25)
    assert len(q25) == 3750
    assert q25["tamanho"].value_counts().to_dict() == {1: 33, 2: 528, 3: 3189}


def test_itemsets_max_len(cestas):
    itemsets = modulo.itemsets_frequentes(cestas, min_support=0.35, max_len=1)
    assert len(itemsets) == 33
    assert (itemsets["tamanho"] == 1).all()


def test_itemsets_validacoes(cestas):
    with pytest.raises(ValueError, match="min_support"):
        modulo.itemsets_frequentes(cestas, min_support=0)
    with pytest.raises(ValueError, match="min_support"):
        modulo.itemsets_frequentes(cestas, min_support=1.1)
    with pytest.raises(ValueError, match="max_len"):
        modulo.itemsets_frequentes(cestas, min_support=0.35, max_len=0)


def test_regras_confianca(cestas):
    itemsets = modulo.itemsets_frequentes(cestas, min_support=0.35)
    regras = modulo.gerar_regras(itemsets, metric="confidence", min_threshold=0.40)
    assert len(regras) == 280
    assert (regras["confidence"] >= 0.40).all()
    assert set(regras["tamanho_antecedente"]) == {1}
    assert set(regras["tamanho_consequente"]) == {1}
    assert {"antecedente", "consequente", "regra"}.issubset(regras.columns)


def test_regras_lift(cestas):
    itemsets = modulo.itemsets_frequentes(cestas, min_support=0.35)
    regras = modulo.gerar_regras(itemsets, metric="lift", min_threshold=1.35)
    assert len(regras) == 12
    assert (regras["lift"] >= 1.35).all()


def test_regras_conviccao(cestas):
    itemsets = modulo.itemsets_frequentes(cestas, min_support=0.35)
    regras = modulo.gerar_regras(itemsets, metric="conviction", min_threshold=1.60)
    assert len(regras) == 19
    assert (regras["conviction"] >= 1.60).all()


def test_maior_lift(cestas):
    itemsets = modulo.itemsets_frequentes(cestas, min_support=0.35)
    regras = modulo.gerar_regras(itemsets, metric="lift", min_threshold=1.35)
    melhor = regras.sort_values("lift", ascending=False).iloc[0]
    assert melhor["regra"] == "Far Cry 6 → Roblox"
    assert melhor["support"] == pytest.approx(0.350254, abs=1e-5)
    assert melhor["confidence"] == pytest.approx(0.726316, abs=1e-5)
    assert melhor["lift"] == pytest.approx(1.389167, abs=1e-5)
    assert melhor["leverage"] == pytest.approx(0.098122, abs=1e-5)
    assert melhor["conviction"] == pytest.approx(1.74346, abs=1e-5)


def test_metricas_invalidas(cestas):
    itemsets = modulo.itemsets_frequentes(cestas, min_support=0.35)
    with pytest.raises(ValueError, match="métrica"):
        modulo.gerar_regras(itemsets, metric="desconhecida", min_threshold=1.0)


def test_itemsets_vazio_retorna_vazio(cestas):
    itemsets = modulo.itemsets_frequentes(cestas, min_support=0.35).iloc[0:0]
    assert modulo.gerar_regras(itemsets).empty


def test_rotular_regras(cestas):
    itemsets = modulo.itemsets_frequentes(cestas, min_support=0.35)
    regras = modulo.gerar_regras(itemsets, metric="lift", min_threshold=1.35)
    for _, linha in regras.head(5).iterrows():
        assert linha["regra"] == f"{linha['antecedente']} → {linha['consequente']}"


def test_filtrar_regras(cestas):
    itemsets = modulo.itemsets_frequentes(cestas, min_support=0.35)
    regras = modulo.gerar_regras(itemsets, metric="confidence", min_threshold=0.40)
    filtradas = modulo.filtrar_regras(
        regras, min_confidence=0.70, min_lift=1.33, min_conviction=1.6, min_support=0.35
    )
    assert len(filtradas) < len(regras)
    assert (filtradas["confidence"] >= 0.70).all()
    assert (filtradas["lift"] >= 1.33).all()
    assert (filtradas["conviction"] >= 1.6).all()


def test_top_regras(cestas):
    itemsets = modulo.itemsets_frequentes(cestas, min_support=0.35)
    regras = modulo.gerar_regras(itemsets, metric="confidence", min_threshold=0.40)
    top = modulo.top_regras(regras, por="lift", n=5)
    assert len(top) == 5
    assert top["lift"].is_monotonic_decreasing
    with pytest.raises(ValueError, match="coluna"):
        modulo.top_regras(regras, por="inexistente")
    with pytest.raises(ValueError, match="positivo"):
        modulo.top_regras(regras, n=0)


def test_resumo_pares(cestas):
    pares = modulo.resumo_pares(cestas)
    assert len(pares) == 528
    assert {
        "a",
        "b",
        "support",
        "lift_marginal",
        "lift_condicional",
        "expected_condicional",
        "confianca_nula",
        "excesso_confianca_ab",
        "excesso_confianca_ba",
    }.issubset(pares.columns)
    assert pares["expected_condicional"].nunique() == 1
    assert pares["expected_condicional"].iloc[0] == pytest.approx(0.3387139, abs=1e-6)
    assert pares["support"].mean() == pytest.approx(0.3387139, abs=1e-6)
    assert pares["lift_marginal"].mean() == pytest.approx(1.289105, abs=1e-5)
    assert pares["lift_marginal"].max() == pytest.approx(1.389167, abs=1e-5)
    assert pares["lift_condicional"].mean() == pytest.approx(1.0, abs=1e-9)
    assert pares["lift_condicional"].max() == pytest.approx(1.128984, abs=1e-5)
    assert int((pares["lift_marginal"] > 1.35).sum()) == 26


def test_pares_validacao_erro(cestas):
    with pytest.raises(ValueError, match="dois jogos"):
        modulo.resumo_pares(cestas.iloc[:, :1])


def test_ajustar_regras_cesta(cestas):
    itemsets = modulo.itemsets_frequentes(cestas, min_support=0.35)
    regras = modulo.gerar_regras(itemsets, metric="lift", min_threshold=1.35)
    ajustadas = modulo.ajustar_regras_cesta(regras, cestas)
    assert {
        "confianca_nula",
        "excesso_confianca",
        "lift_condicional",
        "suporte_esperado_condicional",
    }.issubset(ajustadas.columns)
    assert ajustadas["confianca_nula"].nunique() == 1
    assert ajustadas["confianca_nula"].iloc[0] == pytest.approx(0.6606, abs=1e-3)
    esperado = (ajustadas["confidence"] - ajustadas["confianca_nula"]).to_numpy()
    assert ajustadas["excesso_confianca"].to_numpy() == pytest.approx(esperado)
    assert (ajustadas["excesso_confianca"] > 0).all()
    assert (ajustadas["lift_condicional"] < 1.15).all()


def test_ajustar_vazio(cestas):
    vazio = pd.DataFrame()
    assert modulo.ajustar_regras_cesta(vazio, cestas).empty


def test_resumo_regras(cestas):
    itemsets = modulo.itemsets_frequentes(cestas, min_support=0.35)
    regras = modulo.gerar_regras(itemsets, metric="lift", min_threshold=1.35)
    resumo = modulo.resumo_regras(regras)
    assert resumo["n_regras"] == 12
    assert resumo["lift_maximo"] == pytest.approx(1.389167, abs=1e-5)
    assert modulo.resumo_regras(pd.DataFrame()) == {"n_regras": 0}
