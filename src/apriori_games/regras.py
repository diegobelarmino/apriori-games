"""Itemsets frequentes, regras de associação e métricas explicadas.

O mlxtend implementa o Apriori e as métricas clássicas (suporte, confiança,
lift, leverage, conviction). Aqui os resultados são padronizados em português e
ganham uma leitura importante: o **lift condicional ao tamanho da cesta**, que
compara o suporte observado com o que se esperaria de cestas aleatórias com os
mesmos tamanhos.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

from . import cestas as modulo_cestas

METRICAS_VALIDAS = {
    "support",
    "confidence",
    "lift",
    "leverage",
    "conviction",
    "zhangs_metric",
}


def _validar_limiar(valor: float, nome: str) -> None:
    if not np.isfinite(valor):
        raise ValueError(f"{nome} precisa ser finito")


def itemsets_frequentes(
    cestas: pd.DataFrame,
    min_support: float = 0.35,
    max_len: int | None = None,
) -> pd.DataFrame:
    """Itemsets frequentes pelo Apriori do mlxtend."""
    _validar_limiar(min_support, "min_support")
    if not 0.0 < min_support <= 1.0:
        raise ValueError("min_support precisa estar em (0, 1]")
    if max_len is not None and max_len < 1:
        raise ValueError("max_len precisa ser positivo")

    itemsets = apriori(
        cestas,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len,
        verbose=0,
    )
    itemsets = itemsets.copy()
    itemsets["tamanho"] = itemsets["itemsets"].map(len).astype(int)
    itemsets = itemsets.sort_values(["tamanho", "support"], ascending=[True, False]).reset_index(
        drop=True
    )
    return itemsets[["support", "itemsets", "tamanho"]]


def gerar_regras(
    itemsets: pd.DataFrame,
    metric: str = "confidence",
    min_threshold: float = 0.4,
) -> pd.DataFrame:
    """Gera regras de associação a partir dos itemsets frequentes."""
    if metric not in METRICAS_VALIDAS:
        raise ValueError(f"métrica inválida: {metric}")
    _validar_limiar(min_threshold, "min_threshold")
    if itemsets.empty:
        return pd.DataFrame()

    base = itemsets[["support", "itemsets"]]
    regras = association_rules(base, metric=metric, min_threshold=min_threshold)
    return rotular_regras(regras)


def _texto_conjunto(conjunto: Any) -> str:
    return ", ".join(sorted(str(item) for item in conjunto))


def rotular_regras(regras: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta colunas legíveis: antecedente, consequente e regra."""
    if regras.empty:
        return regras.copy()
    resultado = regras.copy()
    resultado["antecedente"] = resultado["antecedents"].map(_texto_conjunto)
    resultado["consequente"] = resultado["consequents"].map(_texto_conjunto)
    resultado["regra"] = resultado["antecedente"] + " → " + resultado["consequente"]
    resultado["tamanho_antecedente"] = resultado["antecedents"].map(len).astype(int)
    resultado["tamanho_consequente"] = resultado["consequents"].map(len).astype(int)
    return resultado


def filtrar_regras(
    regras: pd.DataFrame,
    min_support: float | None = None,
    min_confidence: float | None = None,
    min_lift: float | None = None,
    min_conviction: float | None = None,
) -> pd.DataFrame:
    """Filtra regras por qualquer combinação das quatro métricas."""
    if regras.empty:
        return regras.copy()
    mascara = pd.Series(True, index=regras.index)
    if min_support is not None:
        mascara &= regras["support"] >= min_support
    if min_confidence is not None:
        mascara &= regras["confidence"] >= min_confidence
    if min_lift is not None:
        mascara &= regras["lift"] >= min_lift
    if min_conviction is not None:
        mascara &= regras["conviction"] >= min_conviction
    return regras.loc[mascara].copy()


def top_regras(regras: pd.DataFrame, por: str = "lift", n: int = 10) -> pd.DataFrame:
    """As ``n`` melhores regras segundo uma métrica."""
    if por not in regras.columns:
        raise ValueError(f"coluna inexistente para ordenar: {por}")
    if n < 1:
        raise ValueError("n precisa ser positivo")
    return regras.sort_values(por, ascending=False).head(n).copy()


def resumo_pares(cestas: pd.DataFrame) -> pd.DataFrame:
    """Métricas para todos os pares de jogos (combinações dois a dois).

    Devolve uma linha por par não ordenado. ``lift_marginal`` é o lift clássico
    (suporte do par dividido pelo produto das marginais); ``lift_condicional``
    divide o suporte pela probabilidade esperada do par sob o nulo que preserva
    o tamanho das cestas. É a diferença entre os dois que revela quanto do lift
    clássico vem só da heterogeneidade de tamanhos.
    """
    matriz = cestas.to_numpy(dtype=float)
    n, p = matriz.shape
    nomes = list(cestas.columns)
    if p < 2:
        raise ValueError("são necessários ao menos dois jogos")

    tamanhos = pd.Series(matriz.sum(axis=1))
    esperado_condicional = modulo_cestas.probabilidade_par_esperada(tamanhos, p)
    esperado_single = modulo_cestas.probabilidade_conjunto_esperada(tamanhos, p, 1)
    confianca_nula = esperado_condicional / esperado_single
    marginais = matriz.mean(axis=0)
    contagens = matriz.T @ matriz
    iu = np.triu_indices(p, 1)

    suporte = contagens[iu] / n
    suporte_a = marginais[iu[0]]
    suporte_b = marginais[iu[1]]
    esperado_independente = suporte_a * suporte_b
    lift_marginal = suporte / esperado_independente
    confianca_ab = suporte / suporte_a
    confianca_ba = suporte / suporte_b

    tabela = pd.DataFrame(
        {
            "a": [nomes[i] for i in iu[0]],
            "b": [nomes[j] for j in iu[1]],
            "support": suporte,
            "support_a": suporte_a,
            "support_b": suporte_b,
            "expected_independente": esperado_independente,
            "lift_marginal": lift_marginal,
            "leverage": suporte - esperado_independente,
            "expected_condicional": esperado_condicional,
            "lift_condicional": suporte / esperado_condicional,
            "confianca_ab": confianca_ab,
            "confianca_ba": confianca_ba,
            "confianca_nula": confianca_nula,
            "excesso_confianca_ab": confianca_ab - confianca_nula,
            "excesso_confianca_ba": confianca_ba - confianca_nula,
        }
    )
    return tabela.sort_values("support", ascending=False).reset_index(drop=True)


def ajustar_regras_cesta(regras: pd.DataFrame, cestas: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta a linha de base do nulo que preserva o tamanho das cestas.

    Para uma regra A → B com |A| = m, o suporte esperado de A ∪ B é
    ``E[(k)_(m+1) / (p)_(m+1)]`` e a confiança esperada é a razão entre esse
    valor e ``E[(k)_m / (p)_m]``. ``excesso_confianca`` é a confiança observada
    menos essa confiança nula.
    """
    if regras.empty:
        return regras.copy()
    matriz = cestas.to_numpy(dtype=float)
    p = matriz.shape[1]
    tamanhos = pd.Series(matriz.sum(axis=1))

    resultado = regras.copy()
    suportes_esperados: list[float] = []
    confiancas_nulas: list[float] = []

    for antecedente in resultado["antecedents"]:
        m = len(antecedente)
        esperado_uniao = modulo_cestas.probabilidade_conjunto_esperada(tamanhos, p, m + 1)
        esperado_antecedente = modulo_cestas.probabilidade_conjunto_esperada(tamanhos, p, m)
        suportes_esperados.append(esperado_uniao)
        confiancas_nulas.append(
            esperado_uniao / esperado_antecedente if esperado_antecedente else np.nan
        )

    resultado["suporte_esperado_condicional"] = suportes_esperados
    resultado["confianca_nula"] = confiancas_nulas
    resultado["excesso_confianca"] = resultado["confidence"] - resultado["confianca_nula"]
    resultado["lift_condicional"] = resultado["support"] / resultado["suporte_esperado_condicional"]
    return resultado


def resumo_regras(regras: pd.DataFrame) -> dict[str, float]:
    """Resumo das métricas de um conjunto de regras."""
    if regras.empty:
        return {"n_regras": 0}
    return {
        "n_regras": int(len(regras)),
        "suporte_medio": float(regras["support"].mean()),
        "confianca_media": float(regras["confidence"].mean()),
        "lift_medio": float(regras["lift"].mean()),
        "lift_maximo": float(regras["lift"].max()),
        "conviccao_media": float(regras["conviction"].mean()),
        "conviccao_maxima": float(regras["conviction"].max()),
    }
