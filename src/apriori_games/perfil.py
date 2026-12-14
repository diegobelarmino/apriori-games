"""Análise exploratória do dataset de games e dos tamanhos de cesta."""

from __future__ import annotations

import pandas as pd
from scipy.stats import chisquare

from . import cestas as modulo_cestas
from .dados import COLUNA_JOGO, COLUNA_JOGO_ID, DadosGames


def resumo_cestas(dados: DadosGames) -> pd.Series:
    """Estatísticas descritivas do número de jogos por cliente."""
    matriz = modulo_cestas.construir_cestas(dados)
    serie = modulo_cestas.tamanhos(matriz).astype(float)
    resumo = pd.Series(
        {
            "clientes": int(serie.size),
            "jogos_no_catalogo": int(matriz.shape[1]),
            "media": float(serie.mean()),
            "desvio_padrao": float(serie.std()),
            "minimo": float(serie.min()),
            "q1": float(serie.quantile(0.25)),
            "mediana": float(serie.median()),
            "q3": float(serie.quantile(0.75)),
            "maximo": float(serie.max()),
            "assimetria": float(serie.skew()),
            "curtose": float(serie.kurt()),
            "densidade": modulo_cestas.densidade(matriz),
        },
        name="valor",
    )
    resumo.index.name = "metrica"
    return resumo


def distribuicao_tamanhos(dados: DadosGames) -> pd.DataFrame:
    """Contagem de clientes por tamanho de cesta (1 a 33 jogos)."""
    matriz = modulo_cestas.construir_cestas(dados)
    serie = modulo_cestas.tamanhos(matriz)
    n_jogos = matriz.shape[1]
    contagem = serie.value_counts().reindex(range(1, n_jogos + 1), fill_value=0).sort_index()
    tabela = pd.DataFrame(
        {
            "n": contagem.astype(int).to_numpy(),
            "percentual": 100.0 * contagem.to_numpy() / len(serie),
            "esperado_uniforme": len(serie) / n_jogos,
        },
        index=contagem.index,
    )
    tabela.index.name = "jogos_por_cliente"
    return tabela


def frequencia_jogos(dados: DadosGames) -> pd.DataFrame:
    """Compras e penetração de cada jogo, ordenados do mais para o menos vendido.

    ``penetracao`` é o percentual de clientes que compraram o jogo — a mesma
    conta pedida no enunciado (``contagem / clientes únicos × 100``).
    """
    tabela = dados.tabela
    contagem = tabela[COLUNA_JOGO].value_counts()
    penetracao = 100.0 * contagem / dados.n_clientes
    ids = tabela.drop_duplicates(COLUNA_JOGO).set_index(COLUNA_JOGO)[COLUNA_JOGO_ID]

    resultado = pd.DataFrame(
        {
            "game_id": ids.reindex(contagem.index),
            "compras": contagem.astype(int),
            "penetracao": penetracao.astype(float),
        }
    )
    resultado = resultado.sort_values(["compras", COLUNA_JOGO], ascending=[False, True])
    resultado.index.name = COLUNA_JOGO
    return resultado


def teste_uniformidade_tamanhos(dados: DadosGames) -> dict[str, float]:
    """Teste χ² de aderência à Uniforme(1..33) para os tamanhos de cesta."""
    tabela = distribuicao_tamanhos(dados)
    resultado = chisquare(tabela["n"].to_numpy())
    return {
        "estatistica": float(resultado.statistic),
        "p_valor": float(resultado.pvalue),
        "graus_liberdade": int(len(tabela) - 1),
        "esperado_por_tamanho": float(tabela["esperado_uniforme"].iloc[0]),
    }


def teste_uniformidade_jogos(dados: DadosGames) -> dict[str, float]:
    """Teste χ² de aderência à popularidade uniforme entre os 33 jogos."""
    contagem = dados.tabela[COLUNA_JOGO].value_counts()
    resultado = chisquare(contagem.to_numpy())
    return {
        "estatistica": float(resultado.statistic),
        "p_valor": float(resultado.pvalue),
        "graus_liberdade": int(len(contagem) - 1),
        "esperado_por_jogo": float(contagem.sum() / len(contagem)),
    }


def top_jogos(dados: DadosGames, n: int = 5) -> pd.DataFrame:
    """Os ``n`` jogos mais vendidos, com penetração."""
    if n < 1:
        raise ValueError("n precisa ser positivo")
    return frequencia_jogos(dados).head(n)


def clientes_com_todos_os_jogos(dados: DadosGames) -> int:
    """Quantos clientes compraram o catálogo inteiro."""
    matriz = modulo_cestas.construir_cestas(dados)
    return int((modulo_cestas.tamanhos(matriz) == matriz.shape[1]).sum())


def clientes_com_um_jogo(dados: DadosGames) -> int:
    """Quantos clientes compraram exatamente um jogo."""
    matriz = modulo_cestas.construir_cestas(dados)
    return int((modulo_cestas.tamanhos(matriz) == 1).sum())


def percentual_com_um_ou_todos(dados: DadosGames) -> float:
    """Fração de clientes nos extremos (1 jogo ou catálogo inteiro)."""
    matriz = modulo_cestas.construir_cestas(dados)
    tamanhos = modulo_cestas.tamanhos(matriz)
    extremos = (tamanhos == 1) | (tamanhos == matriz.shape[1])
    return float(100.0 * extremos.mean())
