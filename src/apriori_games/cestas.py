"""Matriz de cestas (clientes × jogos) e probabilidades sob o modelo nulo.

A matriz é booleana: cada linha é um cliente, cada coluna é um jogo e ``True``
indica que o jogo foi comprado. Como não há pares cliente-jogo repetidos, a
matriz é equivalente à pivot table da resolução oficial.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .dados import COLUNA_CLIENTE, COLUNA_JOGO, DadosGames


def construir_cestas(dados: DadosGames) -> pd.DataFrame:
    """Cria a matriz booleana clientes × jogos (591 × 33)."""
    cestas = pd.crosstab(dados.tabela[COLUNA_CLIENTE], dados.tabela[COLUNA_JOGO])
    cestas = cestas.gt(0)
    cestas.index.name = COLUNA_CLIENTE
    cestas.columns.name = None
    return cestas


def tamanhos(cestas: pd.DataFrame) -> pd.Series:
    """Quantidade de jogos comprados por cliente."""
    serie = cestas.sum(axis=1).astype(int).rename("jogos")
    serie.index.name = COLUNA_CLIENTE
    return serie


def densidade(cestas: pd.DataFrame) -> float:
    """Fração de células verdadeiras na matriz (≈ 0,51 neste dataset)."""
    return float(cestas.to_numpy(dtype=float).mean())


def _falling(valores: np.ndarray, tamanho: int) -> np.ndarray:
    """Fatorial descendente (k)_t = k × (k−1) × … × (k−t+1)."""
    if tamanho < 0:
        raise ValueError("tamanho precisa ser não negativo")
    resultado = np.ones_like(valores, dtype=float)
    for deslocamento in range(tamanho):
        resultado *= valores - deslocamento
    return resultado


def probabilidade_conjunto_esperada(
    serie_tamanhos: pd.Series,
    n_jogos: int,
    tamanho: int,
) -> float:
    """P(um conjunto fixo de ``tamanho`` jogos estar na cesta) sob o nulo.

    O nulo preserva o tamanho da cesta de cada cliente: para um cliente com k
    jogos, escolhe-se um subconjunto uniforme de tamanho k entre os ``n_jogos``.
    A probabilidade de conter um conjunto fixo de t jogos é
    ``(k)_t / (p)_t``; a média é ponderada pelos clientes.
    """
    if n_jogos < 1:
        raise ValueError("n_jogos precisa ser positivo")
    if tamanho < 0 or tamanho > n_jogos:
        raise ValueError("tamanho do conjunto inválido")
    valores = np.asarray(serie_tamanhos, dtype=float)
    numerador = _falling(valores, tamanho)
    denominador = _falling(np.array([float(n_jogos)]), tamanho)[0]
    if denominador == 0:
        raise ValueError("conjunto maior que o catálogo")
    return float(np.mean(numerador / denominador))


def probabilidade_par_esperada(serie_tamanhos: pd.Series, n_jogos: int) -> float:
    """Probabilidade esperada de um par qualquer sob o nulo de tamanhos."""
    return probabilidade_conjunto_esperada(serie_tamanhos, n_jogos, 2)


def correlacoes_binarias(cestas: pd.DataFrame) -> pd.DataFrame:
    """Correlação de Pearson entre os indicadores binários dos jogos.

    É a matriz que a resolução oficial plota. Com tamanhos de cesta variando de
    1 a 33, clientes que compram muito criam correlação positiva mesmo quando a
    escolha dos jogos é uniforme.
    """
    matriz = cestas.astype(float).corr()
    matriz.index.name = COLUNA_JOGO
    matriz.columns.name = None
    return matriz
