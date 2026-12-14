"""Modelo nulo que preserva o tamanho das cestas.

A pergunta estatística é: dado que cada cliente comprou exatamente k jogos,
os pares observados são mais frequentes do que se os k jogos tivessem sido
escolhidos ao acaso? A simulação embaralha os jogos dentro de cada cliente,
mantendo k, e recalcula as mesmas estatísticas dos dados observados.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import cestas as modulo_cestas

ESTATISTICAS = (
    "suporte_par_medio",
    "suporte_par_max",
    "lift_marginal_medio",
    "lift_marginal_max",
    "pares_lift_marginal_1_35",
    "lift_condicional_medio",
    "lift_condicional_max",
    "pares_lift_condicional_1_1",
    "excesso_confianca_max",
    "dispersao",
)

ESTATISTICAS_TESTE = (
    "lift_marginal_max",
    "pares_lift_marginal_1_35",
    "lift_condicional_max",
    "pares_lift_condicional_1_1",
    "excesso_confianca_max",
    "dispersao",
)


def _estatisticas_de_pares(
    matriz: np.ndarray,
    tamanhos: np.ndarray,
    n_jogos: int,
) -> dict[str, float]:
    n = matriz.shape[0]
    marginais = matriz.mean(axis=0)
    iu = np.triu_indices(n_jogos, 1)
    suportes = (matriz.T @ matriz)[iu] / n
    esperado = modulo_cestas.probabilidade_par_esperada(pd.Series(tamanhos), n_jogos)
    produto_marginais = np.outer(marginais, marginais)[iu]
    lift_marginal = suportes / produto_marginais
    lift_condicional = suportes / esperado
    esperado_single = modulo_cestas.probabilidade_conjunto_esperada(pd.Series(tamanhos), n_jogos, 1)
    confianca_nula = esperado / esperado_single
    confianca_ab = suportes / marginais[iu[0]]
    confianca_ba = suportes / marginais[iu[1]]
    excesso_maximo = max(float(confianca_ab.max()), float(confianca_ba.max())) - confianca_nula

    return {
        "suporte_par_medio": float(suportes.mean()),
        "suporte_par_max": float(suportes.max()),
        "lift_marginal_medio": float(lift_marginal.mean()),
        "lift_marginal_max": float(lift_marginal.max()),
        "pares_lift_marginal_1_35": int(np.sum(lift_marginal > 1.35)),
        "lift_condicional_medio": float(lift_condicional.mean()),
        "lift_condicional_max": float(lift_condicional.max()),
        "pares_lift_condicional_1_1": int(np.sum(lift_condicional > 1.10)),
        "excesso_confianca_max": excesso_maximo,
        "dispersao": float(np.sum((suportes - esperado) ** 2)),
    }


def estatisticas_observadas(cestas: pd.DataFrame) -> dict[str, float]:
    """Estatísticas de pares calculadas nos dados reais."""
    matriz = cestas.to_numpy(dtype=float)
    tamanhos = matriz.sum(axis=1)
    return _estatisticas_de_pares(matriz, tamanhos, cestas.shape[1])


def _simular_matriz(
    tamanhos: np.ndarray,
    n_jogos: int,
    gerador: np.random.Generator,
) -> np.ndarray:
    """Escolhe, para cada cliente, um subconjunto uniforme do seu tamanho.

    Para cada linha são sorteados valores uniformes e os ``k`` menores índices
    formam a cesta. Isso é equivalente a amostrar sem reposição e é vetorizado.
    """
    n = len(tamanhos)
    ordem = np.argsort(gerador.random((n, n_jogos)), axis=1)
    posicoes = np.empty_like(ordem)
    linhas = np.arange(n)[:, None]
    posicoes[linhas, ordem] = np.arange(n_jogos)[None, :]
    return (posicoes < tamanhos[:, None]).astype(float)


def simular_cestas(
    tamanhos: pd.Series | np.ndarray,
    n_jogos: int,
    seed: int = 42,
) -> np.ndarray:
    """Uma realização do nulo: matriz booleana de cestas com os mesmos tamanhos."""
    valores = np.asarray(tamanhos, dtype=int)
    if valores.ndim != 1 or valores.size == 0:
        raise ValueError("tamanhos inválidos")
    if (valores < 1).any() or (valores > n_jogos).any():
        raise ValueError("cada tamanho precisa estar entre 1 e n_jogos")
    gerador = np.random.default_rng(seed)
    return _simular_matriz(valores, n_jogos, gerador).astype(bool)


def simulacao_nula(
    cestas: pd.DataFrame,
    n_repeticoes: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Repete o nulo ``n_repeticoes`` vezes e devolve as estatísticas."""
    if n_repeticoes < 1:
        raise ValueError("n_repeticoes precisa ser positivo")
    matriz = cestas.to_numpy(dtype=float)
    tamanhos = matriz.sum(axis=1).astype(int)
    n_jogos = cestas.shape[1]
    gerador = np.random.default_rng(seed)
    linhas: list[dict[str, float]] = []

    for _ in range(n_repeticoes):
        simulada = _simular_matriz(tamanhos, n_jogos, gerador)
        linhas.append(_estatisticas_de_pares(simulada, tamanhos, n_jogos))

    return pd.DataFrame(linhas)


def resumo_nulo(
    observado: dict[str, float],
    nulo: pd.DataFrame,
    estatisticas: tuple[str, ...] = ESTATISTICAS_TESTE,
) -> pd.DataFrame:
    """Compara o observado com a distribuição nula e calcula o p-valor empírico.

    O p-valor é a proporção de simulações com estatística maior ou igual à
    observada, com correção de Monte Carlo ``(1 + contagem) / (1 + R)``.
    """
    n_repeticoes = len(nulo)
    if n_repeticoes < 1:
        raise ValueError("a simulação nula está vazia")

    linhas: list[dict[str, float | str]] = []
    for nome in estatisticas:
        if nome not in nulo.columns or nome not in observado:
            raise ValueError(f"estatística ausente: {nome}")
        valores = nulo[nome].to_numpy(dtype=float)
        obs = float(observado[nome])
        p_valor = (1 + int(np.sum(valores >= obs))) / (n_repeticoes + 1)
        linhas.append(
            {
                "estatistica": nome,
                "observado": obs,
                "media_nula": float(valores.mean()),
                "p05_nula": float(np.percentile(valores, 5)),
                "p95_nula": float(np.percentile(valores, 95)),
                "maximo_nulo": float(valores.max()),
                "p_valor": float(p_valor),
            }
        )
    return pd.DataFrame(linhas).set_index("estatistica")
