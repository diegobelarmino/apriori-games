"""Validação em holdout: a regra encontrada em metade dos clientes se sustenta?

Descobre regras em uma metade dos clientes e mede suporte, confiança e lift na
outra metade. Se o lift alto fosse estrutura real, ele deveria reaparecer nos
clientes que não participaram da descoberta.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import cestas as modulo_cestas
from . import regras as modulo_regras


@dataclass(frozen=True)
class ResultadoValidacao:
    treino: pd.DataFrame
    teste: pd.DataFrame
    itemsets_treino: pd.DataFrame
    regras_treino: pd.DataFrame
    validado: pd.DataFrame
    resumo: dict[str, float]
    seed: int = 7


def dividir_cestas(
    cestas: pd.DataFrame,
    seed: int = 7,
    fracao_treino: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa clientes em treino e teste de forma reprodutível."""
    if not 0.0 < fracao_treino < 1.0:
        raise ValueError("fracao_treino precisa estar em (0, 1)")
    if len(cestas) < 4:
        raise ValueError("são necessários ao menos quatro clientes")
    gerador = np.random.default_rng(seed)
    ordem = gerador.permutation(cestas.index.to_numpy())
    n_treino = int(round(len(ordem) * fracao_treino))
    n_treino = min(max(n_treino, 1), len(ordem) - 1)
    treino = cestas.loc[ordem[:n_treino]].copy()
    teste = cestas.loc[ordem[n_treino:]].copy()
    return treino, teste


def descobrir_regras(
    cestas_treino: pd.DataFrame,
    min_support: float = 0.35,
    metric: str = "lift",
    min_threshold: float = 1.20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Itemsets e regras descobertos no conjunto de treino."""
    itemsets = modulo_regras.itemsets_frequentes(cestas_treino, min_support=min_support)
    regras = modulo_regras.gerar_regras(itemsets, metric=metric, min_threshold=min_threshold)
    return itemsets, regras


def validar_regras(regras: pd.DataFrame, cestas_teste: pd.DataFrame) -> pd.DataFrame:
    """Recalcula as métricas de cada regra no conjunto de teste."""
    if regras.empty:
        return regras.copy()

    tamanhos = pd.Series(cestas_teste.sum(axis=1).to_numpy(dtype=float))
    n_jogos = cestas_teste.shape[1]
    colunas = {nome: cestas_teste[nome].to_numpy(dtype=bool) for nome in cestas_teste.columns}

    resultado = regras.copy()
    resultado = resultado.rename(
        columns={
            "support": "support_treino",
            "confidence": "confidence_treino",
            "lift": "lift_treino",
            "leverage": "leverage_treino",
            "conviction": "conviction_treino",
        }
    )

    suporte_teste: list[float] = []
    confianca_teste: list[float] = []
    lift_teste: list[float] = []
    lift_condicional: list[float] = []
    confianca_nula: list[float] = []

    for antecedente, consequente in zip(
        resultado["antecedents"], resultado["consequents"], strict=True
    ):
        ant = list(antecedente)
        con = list(consequente)
        mask_a = np.logical_and.reduce([colunas[jogo] for jogo in ant])
        mask_b = np.logical_and.reduce([colunas[jogo] for jogo in con])
        mask_u = mask_a & mask_b

        s_a = float(mask_a.mean())
        s_b = float(mask_b.mean())
        s_u = float(mask_u.mean())
        m = len(ant)
        t = len(ant) + len(con)
        esperado_uniao = modulo_cestas.probabilidade_conjunto_esperada(tamanhos, n_jogos, t)
        esperado_antecedente = modulo_cestas.probabilidade_conjunto_esperada(tamanhos, n_jogos, m)

        suporte_teste.append(s_u)
        confianca_teste.append(s_u / s_a if s_a > 0 else np.nan)
        lift_teste.append(s_u / (s_a * s_b) if s_a > 0 and s_b > 0 else np.nan)
        lift_condicional.append(s_u / esperado_uniao if esperado_uniao > 0 else np.nan)
        confianca_nula.append(
            esperado_uniao / esperado_antecedente if esperado_antecedente > 0 else np.nan
        )

    resultado["support_teste"] = suporte_teste
    resultado["confidence_teste"] = confianca_teste
    resultado["lift_teste"] = lift_teste
    resultado["lift_condicional_teste"] = lift_condicional
    resultado["confianca_nula_teste"] = confianca_nula
    resultado["excesso_confianca_teste"] = (
        resultado["confidence_teste"] - resultado["confianca_nula_teste"]
    )
    return resultado


def resumo_validacao(validado: pd.DataFrame) -> dict[str, float]:
    """Correlação treino × teste, regressão à média e taxa de regras que sobram."""
    if validado.empty:
        return {"n_regras": 0}

    pares = validado[
        (validado["tamanho_antecedente"] == 1) & (validado["tamanho_consequente"] == 1)
    ]
    base = pares if not pares.empty else validado
    topo = base.sort_values("lift_treino", ascending=False).head(10)
    return {
        "n_regras": int(len(validado)),
        "n_regras_pares": int(len(pares)),
        "correlacao_lift_pearson": float(base["lift_treino"].corr(base["lift_teste"])),
        "correlacao_lift_spearman": float(
            base["lift_treino"].corr(base["lift_teste"], method="spearman")
        ),
        "correlacao_confianca_pearson": float(
            base["confidence_treino"].corr(base["confidence_teste"])
        ),
        "lift_treino_medio": float(base["lift_treino"].mean()),
        "lift_teste_medio": float(base["lift_teste"].mean()),
        "lift_teste_p95": float(base["lift_teste"].quantile(0.95)),
        "fracao_lift_teste_1_35": float((base["lift_teste"] > 1.35).mean()),
        "lift_teste_top10_treino": float(topo["lift_teste"].mean()),
        "lift_teste_top10_treino_max": float(topo["lift_teste"].max()),
        "lift_condicional_teste_medio": float(base["lift_condicional_teste"].mean()),
        "excesso_confianca_teste_medio": float(base["excesso_confianca_teste"].mean()),
    }


def top_validacao(validado: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """As ``n`` regras com maior lift no treino, com o desempenho no teste."""
    if n < 1:
        raise ValueError("n precisa ser positivo")
    return validado.sort_values("lift_treino", ascending=False).head(n).copy()


def avaliar_multiplos_splits(
    cestas: pd.DataFrame,
    n_splits: int = 20,
    fracao_treino: float = 0.5,
    min_support: float = 0.35,
    min_threshold: float = 1.20,
) -> pd.DataFrame:
    """Repete o holdout em vários splits para medir a variabilidade do resultado."""
    if n_splits < 1:
        raise ValueError("n_splits precisa ser positivo")
    linhas: list[dict[str, float]] = []
    for seed in range(1, n_splits + 1):
        resultado = avaliar_holdout(
            cestas,
            seed=seed,
            fracao_treino=fracao_treino,
            min_support=min_support,
            min_threshold=min_threshold,
        )
        resumo = resultado.resumo
        linhas.append(
            {
                "seed": seed,
                "n_regras": resumo["n_regras"],
                "correlacao_lift": resumo["correlacao_lift_pearson"],
                "correlacao_spearman": resumo["correlacao_lift_spearman"],
                "lift_teste_medio": resumo["lift_teste_medio"],
                "lift_teste_top10": resumo["lift_teste_top10_treino"],
                "fracao_lift_teste_1_35": resumo["fracao_lift_teste_1_35"],
                "lift_condicional_teste_medio": resumo["lift_condicional_teste_medio"],
                "excesso_confianca_teste_medio": resumo["excesso_confianca_teste_medio"],
            }
        )
    return pd.DataFrame(linhas).set_index("seed")


def resumo_splits(tabela: pd.DataFrame) -> dict[str, float]:
    """Resumo da distribuição de correlações entre splits."""
    if tabela.empty:
        return {"n_splits": 0}
    correlacoes = tabela["correlacao_lift"].to_numpy(dtype=float)
    return {
        "n_splits": int(len(tabela)),
        "correlacao_media": float(np.mean(correlacoes)),
        "correlacao_p05": float(np.percentile(correlacoes, 5)),
        "correlacao_p95": float(np.percentile(correlacoes, 95)),
        "correlacao_minima": float(np.min(correlacoes)),
        "correlacao_maxima": float(np.max(correlacoes)),
        "fracao_negativa": float(np.mean(correlacoes < 0)),
        "lift_teste_medio": float(tabela["lift_teste_medio"].mean()),
        "lift_teste_top10_medio": float(tabela["lift_teste_top10"].mean()),
    }


def avaliar_holdout(
    cestas: pd.DataFrame,
    seed: int = 7,
    fracao_treino: float = 0.5,
    min_support: float = 0.35,
    min_threshold: float = 1.20,
) -> ResultadoValidacao:
    """Fluxo completo: dividir, descobrir no treino e validar no teste."""
    treino, teste = dividir_cestas(cestas, seed=seed, fracao_treino=fracao_treino)
    itemsets, regras = descobrir_regras(
        treino,
        min_support=min_support,
        metric="lift",
        min_threshold=min_threshold,
    )
    validado = validar_regras(regras, teste)
    resumo = resumo_validacao(validado)
    return ResultadoValidacao(
        treino=treino,
        teste=teste,
        itemsets_treino=itemsets,
        regras_treino=regras,
        validado=validado,
        resumo=resumo,
        seed=seed,
    )
