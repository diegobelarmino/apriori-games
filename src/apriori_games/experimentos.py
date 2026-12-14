"""Reprodução da resolução oficial e estudos de sensibilidade do Apriori."""

from __future__ import annotations

from dataclasses import dataclass, replace

import pandas as pd

from . import cestas as modulo_cestas
from . import regras as modulo_regras
from .dados import DadosGames


@dataclass(frozen=True)
class ResultadoOficial:
    itemsets: pd.DataFrame
    itemsets_2: pd.DataFrame
    regras_confianca: pd.DataFrame
    regras_lift: pd.DataFrame
    regras_conviccao: pd.DataFrame
    regras_lift_ajustadas: pd.DataFrame
    resumo_filtros: pd.DataFrame
    min_support: float = 0.35
    min_confidence: float = 0.40
    min_lift: float = 1.35
    min_conviction: float = 1.60

    @property
    def n_itemsets(self) -> int:
        return len(self.itemsets)

    @property
    def n_pares(self) -> int:
        return len(self.itemsets_2)

    @property
    def n_regras_confianca(self) -> int:
        return len(self.regras_confianca)

    @property
    def n_regras_lift(self) -> int:
        return len(self.regras_lift)

    @property
    def n_regras_conviccao(self) -> int:
        return len(self.regras_conviccao)

    @property
    def maior_lift(self) -> float:
        if self.regras_confianca.empty:
            return float("nan")
        return float(self.regras_confianca["lift"].max())


def _resumo_filtro(nome: str, regras: pd.DataFrame) -> dict[str, object]:
    if regras.empty:
        return {
            "filtro": nome,
            "n_regras": 0,
            "suporte_medio": float("nan"),
            "confianca_media": float("nan"),
            "lift_medio": float("nan"),
            "lift_maximo": float("nan"),
            "conviccao_media": float("nan"),
        }
    return {
        "filtro": nome,
        "n_regras": int(len(regras)),
        "suporte_medio": float(regras["support"].mean()),
        "confianca_media": float(regras["confidence"].mean()),
        "lift_medio": float(regras["lift"].mean()),
        "lift_maximo": float(regras["lift"].max()),
        "conviccao_media": float(regras["conviction"].mean()),
    }


def comparar_filtros(resultado: ResultadoOficial) -> pd.DataFrame:
    """Tabela dos três filtros usados na resolução oficial."""
    linhas = [
        _resumo_filtro("Confiança ≥ 0,40", resultado.regras_confianca),
        _resumo_filtro("Lift ≥ 1,35", resultado.regras_lift),
        _resumo_filtro("Convicção ≥ 1,60", resultado.regras_conviccao),
    ]
    return pd.DataFrame(linhas).set_index("filtro")


def reproduzir_resolucao_oficial(dados: DadosGames) -> ResultadoOficial:
    """Reproduz suporte, confiança, lift e convicção da resolução oficial."""
    cestas = modulo_cestas.construir_cestas(dados)
    itemsets = modulo_regras.itemsets_frequentes(cestas, min_support=0.35)
    itemsets_2 = itemsets[itemsets["tamanho"] == 2].copy()
    regras_confianca = modulo_regras.gerar_regras(itemsets, metric="confidence", min_threshold=0.40)
    regras_lift = modulo_regras.gerar_regras(itemsets, metric="lift", min_threshold=1.35)
    regras_conviccao = modulo_regras.gerar_regras(itemsets, metric="conviction", min_threshold=1.60)
    ajustadas = modulo_regras.ajustar_regras_cesta(regras_lift, cestas)

    resultado = ResultadoOficial(
        itemsets=itemsets,
        itemsets_2=itemsets_2,
        regras_confianca=regras_confianca,
        regras_lift=regras_lift,
        regras_conviccao=regras_conviccao,
        regras_lift_ajustadas=ajustadas,
        resumo_filtros=pd.DataFrame(),
    )
    return replace(resultado, resumo_filtros=comparar_filtros(resultado))


def grade_suporte(
    dados: DadosGames,
    supports: tuple[float, ...] = (0.40, 0.35, 0.30, 0.25),
) -> pd.DataFrame:
    """Quantos itemsets o Apriori devolve para cada suporte mínimo."""
    cestas = modulo_cestas.construir_cestas(dados)
    linhas: list[dict[str, object]] = []

    for suporte in supports:
        if not 0.0 < suporte <= 1.0:
            raise ValueError("cada suporte precisa estar em (0, 1]")
        itemsets = modulo_regras.itemsets_frequentes(cestas, min_support=suporte)
        contagem = itemsets["tamanho"].value_counts()
        linhas.append(
            {
                "min_support": suporte,
                "itemsets": int(len(itemsets)),
                "tamanho_1": int(contagem.get(1, 0)),
                "tamanho_2": int(contagem.get(2, 0)),
                "tamanho_3": int(contagem.get(3, 0)),
                "tamanho_4_mais": int(sum(contagem.get(t, 0) for t in contagem.index if t >= 4)),
            }
        )

    return pd.DataFrame(linhas).set_index("min_support")


def regras_do_oficial_para_relatorio(resultado: ResultadoOficial) -> pd.DataFrame:
    """Regras com lift ≥ 1,35, ordenadas pelo lift, com colunas de leitura."""
    tabela = resultado.regras_lift_ajustadas.sort_values("lift", ascending=False).copy()
    return tabela[
        [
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
    ].reset_index(drop=True)
