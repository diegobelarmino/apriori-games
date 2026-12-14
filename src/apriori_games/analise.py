"""Execução completa da análise, reaproveitada por CLI, relatório e notebook."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import cestas as modulo_cestas
from . import experimentos, nulo, perfil, regras
from . import recomendacao as modulo_recomendacao
from . import validacao as modulo_validacao
from .dados import DadosGames, carregar
from .experimentos import ResultadoOficial
from .recomendacao import ResultadoRecomendacao
from .validacao import ResultadoValidacao


@dataclass(frozen=True)
class Analise:
    dados: DadosGames
    cestas: pd.DataFrame
    resumo_cestas: pd.Series
    distribuicao_tamanhos: pd.DataFrame
    frequencia_jogos: pd.DataFrame
    chi2_tamanhos: dict[str, float]
    chi2_jogos: dict[str, float]
    correlacoes: pd.DataFrame
    correlacoes_resumo: dict[str, float]
    pares: pd.DataFrame
    par_esperado: float
    oficial: ResultadoOficial
    grade_suporte: pd.DataFrame
    nulo_observado: dict[str, float]
    nulo_simulacao: pd.DataFrame
    nulo_resumo: pd.DataFrame
    validacao: ResultadoValidacao | None
    validacao_splits: pd.DataFrame | None
    validacao_splits_resumo: dict[str, float] | None
    recomendacao: ResultadoRecomendacao | None

    @property
    def n_regras_lift(self) -> int:
        return self.oficial.n_regras_lift

    @property
    def p_valor_lift_marginal_max(self) -> float:
        return float(self.nulo_resumo.loc["lift_marginal_max", "p_valor"])

    @property
    def p_valor_lift_condicional_max(self) -> float:
        return float(self.nulo_resumo.loc["lift_condicional_max", "p_valor"])

    @property
    def p_valor_pares_1_35(self) -> float:
        return float(self.nulo_resumo.loc["pares_lift_marginal_1_35", "p_valor"])

    def resumo(self) -> dict[str, object]:
        dados = {
            "registros": self.dados.n_registros,
            "clientes": self.dados.n_clientes,
            "jogos": self.dados.n_jogos,
            "cesta_media": float(self.resumo_cestas["media"]),
            "chi2_uniformidade_cestas_p": self.chi2_tamanhos["p_valor"],
            "chi2_uniformidade_jogos_p": self.chi2_jogos["p_valor"],
            "itemsets_oficial": self.oficial.n_itemsets,
            "pares_oficial": self.oficial.n_pares,
            "regras_confianca": self.oficial.n_regras_confianca,
            "regras_lift": self.oficial.n_regras_lift,
            "regras_conviccao": self.oficial.n_regras_conviccao,
            "maior_lift": self.oficial.maior_lift,
            "lift_marginal_medio_pares": float(self.pares["lift_marginal"].mean()),
            "lift_condicional_medio_pares": float(self.pares["lift_condicional"].mean()),
            "p_valor_lift_marginal_max": self.p_valor_lift_marginal_max,
            "p_valor_lift_condicional_max": self.p_valor_lift_condicional_max,
            "p_valor_pares_1_35": self.p_valor_pares_1_35,
        }
        if self.validacao is not None:
            dados["correlacao_lift_treino_teste"] = self.validacao.resumo["correlacao_lift_pearson"]
            dados["lift_teste_medio"] = self.validacao.resumo["lift_teste_medio"]
        if self.validacao_splits_resumo is not None:
            dados["correlacao_media_splits"] = self.validacao_splits_resumo["correlacao_media"]
            dados["correlacao_p05_splits"] = self.validacao_splits_resumo["correlacao_p05"]
            dados["correlacao_p95_splits"] = self.validacao_splits_resumo["correlacao_p95"]
        if self.recomendacao is not None:
            dados["hit5_popularidade"] = float(
                self.recomendacao.metricas.loc["Popularidade", "hit5"]
            )
            dados["hit5_apriori"] = float(
                self.recomendacao.metricas.loc["Apriori + popularidade", "hit5"]
            )
        return dados


def executar(
    seed: int = 42,
    n_simulacoes: int = 500,
    com_validacao: bool = True,
    seed_validacao: int = 7,
    n_splits_validacao: int = 20,
) -> Analise:
    """Roda EDA, Apriori oficial, nulo, holdout e estudos de sensibilidade."""
    dados = carregar()
    cestas = modulo_cestas.construir_cestas(dados)

    resumo_cestas = perfil.resumo_cestas(dados)
    distribuicao_tamanhos = perfil.distribuicao_tamanhos(dados)
    frequencia_jogos = perfil.frequencia_jogos(dados)
    chi2_tamanhos = perfil.teste_uniformidade_tamanhos(dados)
    chi2_jogos = perfil.teste_uniformidade_jogos(dados)

    correlacoes = modulo_cestas.correlacoes_binarias(cestas)
    valores_corr = correlacoes.to_numpy(dtype=float)
    mascara = ~np.eye(len(correlacoes), dtype=bool)
    fora_diagonal = valores_corr[mascara]
    correlacoes_resumo = {
        "media": float(fora_diagonal.mean()),
        "minima": float(fora_diagonal.min()),
        "maxima": float(fora_diagonal.max()),
    }

    pares = regras.resumo_pares(cestas)
    par_esperado = float(pares["expected_condicional"].iloc[0])

    oficial = experimentos.reproduzir_resolucao_oficial(dados)
    grade = experimentos.grade_suporte(dados)

    nulo_observado = nulo.estatisticas_observadas(cestas)
    nulo_simulacao = nulo.simulacao_nula(cestas, n_repeticoes=n_simulacoes, seed=seed)
    nulo_resumo = nulo.resumo_nulo(nulo_observado, nulo_simulacao)

    resultado_validacao = None
    resultado_splits = None
    resumo_splits = None
    resultado_recomendacao = None
    if com_validacao:
        resultado_validacao = modulo_validacao.avaliar_holdout(
            cestas,
            seed=seed_validacao,
        )
        resultado_splits = modulo_validacao.avaliar_multiplos_splits(
            cestas,
            n_splits=n_splits_validacao,
        )
        resumo_splits = modulo_validacao.resumo_splits(resultado_splits)
        resultado_recomendacao = modulo_recomendacao.avaliar(
            resultado_validacao.treino,
            resultado_validacao.teste,
            resultado_validacao.regras_treino,
            seed=11,
        )

    return Analise(
        dados=dados,
        cestas=cestas,
        resumo_cestas=resumo_cestas,
        distribuicao_tamanhos=distribuicao_tamanhos,
        frequencia_jogos=frequencia_jogos,
        chi2_tamanhos=chi2_tamanhos,
        chi2_jogos=chi2_jogos,
        correlacoes=correlacoes,
        correlacoes_resumo=correlacoes_resumo,
        pares=pares,
        par_esperado=par_esperado,
        oficial=oficial,
        grade_suporte=grade,
        nulo_observado=nulo_observado,
        nulo_simulacao=nulo_simulacao,
        nulo_resumo=nulo_resumo,
        validacao=resultado_validacao,
        validacao_splits=resultado_splits,
        validacao_splits_resumo=resumo_splits,
        recomendacao=resultado_recomendacao,
    )
