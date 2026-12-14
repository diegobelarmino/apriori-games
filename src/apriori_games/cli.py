"""Linha de comando do projeto de Apriori para vendas de games."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from . import cestas as modulo_cestas
from . import dados as modulo_dados
from . import regras as modulo_regras
from .analise import executar
from .relatorio import gerar as gerar_relatorio


def _comando_resumo(args: argparse.Namespace) -> int:
    analise = executar(
        seed=args.seed,
        n_simulacoes=args.n_simulacoes,
        com_validacao=True,
        n_splits_validacao=args.n_splits,
    )
    resumo = analise.resumo()
    oficial = analise.oficial
    regra = oficial.regras_lift.sort_values("lift", ascending=False).iloc[0]
    print(f"registros:             {resumo['registros']}")
    print(f"clientes:              {resumo['clientes']}")
    print(f"jogos:                 {resumo['jogos']}")
    print(f"cesta media:           {resumo['cesta_media']:.2f} jogos")
    p_cestas = resumo["chi2_uniformidade_cestas_p"]
    p_jogos = resumo["chi2_uniformidade_jogos_p"]
    print(f"chi2 uniformidade:     cestas p={p_cestas:.3f} | jogos p={p_jogos:.3f}")
    print(
        f"oficial (suporte .35): {oficial.n_itemsets} itemsets | {oficial.n_pares} pares | "
        f"{oficial.n_regras_confianca} regras"
    )
    print(
        f"  filtros:             lift>=1.35: {oficial.n_regras_lift} | "
        f"conviccao>=1.6: {oficial.n_regras_conviccao}"
    )
    print(
        f"  maior lift:          {regra['lift']:.4f} "
        f"({regra['antecedente']} -> {regra['consequente']})"
    )
    print(
        f"pares:                 lift classico medio {resumo['lift_marginal_medio_pares']:.4f} | "
        f"lift condicional medio {resumo['lift_condicional_medio_pares']:.4f}"
    )
    print(
        f"nulo ({args.n_simulacoes} sim.):      "
        f"p(lift classico max)={resumo['p_valor_lift_marginal_max']:.3f} | "
        f"p(lift condicional max)={resumo['p_valor_lift_condicional_max']:.3f}"
    )
    print(
        f"holdout:               correlacao lift treino x teste "
        f"{resumo['correlacao_lift_treino_teste']:.3f} | "
        f"lift teste medio {resumo['lift_teste_medio']:.4f}"
    )
    print(
        f"multiplos splits:      correlacao media {resumo['correlacao_media_splits']:.3f} "
        f"(p05 {resumo['correlacao_p05_splits']:.3f}, p95 {resumo['correlacao_p95_splits']:.3f})"
    )
    print(
        f"recomendacao hit@5:    popularidade {resumo['hit5_popularidade']:.3f} | "
        f"apriori {resumo['hit5_apriori']:.3f}"
    )
    print()
    print("a leitura completa está em `apriori-games relatorio`")
    return 0


def _comando_relatorio(args: argparse.Namespace) -> int:
    analise = executar(
        seed=args.seed,
        n_simulacoes=args.n_simulacoes,
        com_validacao=True,
        seed_validacao=args.seed_validacao,
        n_splits_validacao=args.n_splits,
    )
    figuras = None if args.sem_figuras else args.figuras
    destino = gerar_relatorio(analise, args.saida, figuras)
    print(f"relatório: {destino}")
    if figuras is not None:
        print(f"figuras:   {figuras}")
    return 0


def _comando_regras(args: argparse.Namespace) -> int:
    dados = modulo_dados.carregar()
    cestas = modulo_cestas.construir_cestas(dados)
    itemsets = modulo_regras.itemsets_frequentes(cestas, min_support=args.min_support)
    regras = modulo_regras.gerar_regras(itemsets, metric="lift", min_threshold=args.min_lift)
    regras = modulo_regras.filtrar_regras(regras, min_confidence=args.min_confidence)
    regras = modulo_regras.ajustar_regras_cesta(regras, cestas)
    regras = regras.sort_values("lift", ascending=False)

    destino = Path(args.saida)
    destino.parent.mkdir(parents=True, exist_ok=True)
    exportar = pd.DataFrame(
        {
            "regra": regras["regra"],
            "suporte": regras["support"],
            "confianca": regras["confidence"],
            "lift": regras["lift"],
            "leverage": regras["leverage"],
            "conviccao": regras["conviction"],
            "confianca_nula": regras["confianca_nula"],
            "excesso_confianca": regras["excesso_confianca"],
            "lift_condicional": regras["lift_condicional"],
        }
    )
    exportar.to_csv(destino, index=False)
    print(f"regras: {destino}")
    print(f"linhas: {len(exportar)}")
    return 0


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="apriori-games",
        description="Apriori no dataset de vendas de games: resumo, relatório e regras.",
    )
    subparsers = parser.add_subparsers(dest="comando", required=True)

    comum = argparse.ArgumentParser(add_help=False)
    comum.add_argument("--seed", type=int, default=42)

    resumo = subparsers.add_parser("resumo", parents=[comum], help="números principais")
    resumo.add_argument("--n-simulacoes", type=int, default=500)
    resumo.add_argument("--n-splits", type=int, default=3)
    resumo.set_defaults(funcao=_comando_resumo)

    relatorio = subparsers.add_parser("relatorio", parents=[comum], help="gerar relatório")
    relatorio.add_argument("--saida", default="reports/relatorio.md")
    relatorio.add_argument("--figuras", default="reports/figuras")
    relatorio.add_argument("--n-simulacoes", type=int, default=500)
    relatorio.add_argument("--n-splits", type=int, default=20)
    relatorio.add_argument("--seed-validacao", type=int, default=7)
    relatorio.add_argument("--sem-figuras", action="store_true")
    relatorio.set_defaults(funcao=_comando_relatorio)

    regras = subparsers.add_parser("regras", parents=[comum], help="exportar regras em CSV")
    regras.add_argument("--min-support", type=float, default=0.35)
    regras.add_argument("--min-lift", type=float, default=1.35)
    regras.add_argument("--min-confidence", type=float, default=0.0)
    regras.add_argument("--saida", default="reports/regras_oficiais.csv")
    regras.set_defaults(funcao=_comando_regras)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _construir_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.funcao(args))
    except (FileNotFoundError, ValueError) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 2
