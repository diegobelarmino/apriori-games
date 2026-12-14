"""Testes da linha de comando."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from apriori_games.cli import main


def test_resumo(capsys):
    assert main(["resumo", "--n-simulacoes", "5"]) == 0
    saida = capsys.readouterr().out
    assert "registros:" in saida
    assert "oficial (suporte .35):" in saida
    assert "maior lift:" in saida
    assert "holdout:" in saida
    assert "multiplos splits:" in saida
    assert "recomendacao hit@5:" in saida


def test_relatorio_sem_figuras(tmp_path: Path, capsys):
    destino = tmp_path / "relatorio.md"
    codigo = main(
        [
            "relatorio",
            "--sem-figuras",
            "--n-simulacoes",
            "5",
            "--n-splits",
            "3",
            "--saida",
            str(destino),
        ]
    )
    assert codigo == 0
    assert destino.exists()
    texto = destino.read_text(encoding="utf-8")
    assert "O achado principal" in texto
    assert "nan" not in texto.lower()
    assert "relatório:" in capsys.readouterr().out


def test_regras(tmp_path: Path, capsys):
    destino = tmp_path / "regras.csv"
    codigo = main(
        [
            "regras",
            "--min-support",
            "0.35",
            "--min-lift",
            "1.35",
            "--saida",
            str(destino),
        ]
    )
    assert codigo == 0
    tabela = pd.read_csv(destino)
    assert len(tabela) == 12
    assert list(tabela.columns) == [
        "regra",
        "suporte",
        "confianca",
        "lift",
        "leverage",
        "conviccao",
        "confianca_nula",
        "excesso_confianca",
        "lift_condicional",
    ]
    assert "regras:" in capsys.readouterr().out


def test_regras_filtro_confianca(tmp_path: Path):
    destino = tmp_path / "regras.csv"
    assert main(["regras", "--min-confidence", "0.72", "--saida", str(destino)]) == 0
    tabela = pd.read_csv(destino)
    assert len(tabela) < 12
    assert (tabela["confianca"] >= 0.72).all()


def test_regras_min_support_invalido(tmp_path: Path, capsys):
    codigo = main(["regras", "--min-support", "0", "--saida", str(tmp_path / "x.csv")])
    assert codigo == 2
    assert "erro:" in capsys.readouterr().err


def test_subcomando_obrigatorio():
    import pytest

    with pytest.raises(SystemExit):
        main([])
