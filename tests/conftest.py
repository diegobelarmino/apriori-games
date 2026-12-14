"""Fixtures compartilhadas pelos testes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from apriori_games.analise import Analise, executar
from apriori_games.cestas import construir_cestas
from apriori_games.dados import DadosGames, carregar

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO = RAIZ / "data" / "raw" / "game_sales.csv"


@pytest.fixture(scope="session")
def dados() -> DadosGames:
    return carregar(CAMINHO)


@pytest.fixture(scope="session")
def cestas(dados: DadosGames) -> pd.DataFrame:
    return construir_cestas(dados)


@pytest.fixture(scope="session")
def analise() -> Analise:
    return executar(
        seed=42,
        n_simulacoes=20,
        com_validacao=True,
        seed_validacao=7,
        n_splits_validacao=3,
    )
