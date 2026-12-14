"""Carga, validação e integridade do dataset de vendas de games.

O CSV do desafio tem 10.000 linhas, cada uma representando a aquisição de um
jogo por um cliente. As colunas são ``Client ID``, ``Game ID`` e ``Game Name``.
Este módulo concentra as regras de integridade para que nenhuma etapa seguinte
precise assumir que o arquivo está correto.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

COLUNAS: tuple[str, ...] = ("Client ID", "Game ID", "Game Name")
COLUNA_CLIENTE = "Client ID"
COLUNA_JOGO_ID = "Game ID"
COLUNA_JOGO = "Game Name"

CAMINHO_CSV = Path("data/raw/game_sales.csv")
SHA256_ESPERADO = "420c69e7e016cc6a1cc7cfcc367d5eb6f97999bff08e3e0fc8677de53128f317"

N_REGISTROS = 10_000


@dataclass(frozen=True)
class DadosGames:
    """Tabela de compras já validada."""

    tabela: pd.DataFrame

    def __post_init__(self) -> None:
        _validar(self.tabela)

    @property
    def n_registros(self) -> int:
        return len(self.tabela)

    @property
    def n_clientes(self) -> int:
        return int(self.tabela[COLUNA_CLIENTE].nunique())

    @property
    def n_jogos(self) -> int:
        return int(self.tabela[COLUNA_JOGO].nunique())

    @property
    def n_game_ids(self) -> int:
        return int(self.tabela[COLUNA_JOGO_ID].nunique())

    @property
    def clientes(self) -> pd.Index:
        return pd.Index(sorted(self.tabela[COLUNA_CLIENTE].unique()), name=COLUNA_CLIENTE)

    @property
    def jogos(self) -> pd.Index:
        return pd.Index(sorted(self.tabela[COLUNA_JOGO].unique()), name=COLUNA_JOGO)

    def catalogo(self) -> pd.DataFrame:
        """Relação 1:1 entre Game ID e Game Name, ordenada por nome."""
        catalogo = (
            self.tabela[[COLUNA_JOGO_ID, COLUNA_JOGO]]
            .drop_duplicates()
            .sort_values(COLUNA_JOGO)
            .set_index(COLUNA_JOGO)
        )
        catalogo.index.name = COLUNA_JOGO
        return catalogo

    def impressao_digital(self) -> str:
        """SHA-256 do CSV canônico."""
        texto = self.tabela.to_csv(index=False, lineterminator="\n")
        return hashlib.sha256(texto.encode("utf-8")).hexdigest()

    def duplicatas_exatas(self) -> int:
        return int(self.tabela.duplicated().sum())

    def duplicatas_cliente_jogo(self) -> int:
        return int(self.tabela.duplicated(subset=[COLUNA_CLIENTE, COLUNA_JOGO_ID]).sum())

    def resumo(self) -> dict[str, object]:
        return {
            "registros": self.n_registros,
            "clientes": self.n_clientes,
            "jogos": self.n_jogos,
            "game_ids": self.n_game_ids,
            "valores_ausentes": int(self.tabela.isna().sum().sum()),
            "duplicatas_exatas": self.duplicatas_exatas(),
            "duplicatas_cliente_jogo": self.duplicatas_cliente_jogo(),
            "impressao_digital": self.impressao_digital(),
        }


def _validar(tabela: pd.DataFrame) -> None:
    if tuple(tabela.columns) != COLUNAS:
        raise ValueError(f"as colunas devem ser exatamente {COLUNAS}")
    if tabela.empty:
        raise ValueError("dataset vazio")
    if tabela.isna().any().any():
        faltantes = tabela.columns[tabela.isna().any()].tolist()
        raise ValueError(f"o dataset não pode conter valores ausentes: {faltantes}")

    for coluna in COLUNAS:
        valores = tabela[coluna].astype(str).str.strip()
        if (valores == "").any():
            raise ValueError(f"a coluna {coluna!r} não pode ter texto vazio")

    duplicadas = int(tabela.duplicated(subset=[COLUNA_CLIENTE, COLUNA_JOGO_ID]).sum())
    if duplicadas:
        raise ValueError(f"existem {duplicadas} pares cliente-jogo repetidos")

    if tabela.groupby(COLUNA_JOGO_ID)[COLUNA_JOGO].nunique().max() > 1:
        raise ValueError("um Game ID aponta para mais de um Game Name")
    if tabela.groupby(COLUNA_JOGO)[COLUNA_JOGO_ID].nunique().max() > 1:
        raise ValueError("um Game Name aponta para mais de um Game ID")


def carregar(caminho: Path | str = CAMINHO_CSV) -> DadosGames:
    """Lê o snapshot do CSV e confere a impressão digital do arquivo."""
    caminho = Path(caminho)
    if not caminho.exists():
        raise FileNotFoundError(f"dataset não encontrado: {caminho}")

    conteudo = caminho.read_bytes()
    digest = hashlib.sha256(conteudo).hexdigest()
    if digest != SHA256_ESPERADO:
        raise ValueError(
            "impressão digital do dataset não confere: "
            f"esperado {SHA256_ESPERADO}, encontrado {digest}"
        )

    tabela = pd.read_csv(caminho, encoding="utf-8")
    dados = DadosGames(tabela)
    if dados.n_registros != N_REGISTROS:
        raise ValueError(f"esperados {N_REGISTROS} registros, encontrados {dados.n_registros}")
    return dados
