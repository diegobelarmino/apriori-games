"""Testes de carga, validação e integridade do dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from apriori_games.dados import (
    COLUNA_CLIENTE,
    COLUNA_JOGO,
    COLUNA_JOGO_ID,
    COLUNAS,
    N_REGISTROS,
    SHA256_ESPERADO,
    DadosGames,
    carregar,
)


def test_dimensoes(dados):
    assert dados.n_registros == N_REGISTROS
    assert dados.tabela.shape == (N_REGISTROS, len(COLUNAS))


def test_colunas_na_ordem(dados):
    assert tuple(dados.tabela.columns) == COLUNAS


def test_contagens_de_entidades(dados):
    assert dados.n_clientes == 591
    assert dados.n_jogos == 33
    assert dados.n_game_ids == 33


def test_sem_nulos_e_duplicatas(dados):
    assert dados.tabela.isna().sum().sum() == 0
    assert dados.duplicatas_exatas() == 0
    assert dados.duplicatas_cliente_jogo() == 0


def test_impressao_digital(dados):
    assert dados.impressao_digital() == SHA256_ESPERADO
    assert len(dados.impressao_digital()) == 64


def test_catalogo(dados):
    catalogo = dados.catalogo()
    assert len(catalogo) == 33
    assert catalogo[COLUNA_JOGO_ID].nunique() == 33
    assert catalogo.index.name == COLUNA_JOGO


def test_clientes_e_jogos_ordenados(dados):
    assert list(dados.clientes) == sorted(dados.clientes)
    assert list(dados.jogos) == sorted(dados.jogos)


def test_resumo(dados):
    resumo = dados.resumo()
    assert resumo["registros"] == 10000
    assert resumo["clientes"] == 591
    assert resumo["jogos"] == 33
    assert resumo["valores_ausentes"] == 0
    assert resumo["duplicatas_exatas"] == 0
    assert resumo["duplicatas_cliente_jogo"] == 0


def test_carregar_arquivo_inexistente(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        carregar(tmp_path / "nao_existe.csv")


def test_carregar_arquivo_corrompido(tmp_path: Path, dados):
    caminho = tmp_path / "game_sales.csv"
    caminho.write_text(dados.tabela.to_csv(index=False) + "x", encoding="utf-8")
    with pytest.raises(ValueError, match="impressão digital"):
        carregar(caminho)


def test_validar_coluna_faltando(dados):
    with pytest.raises(ValueError, match="colunas"):
        DadosGames(dados.tabela.drop(columns=[COLUNA_JOGO_ID]))


def test_validar_coluna_extra(dados):
    with pytest.raises(ValueError, match="colunas"):
        DadosGames(dados.tabela.assign(extra=1))


def test_validar_ausente(dados):
    tabela = dados.tabela.copy()
    tabela.loc[0, COLUNA_JOGO] = None
    with pytest.raises(ValueError, match="ausentes"):
        DadosGames(tabela)


def test_validar_texto_vazio(dados):
    tabela = dados.tabela.copy()
    tabela.loc[0, COLUNA_CLIENTE] = "   "
    with pytest.raises(ValueError, match="vazio"):
        DadosGames(tabela)


def test_validar_duplicata_cliente_jogo(dados):
    tabela = pd.concat([dados.tabela, dados.tabela.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="repetidos"):
        DadosGames(tabela)


def test_validar_game_id_para_dois_nomes(dados):
    tabela = dados.tabela.copy()
    jogo_id = tabela.loc[0, COLUNA_JOGO_ID]
    indice = tabela.index[tabela[COLUNA_JOGO_ID] == jogo_id][0]
    tabela.loc[indice, COLUNA_JOGO] = "Outro Nome"
    with pytest.raises(ValueError, match="Game ID"):
        DadosGames(tabela)


def test_validar_dois_ids_para_mesmo_nome(dados):
    tabela = dados.tabela.copy()
    tabela.loc[0, COLUNA_JOGO_ID] = "GAME-9999"
    with pytest.raises(ValueError, match="Game Name"):
        DadosGames(tabela)


def test_validar_vazio():
    with pytest.raises(ValueError, match="vazio"):
        DadosGames(pd.DataFrame(columns=list(COLUNAS)))
