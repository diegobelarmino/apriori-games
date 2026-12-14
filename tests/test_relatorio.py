"""Testes do relatório e das figuras."""

from __future__ import annotations

from pathlib import Path

from apriori_games import graficos
from apriori_games.relatorio import _f, _pct, gerar


def test_formatacao():
    assert _f(1234.5678, 2) == "1.234,57"
    assert _pct(0.32795) == "32,80%"
    assert _f(float("nan")) == "—"


def test_gerar_sem_figuras(tmp_path: Path, analise):
    destino = tmp_path / "relatorio.md"
    gerar(analise, destino, None)
    texto = destino.read_text(encoding="utf-8")
    assert "# Regras de associação com Apriori" in texto
    assert "## 1. O achado principal" in texto
    assert "## 7. Teste nulo" in texto
    assert "## 8. Validação em holdout" in texto
    assert "57,12%" not in texto
    assert "173 itemsets" in texto
    assert "figuras/" not in texto


def test_secoes(tmp_path: Path, analise):
    destino = tmp_path / "relatorio.md"
    gerar(analise, destino, None)
    texto = destino.read_text(encoding="utf-8")
    for secao in (
        "## Resumo",
        "### Checklist do enunciado",
        "## 2. Dados e integridade",
        "## 3. Análise exploratória",
        "## 4. Preparação da matriz",
        "## 5. Reprodução da resolução oficial",
        "## 6. Métricas explicadas",
        "## 9. O que isso significa",
        "## 10. Limitações",
        "## 11. Como reproduzir",
        "## 12. Referências",
    ):
        assert secao in texto


def test_gerar_com_figuras(tmp_path: Path, analise):
    destino = tmp_path / "relatorio.md"
    figuras = tmp_path / "figuras"
    gerar(analise, destino, figuras)
    texto = destino.read_text(encoding="utf-8")
    assert "![Distribuição do tamanho das cestas](figuras/distribuicao_cestas.png)" in texto
    assert "![Top regras por lift clássico](figuras/top_regras_lift.png)" in texto
    assert "![Correlação treino × teste ao longo dos splits](figuras/validacao_splits.png)" in texto
    assert (
        "![Próximo item: popularidade × Apriori × aleatório](figuras/recomendacao_metricas.png)"
        in texto
    )
    assert len(list(figuras.glob("*.png"))) == 18


def test_figuras(tmp_path: Path, analise):
    caminhos = graficos.gerar_todas(analise, tmp_path)
    assert len(caminhos) == 18
    assert len(set(caminhos)) == 18
    for caminho in caminhos:
        assert caminho.exists()
        assert caminho.stat().st_size > 5_000


def test_nomes_das_figuras():
    assert len(graficos.FIGURAS) == 18
    assert "origem_do_lift.png" in graficos.FIGURAS
    assert "nulo_marginal.png" in graficos.FIGURAS
    assert "validacao_dispersao.png" in graficos.FIGURAS
    assert "validacao_splits.png" in graficos.FIGURAS
    assert "recomendacao_metricas.png" in graficos.FIGURAS
