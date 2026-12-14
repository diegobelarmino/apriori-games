"""Figuras do relatório. Todas são geradas por código, sem captura manual."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analise import Analise

AZUL = "#4C72B0"
VERDE = "#55A868"
VERMELHO = "#C44E52"
LARANJA = "#DD8452"
ROXO = "#8172B3"
CINZA = "#7F7F7F"


def _num(valor: float, casas: int = 2) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def _pct(valor: float, casas: int = 1) -> str:
    return f"{valor:.{casas}f}%".replace(".", ",")


def _salvar(fig: plt.Figure, caminho: Path) -> Path:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return caminho


def distribuicao_cestas(analise: Analise, caminho: Path) -> Path:
    tabela = analise.distribuicao_tamanhos
    fig, eixo = plt.subplots(figsize=(10, 5))
    eixo.bar(tabela.index, tabela["n"], color=AZUL, alpha=0.88, width=0.8)
    esperado = float(tabela["esperado_uniforme"].iloc[0])
    eixo.axhline(
        esperado,
        color=VERMELHO,
        linestyle="--",
        linewidth=1.6,
        label=f"esperado se uniforme ({_num(esperado, 1)})",
    )
    eixo.axvline(float(analise.resumo_cestas["media"]), color=VERDE, linestyle=":", linewidth=1.6)
    eixo.text(
        float(analise.resumo_cestas["media"]) + 0.3,
        eixo.get_ylim()[1] * 0.92,
        f"média {_num(float(analise.resumo_cestas['media']), 2)}",
        color=VERDE,
        fontsize=9,
    )
    eixo.set_xlabel("jogos comprados pelo cliente")
    eixo.set_ylabel("clientes")
    eixo.set_title(
        "Tamanho da cesta: quase uniforme de 1 a 33 jogos "
        f"(χ² p = {_num(analise.chi2_tamanhos['p_valor'], 3)})"
    )
    eixo.legend(frameon=False, fontsize=9)
    eixo.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    return _salvar(fig, caminho)


def frequencia_jogos(analise: Analise, caminho: Path) -> Path:
    tabela = analise.frequencia_jogos.sort_values("compras", ascending=True)
    fig, eixo = plt.subplots(figsize=(10.5, 8.5))
    eixo.barh(tabela.index, tabela["compras"], color=AZUL, alpha=0.88)
    esperado = float(tabela["compras"].mean())
    eixo.axvline(
        esperado,
        color=VERMELHO,
        linestyle="--",
        linewidth=1.4,
        label=f"média por jogo ({_num(esperado, 1)})",
    )
    eixo.set_xlabel("compras (clientes distintos)")
    eixo.set_title(
        f"Popularidade dos {len(tabela)} jogos — χ² de uniformidade p = "
        f"{_num(analise.chi2_jogos['p_valor'], 3)}"
    )
    eixo.set_xlim(0, tabela["compras"].max() * 1.1)
    eixo.legend(frameon=False, fontsize=9, loc="lower right")
    eixo.tick_params(axis="y", labelsize=8)
    eixo.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    return _salvar(fig, caminho)


def penetracao_top10(analise: Analise, caminho: Path) -> Path:
    tabela = analise.frequencia_jogos.head(10).sort_values("penetracao")
    fig, eixo = plt.subplots(figsize=(9.5, 5.5))
    eixo.barh(tabela.index, tabela["penetracao"], color=VERDE, alpha=0.88)
    for posicao, valor in enumerate(tabela["penetracao"]):
        eixo.text(valor + 0.6, posicao, _pct(valor, 1), va="center", fontsize=9)
    eixo.axvline(50.0, color=CINZA, linestyle=":", linewidth=1.2)
    eixo.set_xlim(0, 65)
    eixo.set_xlabel("% dos 591 clientes que compraram o jogo")
    eixo.set_title("Top 10 jogos: penetração sobre a base de clientes")
    eixo.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    return _salvar(fig, caminho)


def correlacao_cestas(analise: Analise, caminho: Path) -> Path:
    matriz = analise.correlacoes
    fig, eixo = plt.subplots(figsize=(11.5, 10.5))
    imagem = eixo.imshow(matriz.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    eixo.set_xticks(range(len(matriz)), matriz.columns, rotation=75, ha="right", fontsize=7)
    eixo.set_yticks(range(len(matriz)), matriz.index, fontsize=7)
    eixo.set_title(
        "Correlação entre indicadores binários dos jogos — "
        f"média fora da diagonal {_num(analise.correlacoes_resumo['media'], 3)}"
    )
    fig.colorbar(imagem, ax=eixo, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return _salvar(fig, caminho)


def origem_do_lift(analise: Analise, caminho: Path) -> Path:
    pares = analise.pares
    produto_marginais = float(pares["expected_independente"].mean())
    esperado_cesta = float(analise.par_esperado)
    observado = float(pares["support"].mean())
    rotulos = [
        "produto das\nmarginais",
        "nulo pelo\ntamanho da cesta",
        "observado",
    ]
    valores = [produto_marginais, esperado_cesta, observado]
    cores = [LARANJA, VERMELHO, AZUL]
    fig, eixo = plt.subplots(figsize=(8, 5))
    barras = eixo.bar(rotulos, valores, color=cores, alpha=0.9)
    for barra, valor in zip(barras, valores, strict=True):
        eixo.text(
            barra.get_x() + barra.get_width() / 2,
            valor + 0.008,
            _num(valor, 4),
            ha="center",
            fontsize=9,
        )
    eixo.set_ylim(0, 0.42)
    eixo.set_ylabel("probabilidade de um par")
    eixo.set_title(
        "De onde vem o lift médio de "
        f"{_num(observado / produto_marginais, 2)}: só do tamanho da cesta"
    )
    eixo.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    return _salvar(fig, caminho)


def pares_suporte(analise: Analise, caminho: Path) -> Path:
    pares = analise.pares
    fig, eixo = plt.subplots(figsize=(9, 5.2))
    eixo.hist(pares["support"], bins=28, color=AZUL, alpha=0.85, edgecolor="white")
    eixo.axvline(
        analise.par_esperado,
        color=VERDE,
        linewidth=1.8,
        label=f"esperado pelo nulo ({_num(analise.par_esperado, 4)})",
    )
    eixo.axvline(0.35, color=VERMELHO, linestyle="--", linewidth=1.8, label="min_support = 0,35")
    selecionados = int((pares["support"] >= 0.35).sum())
    eixo.set_xlabel("suporte do par (fração dos 591 clientes)")
    eixo.set_ylabel("pares de jogos")
    eixo.set_title(f"Suporte dos {len(pares)} pares — {selecionados} passam do corte de 0,35")
    eixo.legend(frameon=False, fontsize=9)
    eixo.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    return _salvar(fig, caminho)


def lift_marginal_vs_condicional(analise: Analise, caminho: Path) -> Path:
    pares = analise.pares
    fig, eixo = plt.subplots(figsize=(8.8, 6))
    dispersao = eixo.scatter(
        pares["lift_condicional"],
        pares["lift_marginal"],
        c=pares["support"],
        cmap="viridis",
        s=26,
        alpha=0.75,
        edgecolors="none",
    )
    eixo.axvline(1.0, color=CINZA, linestyle=":", linewidth=1.2, label="sem associação (lift 1)")
    eixo.axhline(1.35, color=VERMELHO, linestyle="--", linewidth=1.4, label="lift clássico = 1,35")
    eixo.set_xlabel("lift condicional ao tamanho da cesta")
    eixo.set_ylabel("lift clássico (produto das marginais)")
    eixo.set_title("Todos os pares têm lift clássico alto; contra o nulo, ficam em torno de 1")
    eixo.legend(frameon=False, fontsize=9, loc="lower right")
    barra = fig.colorbar(dispersao, ax=eixo, fraction=0.046, pad=0.04)
    barra.set_label("suporte do par")
    eixo.grid(alpha=0.2)
    fig.tight_layout()
    return _salvar(fig, caminho)


def regras_metricas(analise: Analise, caminho: Path) -> Path:
    regras = analise.oficial.regras_confianca
    fig, eixos = plt.subplots(1, 3, figsize=(13, 4.4))
    paineis = [
        ("confidence", "confiança", 0.40, VERDE),
        ("lift", "lift", 1.35, VERMELHO),
        ("conviction", "convicção", 1.60, ROXO),
    ]
    for eixo, (coluna, titulo, limiar, cor) in zip(eixos, paineis, strict=True):
        eixo.hist(regras[coluna], bins=25, color=cor, alpha=0.82, edgecolor="white")
        eixo.axvline(limiar, color="black", linestyle="--", linewidth=1.4)
        eixo.set_title(f"{titulo} (limiar {_num(limiar, 2)})")
        eixo.set_xlabel(titulo)
        eixo.set_ylabel("regras")
        eixo.grid(axis="y", alpha=0.2)
    fig.suptitle(
        f"Métricas das {len(regras)} regras com confiança ≥ 0,40 na resolução oficial",
        fontsize=12,
    )
    fig.tight_layout()
    return _salvar(fig, caminho)


def regras_suporte_confianca(analise: Analise, caminho: Path) -> Path:
    regras = analise.oficial.regras_confianca
    fig, eixo = plt.subplots(figsize=(8.8, 5.8))
    dispersao = eixo.scatter(
        regras["support"],
        regras["confidence"],
        c=regras["lift"],
        cmap="plasma",
        s=28,
        alpha=0.8,
        edgecolors="none",
    )
    eixo.set_xlabel("suporte da regra")
    eixo.set_ylabel("confiança")
    eixo.set_title("Regras oficiais: suporte × confiança, coloridas pelo lift")
    barra = fig.colorbar(dispersao, ax=eixo, fraction=0.046, pad=0.04)
    barra.set_label("lift")
    eixo.grid(alpha=0.2)
    fig.tight_layout()
    return _salvar(fig, caminho)


def top_regras_lift(analise: Analise, caminho: Path) -> Path:
    regras = analise.oficial.regras_lift_ajustadas.sort_values("lift", ascending=True)
    fig, eixo = plt.subplots(figsize=(10, 6.5))
    eixo.barh(regras["regra"], regras["lift"], color=VERMELHO, alpha=0.88)
    for posicao, valor in enumerate(regras["lift"]):
        eixo.text(valor + 0.001, posicao, _num(valor, 4), va="center", fontsize=8.5)
    eixo.axvline(1.0, color=CINZA, linestyle=":", linewidth=1.2)
    eixo.set_xlim(1.0, float(regras["lift"].max()) + 0.03)
    eixo.set_xlabel("lift clássico")
    eixo.set_title("As 12 regras com lift ≥ 1,35 da resolução oficial")
    eixo.tick_params(axis="y", labelsize=8.5)
    eixo.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    return _salvar(fig, caminho)


def confianca_excesso(analise: Analise, caminho: Path) -> Path:
    regras = analise.oficial.regras_lift_ajustadas.sort_values("excesso_confianca", ascending=True)
    posicoes = np.arange(len(regras))
    altura = 0.38
    fig, eixo = plt.subplots(figsize=(10, 6.5))
    eixo.barh(
        posicoes - altura / 2,
        regras["confidence"],
        height=altura,
        color=VERMELHO,
        alpha=0.88,
        label="confiança observada",
    )
    eixo.barh(
        posicoes + altura / 2,
        regras["confianca_nula"],
        height=altura,
        color=CINZA,
        alpha=0.75,
        label="confiança esperada sob o nulo",
    )
    eixo.set_yticks(posicoes, regras["regra"], fontsize=8.5)
    eixo.set_xlim(0, 0.9)
    eixo.set_xlabel("P(consequente | antecedente)")
    eixo.set_title("Confiança observada × confiança explicada pelo tamanho da cesta")
    eixo.legend(frameon=False, fontsize=9, loc="lower right")
    eixo.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    return _salvar(fig, caminho)


def grade_suporte(analise: Analise, caminho: Path) -> Path:
    tabela = analise.grade_suporte
    fig, eixo = plt.subplots(figsize=(9, 5.2))
    rotulos = [f"{valor:.2f}" for valor in tabela.index]
    base = np.zeros(len(tabela))
    camadas = [
        ("tamanho_1", "1 jogo", AZUL),
        ("tamanho_2", "2 jogos", LARANJA),
        ("tamanho_3", "3 jogos", VERDE),
        ("tamanho_4_mais", "4+ jogos", VERMELHO),
    ]
    for coluna, rotulo, cor in camadas:
        valores = tabela[coluna].to_numpy(dtype=float)
        eixo.bar(rotulos, valores, bottom=base, color=cor, alpha=0.88, label=rotulo)
        base += valores
    for posicao, total in enumerate(tabela["itemsets"]):
        eixo.text(posicao, total * 1.03, str(int(total)), ha="center", fontsize=9)
    eixo.set_xlabel("min_support")
    eixo.set_ylabel("itemsets frequentes")
    eixo.set_title("Baixar o min_support faz o número de itemsets explodir")
    eixo.legend(frameon=False, fontsize=9)
    eixo.set_ylim(0, float(tabela["itemsets"].max()) * 1.1)
    eixo.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    return _salvar(fig, caminho)


def nulo_marginal(analise: Analise, caminho: Path) -> Path:
    nulo = analise.nulo_simulacao
    fig, (esquerda, direita) = plt.subplots(1, 2, figsize=(12, 4.8))

    esquerda.hist(nulo["lift_marginal_max"], bins=25, color=AZUL, alpha=0.8)
    obs = analise.nulo_observado["lift_marginal_max"]
    esquerda.axvline(obs, color=VERMELHO, linewidth=2, label=f"observado {_num(obs, 3)}")
    esquerda.set_xlabel("maior lift clássico entre os 528 pares")
    esquerda.set_ylabel("simulações")
    esquerda.set_title("Máximo do lift clássico")
    esquerda.legend(frameon=False, fontsize=9)
    esquerda.grid(axis="y", alpha=0.2)

    direita.hist(nulo["pares_lift_marginal_1_35"], bins=20, color=AZUL, alpha=0.8)
    obs2 = analise.nulo_observado["pares_lift_marginal_1_35"]
    direita.axvline(obs2, color=VERMELHO, linewidth=2, label=f"observado {int(obs2)}")
    direita.set_xlabel("pares com lift clássico > 1,35")
    direita.set_ylabel("simulações")
    direita.set_title("Quantidade de pares acima de 1,35")
    direita.legend(frameon=False, fontsize=9)
    direita.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "Nulo preservando o tamanho da cesta — o observado é típico do ruído",
        fontsize=12,
    )
    fig.tight_layout()
    return _salvar(fig, caminho)


def nulo_condicional(analise: Analise, caminho: Path) -> Path:
    nulo = analise.nulo_simulacao
    fig, (esquerda, direita) = plt.subplots(1, 2, figsize=(12, 4.8))

    esquerda.hist(nulo["lift_condicional_max"], bins=25, color=VERDE, alpha=0.8)
    obs = analise.nulo_observado["lift_condicional_max"]
    esquerda.axvline(obs, color=VERMELHO, linewidth=2, label=f"observado {_num(obs, 3)}")
    esquerda.set_xlabel("maior lift condicional entre os 528 pares")
    esquerda.set_ylabel("simulações")
    esquerda.set_title("Máximo do lift condicional ao tamanho")
    esquerda.legend(frameon=False, fontsize=9)
    esquerda.grid(axis="y", alpha=0.2)

    direita.hist(nulo["excesso_confianca_max"], bins=25, color=VERDE, alpha=0.8)
    obs2 = analise.nulo_observado["excesso_confianca_max"]
    direita.axvline(obs2, color=VERMELHO, linewidth=2, label=f"observado {_num(obs2, 3)}")
    direita.set_xlabel("maior excesso de confiança sobre o nulo")
    direita.set_ylabel("simulações")
    direita.set_title("Máximo do excesso de confiança")
    direita.legend(frameon=False, fontsize=9)
    direita.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "As mesmas simulações, agora na métrica ajustada pelo tamanho da cesta",
        fontsize=12,
    )
    fig.tight_layout()
    return _salvar(fig, caminho)


def validacao_dispersao(analise: Analise, caminho: Path) -> Path:
    validado = analise.validacao.validado if analise.validacao is not None else pd.DataFrame()
    fig, eixo = plt.subplots(figsize=(8.5, 5.8))
    if not validado.empty:
        eixo.scatter(
            validado["lift_treino"],
            validado["lift_teste"],
            s=24,
            alpha=0.65,
            color=AZUL,
            edgecolors="none",
        )
        limite = [
            min(validado["lift_treino"].min(), validado["lift_teste"].min()) - 0.02,
            max(validado["lift_treino"].max(), validado["lift_teste"].max()) + 0.02,
        ]
        eixo.plot(limite, limite, color=CINZA, linestyle="--", linewidth=1.2, label="identidade")
        eixo.axhline(1.35, color=VERMELHO, linestyle=":", linewidth=1.2)
        correlacao = float(validado["lift_treino"].corr(validado["lift_teste"]))
        eixo.set_title(f"Lift no treino × lift no teste — Pearson = {_num(correlacao, 3)}")
        eixo.legend(frameon=False, fontsize=9)
    eixo.set_xlabel("lift nos clientes de treino")
    eixo.set_ylabel("lift nos clientes de teste")
    eixo.grid(alpha=0.2)
    fig.tight_layout()
    return _salvar(fig, caminho)


def validacao_splits(analise: Analise, caminho: Path) -> Path:
    tabela = analise.validacao_splits
    fig, eixo = plt.subplots(figsize=(9, 5.2))
    if tabela is not None and not tabela.empty:
        valores = tabela["correlacao_lift"]
        eixo.hist(valores, bins=12, color=AZUL, alpha=0.85, edgecolor="white")
        eixo.axvline(0, color=CINZA, linestyle=":", linewidth=1.4, label="sem correlação")
        eixo.axvline(
            float(valores.mean()),
            color=VERMELHO,
            linewidth=2,
            label=f"média {_num(float(valores.mean()), 3)}",
        )
        eixo.set_xlabel("correlação lift treino × teste no split")
        eixo.set_ylabel("splits")
        eixo.set_title(
            f"Repetição em {len(valores)} splits — "
            f"p05 {_num(float(valores.quantile(0.05)), 3)} / "
            f"p95 {_num(float(valores.quantile(0.95)), 3)}"
        )
        eixo.legend(frameon=False, fontsize=9)
        eixo.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    return _salvar(fig, caminho)


def recomendacao_metricas(analise: Analise, caminho: Path) -> Path:
    resultado = analise.recomendacao
    fig, eixo = plt.subplots(figsize=(9, 5.2))
    if resultado is not None:
        tabela = resultado.metricas[["hit1", "hit5", "mrr5"]]
        posicoes = np.arange(len(tabela))
        largura = 0.25
        rotulos = {"hit1": "HitRate@1", "hit5": "HitRate@5", "mrr5": "MRR@5"}
        cores = {"hit1": LARANJA, "hit5": AZUL, "mrr5": VERDE}
        for deslocamento, coluna in zip((-largura, 0.0, largura), tabela.columns, strict=True):
            eixo.bar(
                posicoes + deslocamento,
                tabela[coluna].to_numpy(),
                width=largura,
                color=cores[coluna],
                alpha=0.88,
                label=rotulos[coluna],
            )
        eixo.set_xticks(posicoes, tabela.index, fontsize=9)
        eixo.set_ylim(0, max(0.05, float(tabela.to_numpy().max()) * 1.35))
        eixo.set_ylabel("métrica")
        eixo.set_title(
            "Próximo item: as regras não superam o aleatório "
            f"(cobertura {_num(100 * resultado.cobertura_regras, 1)}%)"
        )
        eixo.legend(frameon=False, fontsize=9)
        eixo.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    return _salvar(fig, caminho)


def validacao_top_regras(analise: Analise, caminho: Path) -> Path:
    validado = analise.validacao.validado if analise.validacao is not None else pd.DataFrame()
    fig, eixo = plt.subplots(figsize=(10, 6.5))
    if not validado.empty:
        topo = validado.sort_values("lift_treino", ascending=False).head(10).iloc[::-1]
        posicoes = np.arange(len(topo))
        for posicao, (_, linha) in zip(posicoes, topo.iterrows(), strict=True):
            eixo.plot(
                [linha["lift_teste"], linha["lift_treino"]],
                [posicao, posicao],
                color=CINZA,
                linewidth=1.5,
                zorder=1,
            )
        eixo.scatter(topo["lift_treino"], posicoes, color=VERMELHO, s=45, zorder=2, label="treino")
        eixo.scatter(topo["lift_teste"], posicoes, color=VERDE, s=45, zorder=2, label="teste")
        eixo.set_yticks(posicoes, topo["regra"], fontsize=8.5)
        eixo.set_xlabel("lift")
        eixo.set_title("Top 10 regras do treino: o lift não se repete no teste")
        eixo.legend(frameon=False, fontsize=9, loc="lower right")
        eixo.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    return _salvar(fig, caminho)


FIGURAS = {
    "distribuicao_cestas.png": distribuicao_cestas,
    "frequencia_jogos.png": frequencia_jogos,
    "penetracao_top10.png": penetracao_top10,
    "correlacao_cestas.png": correlacao_cestas,
    "origem_do_lift.png": origem_do_lift,
    "pares_suporte.png": pares_suporte,
    "lift_marginal_vs_condicional.png": lift_marginal_vs_condicional,
    "regras_metricas.png": regras_metricas,
    "regras_suporte_confianca.png": regras_suporte_confianca,
    "top_regras_lift.png": top_regras_lift,
    "confianca_excesso.png": confianca_excesso,
    "grade_suporte.png": grade_suporte,
    "nulo_marginal.png": nulo_marginal,
    "nulo_condicional.png": nulo_condicional,
    "validacao_dispersao.png": validacao_dispersao,
    "validacao_splits.png": validacao_splits,
    "validacao_top_regras.png": validacao_top_regras,
    "recomendacao_metricas.png": recomendacao_metricas,
}


def gerar_todas(analise: Analise, destino: Path | str) -> list[Path]:
    """Gera todas as figuras em ``destino`` e devolve os caminhos."""
    destino = Path(destino)
    caminhos: list[Path] = []
    for nome, funcao in FIGURAS.items():
        caminhos.append(funcao(analise, destino / nome))
    return caminhos
