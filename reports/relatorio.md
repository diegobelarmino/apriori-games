# Regras de associação com Apriori no e-commerce de games

Relatório gerado por `apriori-games relatorio`. Nenhum número de resultado foi
digitado à mão: tudo vem de `src/apriori_games/`. A semente padrão é 42; o teste
nulo usa 500 simulações e o holdout usa semente
7.

## Resumo

| Item | Valor |
| --- | --- |
| Registros de compra | 10000 |
| Clientes únicos | 591 |
| Jogos no catálogo | 33 |
| Tamanho médio da cesta | 16,92 jogos (51,3% do catálogo) |
| Uniformidade dos tamanhos de cesta (χ²) | p = 0,184 — consistente com Uniforme(1..33) |
| Uniformidade da popularidade dos jogos (χ²) | p = 0,998 |
| Itemsets oficiais (min_support = 0,35) | 173 (33 singles + 140 pares) |
| Regras oficiais com confiança ≥ 0,40 | 280 |
| Regras oficiais com lift ≥ 1,35 | 12 |
| Regras oficiais com convicção ≥ 1,60 | 19 |
| Maior lift clássico | 1,3892 (Far Cry 6 → Roblox) |
| Lift clássico médio dos 528 pares | 1,2891 |
| Lift condicional ao tamanho (médio) | 1,0000 (máximo 1,1290) |
| Nulo: p-valor do maior lift clássico | 0,916 |
| Nulo: p-valor do maior lift condicional | 0,523 |
| Holdout: correlação lift treino × teste | -0,020 |
| Lift médio no teste | 1,2872 |
| Holdout repetido em 20 splits: correlação média | -0,042 (p05 -0,135; p95 0,147) |
| Recomendação HitRate@5: popularidade / Apriori / aleatório | 40,6% / 41,0% / 43,5% |

### Checklist do enunciado

| O que o desafio pede | Como foi atendido | Onde ver |
| --- | --- | --- |
| Identificar quais jogos são frequentemente comprados juntos | Itemsets frequentes, 528 pares e regras, com reprodução exata do oficial | Seções 5 e 6 |
| Avaliar as regras por suporte, confiança e lift | Tabela completa das regras, lift, leverage, convicção e lift condicional ao tamanho da cesta | Seções 5 e 6 |
| Obter insights para recomendações, bundles ou promoções | Diagnóstico honesto: as regras não sobrevivem ao nulo nem ao holdout; recomendações de próximo passo | Seção 9 |
| EDA: nomes únicos, mais vendidos e penetração na base de clientes | 33 jogos, ranking completo, penetração, χ² e figuras | Seção 3 |

## 1. O achado principal

A resolução oficial roda Apriori com `min_support = 0,35` e encontra
**173 itemsets** (33 jogos sozinhos e 140 pares,
nenhum triplo). A partir deles, gera **280 regras** com
confiança ≥ 0,40 e destaca **12 regras** com lift ≥ 1,35.
O maior lift é **1,3892**, da regra
`Far Cry 6 → Roblox` (suporte 0,3503,
confiança 0,7263). Os números são reproduzíveis
e este projeto os reproduz.

O problema é que eles **não sobrevivem a um teste nulo adequado**. O dataset tem
591 clientes, cada um com uma cesta entre 1 e 33 jogos (média
16,92). Se cada cliente tivesse escolhido os seus `k`
jogos uniformemente ao acaso, os pares teriam suporte médio
0,3387; o observado é
0,3387 — exatamente o esperado. O lift clássico
médio é 1,2891 porque o produto das marginais
(0,2629) ignora que clientes com cestas grandes aumentam a
chance de qualquer par. Quando se compara cada par com o nulo que preserva o
tamanho da cesta, o lift condicional médio é
1,0000 e o máximo é
1,1290.

No nulo com 500 simulações:

- o maior lift clássico observado (1,3892) é
  **menor** que a média do maior lift das simulações (1,4096);
  p-valor 0,916;
- o observado tem 26 pares com lift
  clássico > 1,35, contra 30,7 em média no nulo
  (p-valor 0,760);
- o maior lift condicional observado (1,1290)
  é igual à média do nulo (1,1299);
  p-valor 0,523.

No holdout, descobrindo regras em metade dos clientes e medindo na outra metade,
a correlação entre o lift no treino e o lift no teste é
**-0,020** e as dez regras com maior lift
no treino têm lift teste médio 1,2832 —
praticamente a média do teste (1,2872).

**Conclusão:** o Apriori funciona, mas este dataset não contém evidência de
associação entre jogos. As regras de maior lift são flutuações amostrais
filtradas por múltiplas comparações e por um confundidor de tamanho de cesta.
Usá-las para bundles ou recomendações seria agir sobre ruído.

## 2. Dados e integridade

O snapshot `data/raw/game_sales.csv` é conferido por SHA-256 antes de qualquer
análise.

| Verificação | Resultado |
| --- | --- |
| Registros | 10000 |
| Clientes únicos | 591 |
| Game IDs únicos | 33 |
| Game Names únicos | 33 |
| Valores ausentes | 0 |
| Duplicatas exatas | 0 |
| Pares cliente–jogo repetidos | 0 |
| Relação Game ID ↔ Game Name | 1:1 (conferida) |
| Impressão digital (SHA-256) | `420c69e7e016cc6a…` |

Cada linha é uma compra; como não há repetição de cliente–jogo, o número de
compras de um jogo é o número de clientes distintos que o possuem.

## 3. Análise exploratória

### 3.1 Tamanho das cestas

| métrica | valor |
| --- | --- |
| Clientes | 591 |
| Jogos no catálogo | 33 |
| Média de jogos por cliente | 16,920 |
| Desvio padrão | 9,405 |
| Mínimo | 1 |
| 1º quartil | 9,00 |
| Mediana | 17,00 |
| 3º quartil | 25,00 |
| Máximo | 33 |
| Assimetria | 0,039 |
| Curtose | -1,163 |
| Densidade da matriz | 51,3% |

![Distribuição do tamanho das cestas](figuras/distribuicao_cestas.png)


O teste χ² de aderência à Uniforme(1..33) dá estatística
39,02 com 32
graus de liberdade e **p = 0,1835**: não há
evidência contra a uniformidade. O tamanho mais comum tem
28 clientes; 17 clientes compraram
exatamente 1 jogo e 22 compraram os 33. Essa
heterogeneidade de 1 a 33 é o que fabrica o lift clássico.

### 3.2 Popularidade e penetração

![Frequência de compra dos 33 jogos](figuras/frequencia_jogos.png)

![Penetração dos 10 jogos mais vendidos](figuras/penetracao_top10.png)


Os cinco mais vendidos são Call of Duty: Modern Warfare (331 compras, 56,0%), Counter-Strike 2 (320 compras, 54,1%), Grand Theft Auto V (320 compras, 54,1%), Overwatch 2 (318 compras, 53,8%), NBA 2K24 (314 compras, 53,1%). Na outra ponta ficam Far Cry 6 (285 compras, 48,2%), The Witcher 3 (284 compras, 48,1%).
O teste χ² de popularidade uniforme entre os 33 jogos dá p =
0,9980: a popularidade varia pouco (de
48,1% a 56,0%
dos clientes). Por isso a probabilidade-base de qualquer jogo já é próxima de
50% — uma confiança de 70% em uma regra precisa ser comparada com essa base,
não com zero.

| jogo | game_id | compras | penetração (%) |
| --- | --- | ---: | --- |
| Call of Duty: Modern Warfare | GAME-0006 | 331 | 56,01 |
| Counter-Strike 2 | GAME-0019 | 320 | 54,15 |
| Grand Theft Auto V | GAME-0005 | 320 | 54,15 |
| Overwatch 2 | GAME-0018 | 318 | 53,81 |
| NBA 2K24 | GAME-0012 | 314 | 53,13 |
| Elden Ring | GAME-0013 | 313 | 52,96 |
| Fall Guys | GAME-0023 | 310 | 52,45 |
| Fortnite | GAME-0001 | 310 | 52,45 |
| Cyberpunk 2077 | GAME-0009 | 309 | 52,28 |
| Monster Hunter: World | GAME-0033 | 309 | 52,28 |
| Roblox | GAME-0021 | 309 | 52,28 |
| Rocket League | GAME-0024 | 309 | 52,28 |
| Halo Infinite | GAME-0029 | 308 | 52,12 |
| Apex Legends | GAME-0017 | 307 | 51,95 |
| God of War Ragnarök | GAME-0014 | 306 | 51,78 |
| Valorant | GAME-0004 | 305 | 51,61 |
| Among Us | GAME-0007 | 304 | 51,44 |
| PUBG: Battlegrounds | GAME-0030 | 304 | 51,44 |
| Destiny 2 | GAME-0031 | 302 | 51,10 |
| Hogwarts Legacy | GAME-0015 | 301 | 50,93 |
| League of Legends | GAME-0003 | 299 | 50,59 |
| The Sims 4 | GAME-0025 | 299 | 50,59 |
| Resident Evil 4 | GAME-0016 | 298 | 50,42 |
| Dota 2 | GAME-0020 | 296 | 50,08 |
| Genshin Impact | GAME-0032 | 295 | 49,92 |
| Battlefield 2042 | GAME-0027 | 293 | 49,58 |
| Red Dead Redemption 2 | GAME-0010 | 292 | 49,41 |
| Assassin's Creed Valhalla | GAME-0026 | 290 | 49,07 |
| ARK: Survival Evolved | GAME-0022 | 288 | 48,73 |
| Minecraft | GAME-0002 | 287 | 48,56 |
| FIFA 24 | GAME-0011 | 285 | 48,22 |
| Far Cry 6 | GAME-0028 | 285 | 48,22 |
| The Witcher 3 | GAME-0008 | 284 | 48,05 |

### 3.3 Correlação binária entre jogos

![Matriz de correlação entre os jogos](figuras/correlacao_cestas.png)


A correlação média fora da diagonal é
0,304 (mínima
0,175, máxima
0,404). Não é evidência de afinidade:
como clientes compram de 1 a 33 jogos, quem compra muito tem `1` em quase todas
as colunas e correlaciona positivamente com todo mundo. O mesmo confundidor que
infla o lift clássico infla essa matriz.

### 3.4 De onde vem o lift?

![Origem do lift clássico](figuras/origem_do_lift.png)


O produto das marginais médio é 0,2629; o nulo que preserva o
tamanho da cesta prevê 0,3387 para um par; o observado é
0,3387. O primeiro número é menor que os outros
dois somente porque ignora a heterogeneidade de tamanhos. O lift clássico nasce
dessa diferença.

## 4. Preparação da matriz para o Apriori

A matriz de cestas tem **591 clientes × 33 jogos**,
booleana, com densidade 51,3%. É obtida com
`pd.crosstab` e equivale à pivot table da resolução oficial: como não há
cliente–jogo duplicado, contar ou marcar presença dá a mesma matriz. O mlxtend
exige indicadores booleanos; não há coluna de ID sobrando nem cliente duplicado.

## 5. Reprodução da resolução oficial

| min_support | itemsets | tamanho_1 | tamanho_2 | tamanho_3 | tamanho_4_mais |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.40 | 33 | 33 | 0 | 0 | 0 |
| 0.35 | 173 | 33 | 140 | 0 | 0 |
| 0.30 | 554 | 33 | 520 | 1 | 0 |
| 0.25 | 3750 | 33 | 528 | 3189 | 0 |

![Itemsets por suporte mínimo](figuras/grade_suporte.png)


Com `min_support = 0,35`, o Apriori devolve **173 itemsets** —
33 de tamanho 1 e 140 de tamanho 2; **nenhum triplo**. Baixar o
suporte para 0,30 traz 554 itemsets (520 pares e 1 triplo); para 0,25 são 3.750
itemsets, dos quais 3.189 triplos. O corte de 0,35 não separa sinal de ruído: é
apenas um ponto em que só os pares mais frequentes por acaso sobrevivem.

| filtro | n_regras | suporte_medio | confianca_media | lift_medio | lift_maximo | conviccao_media |
| --- | ---: | --- | --- | --- | --- | --- |
| Confiança ≥ 0,40 | 280 | 0,3590 | 0,6822 | 1,2962 | 1,3892 | 1,4938 |
| Lift ≥ 1,35 | 12 | 0,3562 | 0,6982 | 1,3679 | 1,3892 | 1,6260 |
| Convicção ≥ 1,60 | 19 | 0,3633 | 0,7161 | 1,3394 | 1,3892 | 1,6386 |

As três métricas de filtro produzem conjuntos diferentes de regras (a mesma
regra pode aparecer em mais de um filtro). O comentário do notebook oficial diz
"conviction = 7", mas o código usa `min_threshold = 1.6`; reproduzimos o código.

As 12 regras com lift ≥ 1,35:

| ordem | regra | suporte | confiança | lift | leverage | convicção | confiança nula | excesso (pp) | lift condicional |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Far Cry 6 → Roblox | 0,3503 | 0,7263 | 1,3892 | 0,0981 | 1,7435 | 0,6606 | 6,6 | 1,0341 |
| 2 | Roblox → Far Cry 6 | 0,3503 | 0,6699 | 1,3892 | 0,0981 | 1,5685 | 0,6606 | 0,9 | 1,0341 |
| 3 | Resident Evil 4 → Fortnite | 0,3655 | 0,7248 | 1,3819 | 0,1010 | 1,7279 | 0,6606 | 6,4 | 1,0790 |
| 4 | Fortnite → Resident Evil 4 | 0,3655 | 0,6968 | 1,3819 | 0,1010 | 1,6350 | 0,6606 | 3,6 | 1,0790 |
| 5 | Fall Guys → Red Dead Redemption 2 | 0,3536 | 0,6742 | 1,3645 | 0,0945 | 1,5528 | 0,6606 | 1,4 | 1,0441 |
| 6 | Red Dead Redemption 2 → Fall Guys | 0,3536 | 0,7158 | 1,3645 | 0,0945 | 1,6727 | 0,6606 | 5,5 | 1,0441 |
| 7 | Resident Evil 4 → Fall Guys | 0,3604 | 0,7148 | 1,3627 | 0,0959 | 1,6669 | 0,6606 | 5,4 | 1,0640 |
| 8 | Fall Guys → Resident Evil 4 | 0,3604 | 0,6871 | 1,3627 | 0,0959 | 1,5844 | 0,6606 | 2,7 | 1,0640 |
| 9 | Roblox → Dota 2 | 0,3553 | 0,6796 | 1,3569 | 0,0935 | 1,5580 | 0,6606 | 1,9 | 1,0491 |
| 10 | Dota 2 → Roblox | 0,3553 | 0,7095 | 1,3569 | 0,0935 | 1,6423 | 0,6606 | 4,9 | 1,0491 |
| 11 | League of Legends → PUBG: Battlegrounds | 0,3519 | 0,6957 | 1,3524 | 0,0917 | 1,5956 | 0,6606 | 3,5 | 1,0391 |
| 12 | PUBG: Battlegrounds → League of Legends | 0,3519 | 0,6842 | 1,3524 | 0,0917 | 1,5646 | 0,6606 | 2,4 | 1,0391 |

![Distribuições de confiança, lift e convicção](figuras/regras_metricas.png)

![Suporte × confiança das regras oficiais](figuras/regras_suporte_confianca.png)

![Top regras por lift clássico](figuras/top_regras_lift.png)


As regras são todas pares nos dois sentidos (`A → B` e `B → A`), com suporte
entre 0,3503 e
0,3824, confiança entre
0,6254 e
0,7336 e lift entre
1,2016 e
1,3892.

## 6. Métricas explicadas e o confundidor do tamanho da cesta

```text
suporte(A → B)    = P(A ∩ B)
confiança(A → B)  = P(B | A) = suporte(A → B) / suporte(A)
lift(A → B)       = confiança(A → B) / suporte(B)
leverage(A → B)   = P(A ∩ B) − P(A) × P(B)
convicção(A → B)  = (1 − suporte(B)) / (1 − confiança(A → B))
```

O lift clássico compara o suporte do par com o produto das marginais
individuais. Isso supõe clientes com a mesma propensão de compra. Aqui a
propensão varia de 1 a 33 jogos; clientes grandes contribuem para o par e para
as duas marginais, então **até pares escolhidos ao acaso têm lift clássico em
torno de 1,29**. O lift condicional troca o produto das marginais pela
probabilidade esperada sob o nulo que preserva os tamanhos.

![Suporte dos 528 pares](figuras/pares_suporte.png)

![Lift clássico versus lift condicional](figuras/lift_marginal_vs_condicional.png)


| Leitura dos 528 pares | Valor |
| --- | ---: |
| Suporte médio observado | 0,3387 |
| Suporte esperado sob o nulo | 0,3387 |
| Lift clássico médio | 1,2891 |
| Lift clássico mínimo / máximo | 1,1495 / 1,3892 |
| Pares com lift clássico > 1,35 | 26 de 528 |
| Lift condicional médio | 1,0000 |
| Lift condicional desvio-padrão | 0,0487 |
| Lift condicional mínimo / máximo | 0,8442 / 1,1290 |
| Pares com suporte ≥ 0,35 (min_support) | 140 de 528 |

![Confiança observada versus confiança nula](figuras/confianca_excesso.png)


Mesmo a confiança "alta" é quase toda explicada pelo tamanho da cesta. A regra
de maior lift (`Far Cry 6 → Roblox`) tem confiança
0,7263; o nulo que preserva os tamanhos já
espera 0,6606 — um excesso de
6,6 pontos percentuais. O maior
excesso entre as 12 regras é
6,6 pontos percentuais
(`Far Cry 6 → Roblox`).

## 7. Teste nulo: o dataset é indistinguível de cestas aleatórias

O nulo mantém o tamanho da cesta de cada cliente e sorteia, sem reposição, quais
`k` dos 33 jogos ele comprou. Foram feitas 500
simulações com semente 42. O p-valor empírico é
`(1 + nº de simulações com estatística ≥ observada) / (1 + R)`.

| estatística | observado | média nula | p05 nula | p95 nula | p-valor |
| --- | --- | --- | --- | --- | --- |
| Maior lift clássico entre os 528 pares | 1,3892 | 1,4096 | 1,3869 | 1,4424 | 0,916 |
| Pares com lift clássico > 1,35 | 26,0000 | 30,6880 | 20,0000 | 43,0500 | 0,760 |
| Maior lift condicional ao tamanho | 1,1290 | 1,1299 | 1,0990 | 1,1640 | 0,523 |
| Pares com lift condicional > 1,10 | 10,0000 | 5,7520 | 0,0000 | 14,0000 | 0,176 |
| Maior excesso de confiança sobre o nulo | 0,0730 | 0,0800 | 0,0652 | 0,0972 | 0,752 |
| Dispersão dos suportes dos pares | 0,1434 | 0,1160 | 0,0843 | 0,1531 | 0,102 |

![Nulo para as métricas clássicas](figuras/nulo_marginal.png)

![Nulo para as métricas condicionadas ao tamanho](figuras/nulo_condicional.png)


Nenhuma estatística observada está na cauda superior do nulo. O maior lift
clássico observado é menor que a média do nulo
(1,4096), o número de pares com lift > 1,35 é menor que a
média nula (30,7) e o maior excesso de confiança observado
(0,0730) é praticamente a
média nula (0,0800). Em outras palavras, **o dataset se comporta
como se os jogos tivessem sido sorteados aleatoriamente para cada cliente,
respeitando apenas o tamanho da cesta**.

## 8. Validação em holdout: as regras não se repetem

Os 591 clientes foram divididos em treino e teste (50/50, semente
7). No treino, rodamos Apriori com `min_support = 0,35` (o mesmo do oficial) e
geramos regras com lift ≥ 1,20 — um corte mais permissivo que o oficial, para
ter 262 regras e poder medir a generalização. Todas são
regras de pares (1 → 1). Cada uma foi recalculada nos clientes de teste.

| métrica | valor |
| --- | --- |
| Regras descobertas no treino | 262 |
| Regras de pares (1 → 1) | 262 |
| Correlação lift treino × teste (Pearson) | -0,020 |
| Correlação lift treino × teste (Spearman) | -0,037 |
| Correlação confiança treino × teste | 0,111 |
| Lift médio no treino | 1,2977 |
| Lift médio no teste | 1,2872 |
| Percentil 95 do lift no teste | 1,3687 |
| Regras com lift teste > 1,35 | 11,5% |
| Lift teste médio das top 10 do treino | 1,2832 |
| Lift teste máximo das top 10 do treino | 1,3155 |
| Lift condicional médio no teste | 1,0119 |
| Excesso de confiança médio no teste (pp) | 0,40 |

![Lift no treino versus lift no teste](figuras/validacao_dispersao.png)

![Top 10 regras do treino no teste](figuras/validacao_top_regras.png)


A correlação entre o lift no treino e no teste é
-0,020 (Spearman
-0,037). As dez regras com maior lift
no treino têm lift teste médio 1,2832 —
abaixo do lift médio geral do teste (1,2872).
O lift condicional médio no teste é
1,0119 e o excesso de confiança
médio é 0,40 pontos
percentuais. As regras de maior lift no treino:

| ordem | regra | suporte treino | confiança treino | lift treino | suporte teste | confiança teste | lift teste | lift cond. teste | excesso (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Resident Evil 4 → Red Dead Redemption 2 | 0,3615 | 0,6948 | 1,4282 | 0,3153 | 0,6458 | 1,2873 | 0,9192 | -1,9 |
| 2 | Red Dead Redemption 2 → Resident Evil 4 | 0,3615 | 0,7431 | 1,4282 | 0,3153 | 0,6284 | 1,2873 | 0,9192 | -3,6 |
| 3 | God of War Ragnarök → NBA 2K24 | 0,3649 | 0,7552 | 1,4239 | 0,3729 | 0,6748 | 1,2680 | 1,0872 | 1,0 |
| 4 | NBA 2K24 → God of War Ragnarök | 0,3649 | 0,6879 | 1,4239 | 0,3729 | 0,7006 | 1,2680 | 1,0872 | 3,6 |
| 5 | Fall Guys → Red Dead Redemption 2 | 0,3716 | 0,6875 | 1,4132 | 0,3356 | 0,6600 | 1,3155 | 0,9785 | -0,4 |
| 6 | Red Dead Redemption 2 → Fall Guys | 0,3716 | 0,7639 | 1,4132 | 0,3356 | 0,6689 | 1,3155 | 0,9785 | 0,4 |
| 7 | Resident Evil 4 → Cyberpunk 2077 | 0,3750 | 0,7208 | 1,3944 | 0,3322 | 0,6806 | 1,2869 | 0,9686 | 1,6 |
| 8 | Cyberpunk 2077 → Resident Evil 4 | 0,3750 | 0,7255 | 1,3944 | 0,3322 | 0,6282 | 1,2869 | 0,9686 | -3,6 |
| 9 | Resident Evil 4 → Assassin's Creed Valhalla | 0,3649 | 0,7013 | 1,3839 | 0,2915 | 0,5972 | 1,2584 | 0,8500 | -6,7 |
| 10 | Assassin's Creed Valhalla → Resident Evil 4 | 0,3649 | 0,7200 | 1,3839 | 0,2915 | 0,6143 | 1,2584 | 0,8500 | -5,0 |

### Repetindo o holdout em vários splits

Um único split tem ruído. Repetimos o procedimento em
20 splits (sementes 1 a 20),
sempre com a mesma regra de descoberta:

| métrica | valor |
| --- | --- |
| Splits repetidos | 20 |
| Correlação média | -0,042 |
| Correlação p05 | -0,135 |
| Correlação p95 | 0,147 |
| Correlação mínima | -0,161 |
| Correlação máxima | 0,231 |
| Fração de splits com correlação negativa | 80,0% |
| Lift teste médio | 1,2892 |
| Lift teste médio das top 10 | 1,2756 |

![Correlação treino × teste ao longo dos splits](figuras/validacao_splits.png)


A correlação média é -0,042, com intervalo de
-0,135 a 0,147
e 80,0% dos splits com correlação negativa.
Em nenhum cenário o lift do treino vira uma previsão confiável do teste. O
resultado do split principal (correlação -0,020)
não é um acidente de uma semente.

## 9. O que isso significa para recomendações, bundles e promoções

Para medir a utilidade prática, escondemos um jogo comprado de cada cliente de
teste, removemos ele da cesta visível e pedimos para cada modelo ranquear os
jogos que o cliente ainda não tem. O jogo escondido está entre os candidatos.
Comparamos popularidade do treino, regras do Apriori com fallback de
popularidade e escolha aleatória:

| modelo | HitRate@1 | HitRate@5 | MRR@5 |
| --- | --- | --- | --- |
| Popularidade | 14,2% | 40,6% | 23,1% |
| Apriori + popularidade | 12,2% | 41,0% | 21,7% |
| Aleatório | 11,7% | 43,5% | 22,5% |

![Próximo item: popularidade × Apriori × aleatório](figuras/recomendacao_metricas.png)


Nas 288 cestas de teste, o HitRate@5 da popularidade é
40,6%; o Apriori +
popularidade fica em 41,0% — um ganho de
0,3 pontos percentuais sobre a popularidade, mas
2,5 pontos abaixo do aleatório
(43,5%). No HitRate@1: popularidade
14,2%, Apriori 12,2% e aleatório
11,7%. A cobertura das regras é
99,0% e a média de candidatos por cliente é
16,6. Não há evidência de ganho prático em
recomendação; o aleatório é um baseline mais forte que as regras.

1. **Não usar estas regras para bundles ou descontos.** A regra de maior lift
   (`Far Cry 6 → Roblox`) só supera o acaso em
   6,6 pontos percentuais, não
   se replica no holdout e não passa do nulo. Um bundle baseado nela teria
   desempenho indistinguível de escolher jogos ao acaso.
2. **Desconfiar de confiança alta com itens populares.** Roblox aparece em cerca
   de 52,3%
   das cestas; a "confiança" de 70–73% é apenas a popularidade do consequente
   mais o efeito do tamanho da cesta.
3. **Trocar a pergunta antes de trocar o algoritmo.** Se o objetivo é
   recomendação, avaliar modelos de recomendação (popularidade como baseline,
   filtragem colaborativa, matriz de itens) com métricas de ranking em holdout
   (precision@k, recall@k, NDCG) e um teste A/B com receita. Apriori pode ser
   uma ferramenta de descoberta, mas não uma justificativa de decisão.
4. **Desenhar o dado para responder à pergunta.** Para detectar afinidade real,
   coletar cestas com variação de tamanho controlada (ou registrar impressões e
   exposição), incluir preço, gênero, plataforma e tempo, e testar hipóteses
   pré-registradas com correção para múltiplas comparações.
5. **Aproveitar o que o Apriori mostrou de verdade.** Neste dataset, o achado
   útil é sobre a estrutura dos dados: cestas quase uniformes, jogos quase
   equiprováveis e nenhum par diferenciado. Isso é uma informação valiosa para
   não gastar esforço em regras que só reproduzem o tamanho da cesta.

## 10. Limitações

- O dataset parece sintético ou gerado por sorteio uniforme de cestas; as
  conclusões valem para ele, não para um e-commerce real.
- O teste nulo assume escolha uniforme dentro de cada tamanho de cesta; é um
  modelo plausível e reproduzível, não a única explicação possível.
- O holdout usa 50% dos clientes (~295). O split principal usa a semente 7 e o
  estudo repete o procedimento em vários splits; a ausência de correlação
  treino × teste e os p-valores do nulo contam a mesma história.
- Apriori é sensível a `min_support`; os resultados de suporte, confiança e lift
  são cálculos exatos sobre a matriz, mas a seleção de regras é uma decisão
  humana.
- Associação não é causalidade. Mesmo que houvesse lift, ele não diria que
  comprar A faz comprar B.
- Com 591 clientes e 33 jogos, o poder para detectar associações muito fracas é
  limitado; o estudo mostra ausência de evidência de associações relevantes
  para estes dados, não prova que nenhuma associação exista em qualquer escala.
- A resolução oficial usa comentário de convicção 7 e código 1,6; este relatório
  reproduz o código.

## 11. Como reproduzir

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -e ".[dev]"

apriori-games resumo
apriori-games relatorio
apriori-games regras --min-support 0.35 --min-lift 1.35 --saida reports/regras_oficiais.csv
```

Sem o console script: `python -m apriori_games relatorio`.

O notebook `notebooks/desafio.ipynb` é executado pela CI do início ao fim. Se
uma célula quebrar, o build fica vermelho.

## 12. Referências

- Desafio: [Rocketseat — Encontrando padrões de compra em e-commerce de games](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-apriori).
- Resolução oficial: [`rocketseat-education/Desenvolvimento-de-IA`](https://github.com/rocketseat-education/Desenvolvimento-de-IA/commit/56fdef5af18470868f5bc0c873947265460312a2).
- Dataset: [`game_sales.csv`](https://github.com/rocketseat-education/Desenvolvimento-de-IA/blob/main/ia-para-produtos-desafio-apriori/datasets/game_sales.csv).
- Agrawal, R.; Srikant, R. (1994). *Fast algorithms for mining association rules*.
- Tan, P.-N.; Kumar, V.; Srivastava, J. (2004). *Selecting the right objective measure for association analysis*.
- mlxtend: [`apriori`](https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/apriori/) e [`association_rules`](https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/association_rules/).
