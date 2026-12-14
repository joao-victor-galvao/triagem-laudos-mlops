# Avaliação crítica do dataset

> Este documento responde, com números, a uma pergunta incômoda: **o dataset serviu ou foi incipiente?**
> As análises são **descritivas**: medem consequências de decisões já tomadas (campeão, limiar e regra de
> rotulagem foram escolhidos antes, só com validação cruzada no treino). Nenhum resultado abaixo mudou o
> campeão, o limiar ou a regra. Tudo é reproduzível com `python -m triage.analysis all`; os dados brutos
> ficam em `reports/dataset/` (JSON, PNG e o CSV da revisão manual).

## 1. Resumo executivo

**Veredito: o dataset serviu para o que o projeto precisava, mas é incipiente para qualquer afirmação
clínica.**

- **Serviu** para construir e demonstrar o ciclo MLOps completo com um classificador que supera com folga
  o baseline de regras (+13,7 p.p. de F2 urgente no holdout, +20,4 p.p. na CV) e cuja curva de aprendizado
  já está em platô: dobrar o treino de 50% para 100% rendeu +2,0 p.p. de F2 no holdout, dentro do ruído.
- **É incipiente** porque (1) o holdout tem só **67 urgentes**: o F2 urgente é 72,7% com IC 95% de 64,6% a
  79,2%, então diferenças de poucos pontos entre modelos não são distinguíveis; (2) o rótulo é derivado de
  MeSH, com concordância **moderada** com um segundo rotulador (kappa 0,52) e, na revisão manual de 60
  discordâncias, **35% dos casos são ambíguos** mesmo para leitura atenta; (3) é um único tipo de exame, em
  inglês, de uma única instituição; (4) a impressão do radiologista já carrega a conclusão, o que torna a
  tarefa mais fácil do que seria na rotina.
- **Pontos fortes encontrados:** o ML agrega de verdade; a superioridade do ML sobre as regras se mantém com ou sem a
  regra de gravidade; os duplicados não inflam a métrica do urgente; o IC do urgente cabe no critério de
  10 p.p. (por pouco).
- **Pontos fracos encontrados:** ruído de rótulo estimado de 6,7% no eixo urgente, mas com IC 95% de 2,7% a
  14,9% e, se os casos ambíguos contassem como erro, até 25%; 60% dos laudos normais do treino têm texto
  repetido (a classe normal é padronizada, logo fácil).

## 2. Critérios fixados no planejamento, antes do treino, e veredito

| Pergunta | Evidência medida | Limiar de "incipiente" | Veredito |
|---|---|---|---|
| Os dados bastam? | Ganho de F2 urgente de 75% para 100% do treino: **+1,2 p.p. na CV** (0,738 para 0,750) e +1,6 p.p. no holdout (0,730 para 0,747) | ganho >= 3 p.p. ("ainda subindo forte") | ✅ platô (com ressalva: o desvio entre folds, ~4 p.p., é maior que qualquer ganho) |
| O urgente é confiável? | Meia largura do IC 95% no holdout (67 urgentes): **recall 8,2 p.p.** (77,3% a 93,7%); F2 7,3 p.p. (64,6% a 79,2%) | meia largura > 10 p.p. | ✅ por pouco; o piso do recall (77%) impede promessas de "quase todo urgente" |
| O rótulo é bom? | Kappa MeSH x LLM **0,52** (concordância 71,8%); ruído estimado no eixo urgente **6,7%** (IC 95% 2,7% a 14,9%); 21 de 60 casos revisados ambíguos | > 10% de rótulos claramente errados | ⚠️ o ponto passa, o IC não exclui 10% e o cenário "ambíguo conta como erro" dá 25% |
| A regra de gravidade se sustenta? | Com regra: F2 holdout 0,747 (0,670 a 0,810); sem regra: 0,785 (0,719 a 0,839); IC se sobrepõem, ML bate o baseline nas duas (+15,7 e +12,0 p.p.) | resultado muda de conclusão | ⚠️ a conclusão sobre o ML não muda, mas a regra redefine o que é urgente (+33% de urgentes sem ela) e, sem ela, 2 de 89 urgentes viram "normal" |
| O ML agrega? | Campeão versionado: F2 urgente **72,7% x 59,0%** do baseline = **+13,7 p.p.** (retreinado no treino inteiro: +15,7 p.p., IC pareado 8,2 a 23,0) | ganho < 5 p.p. | ✅ (o baseline tem recall maior, 97,0% x 86,6%, e precisão bem menor) |
| Duplicados importam? | 685 de 2.982 laudos do treino (23,0%) têm texto repetido, **nenhum urgente**; inflação do F2 urgente com split ingênuo: **-0,5 p.p.** (dp 0,7); do F1 macro: +1,2 p.p. (dp 1,1) | diferença grande | ✅ não inflam o urgente; mas mostram a padronização: 60% dos normais do treino são repetidos |
| Até onde vale? | Seção 9 | discussão escrita | ⚠️ um exame, inglês, uma instituição, rótulo derivado |

Cobertura (análise extra): a impressão sozinha reproduz o desempenho do texto completo
(seção 8), o que é um sinal de que a tarefa é mais fácil do que parece: ⚠️.

## 3. Curva de aprendizado

Mesmo pipeline e hiperparâmetros do campeão (regressão logística, C = 0,3), com subconjuntos **aninhados,
estratificados e agrupados por hash do texto**; o limiar é re-tunado por CV dentro de cada fração, como no
treino. O holdout (746 laudos) só mede. As ondas 1, 2 e 3 do Airflow são os pontos de 50%, 75% e 100%.

| Fração | Laudos | Urgentes | Limiar | F2 urgente na CV (média ± dp) | Recall urgente na CV | F2 no holdout (IC 95%) | Recall no holdout (IC 95%) |
|---:|---:|---:|---:|---|---|---|---|
| 25% | 754 | 66 | 0,35 | 0,753 ± 0,064 | 0,955 ± 0,037 | 0,699 (0,622 a 0,763) | 0,881 (0,797 a 0,949) |
| 50% | 1.493 | 132 | 0,40 | 0,728 ± 0,052 | 0,856 ± 0,060 | 0,727 (0,646 a 0,792) | 0,866 (0,773 a 0,937) |
| 75% | 2.237 | 198 | 0,40 | 0,738 ± 0,038 | 0,868 ± 0,045 | 0,730 (0,649 a 0,796) | 0,866 (0,776 a 0,939) |
| 100% | 2.982 | 264 | 0,40 | 0,750 ± 0,037 | 0,883 ± 0,048 | 0,747 (0,670 a 0,810) | 0,881 (0,800 a 0,949) |

![Curva de aprendizado](../reports/dataset/learning_curve.png)

**Leitura.** A curva no holdout sobe devagar (0,699, 0,727, 0,730, 0,747) e a da CV é plana e ruidosa (o
ponto de 25% é o maior provavelmente porque o limiar baixo, 0,35, empurra o recall para 95%). O ganho do último
trecho (75% para 100%) é de 1,2 p.p. na CV e 1,6 p.p. no holdout, abaixo do critério de 3 p.p. (definido
em `config.LEARNING_CURVE_STRONG_GAIN` antes de rodar). Conclusão honesta: **mais dados do mesmo tipo
trariam pouco para este modelo**; o teto parece vir do rótulo e da representação (TF-IDF), não do volume.
Cuidado: com ~67 urgentes no holdout e dp de ~4 p.p. entre folds, a curva não distingue ganhos menores que
isso.

## 4. Confiança no urgente (IC do campeão)

O campeão versionado (`20261214T154510Z-2c2fdcf3-w1`) no holdout de 746 laudos, com 67 urgentes:

| Métrica | Valor | IC 95% (bootstrap) | Meia largura | Critério (<= 10 p.p.) |
|---|---:|---|---:|---|
| Recall urgente | 86,6% | 77,3% a 93,7% | 8,2 p.p. | passa |
| F2 urgente | 72,7% | 64,6% a 79,2% | 7,3 p.p. | passa |

Passa, mas com folga curta (1,8 p.p. no recall). Na prática, **não se pode afirmar** que o recall real seja
maior que ~77%. Se a decisão clínica exigisse "recall >= 95%", este conjunto não permitiria comprovar.

## 5. Concordância entre rotuladores (MeSH x LLM)

Segundo rotulador: LLM (GPT-5.2) que gerou rótulos CheXpert-14 para os mesmos laudos (dataset Kaggle
`nafizsadmanpreetom/iu-xray-14gpt5`, MIT; junção `uid` = `report_id`, 3.728 de 3.728). Conversão em urgência:
urgente = pneumotórax, derrame, edema, consolidação, pneumonia ou fratura "presente"; normal = "No Finding"
sem outro achado; atenção = o resto. Achados "incertos" não contam.

![Matrizes de confusão MeSH x LLM](../reports/dataset/label_agreement.png)

| | Concordância | Kappa | Kappa binário (urgente x não) | Urgente só no MeSH | Urgente só no LLM | Urgente nos dois |
|---|---:|---:|---:|---:|---:|---:|
| **Com** regra de gravidade | 71,8% | **0,52** | 0,63 | 122 | 88 | 209 |
| **Sem** regra de gravidade | 72,6% | 0,54 | 0,72 | 173 | 16 | 281 |

- **Normal é confiável:** 1.283 dos 1.355 normais do MeSH (94,7%) o LLM também chama de normal.
- **A maior discordância não é erro, é taxonomia:** 775 laudos "atenção" no MeSH são "normal" para o LLM. Os
  termos MeSH mais frequentes neles (laudos que os contêm) são pulmão (161; por exemplo, hipoinsuflação), vértebras torácicas (136), calcinose (94), coluna (79), granuloma calcificado (74),
  escoliose (50), aterosclerose (47) e aorta (43 e 38): achados reais que o CheXpert-14 não tem como
  classificar.
- **A regra de gravidade explica as outras 88 discordâncias:** sem ela, só 16 laudos são urgentes apenas
  para o LLM (o MeSH quase não deixa urgente escapar); com ela, 88 (efeito de "derrame pequeno", "edema
  leve" etc. rebaixados para atenção).
- **Reprodução da auditoria:** a análise exploratória do planejamento registrava 71,5%; o valor reproduzido é 71,8%. A diferença de 0,3 p.p. vem
  de um detalhe da exploração inicial (1.354 normais contra 1.355 no pipeline final, após a resolução de
  conflitos por voto da maioria). O restante bate: kappa 0,52, 88 e 16 casos "só LLM".

## 6. Revisão manual direcionada (60 laudos)

**Como foi feita.** Em vez de 50 laudos aleatórios, os 60 casos vêm das **discordâncias no eixo urgente**,
onde está o risco clínico: 30 sorteados (semente 42) de "MeSH urgente x LLM não urgente" (122 casos) e 30
de "LLM urgente x MeSH não urgente" (88 casos), sobre os 3.728 laudos rotulados (não só o holdout). Cada
caso foi lido (findings e impression) e adjudicado: `mesh_correto` (o rótulo MeSH é defensável),
`llm_correto` (o LLM tem razão: o rótulo MeSH está claramente errado) ou `ambiguo`, com um código de motivo
de vocabulário fixo.

> **Limitação declarada:** a adjudicação foi feita por um **agente de IA (Claude) sob supervisão do
> autor, sem formação em radiologia**. É uma estimativa de ruído, **não verdade clínica**. O CSV
> (`reports/dataset/manual_review.csv`) tem só `report_id`, direção, rótulos, termos MeSH, veredito e código
> de motivo; **nenhum texto de laudo** é versionado (a base tem licença CC BY-NC-ND). Os casos não lidos
> (aqueles em que MeSH e LLM concordam) podem ter erros comuns aos dois: o ruído real é, no mínimo, o que
> segue.

| Direção (n lido / total) | `mesh_correto` | `llm_correto` | `ambiguo` |
|---|---:|---:|---:|
| MeSH urgente x LLM não (30 / 122) | 12 | 4 | 14 |
| LLM urgente x MeSH não (30 / 88) | 19 | 4 | 7 |
| **Total (60)** | **31** | **8** | **21** |

| Código de motivo | Casos | Onde aparece |
|---|---:|---|
| `achado_resolvido_ou_cronico` | 17 | quase só em "LLM urgente": fraturas de costela e clavícula antigas ou já consolidadas, o LLM marca "fratura presente" |
| `lacuna_taxonomia` | 13 | quase só em "MeSH urgente": infiltrado, doença do espaço aéreo e massa viram só "opacidade" ou "lesão" para o CheXpert-14, que a conversão não trata como urgente |
| `achado_leve_regra_gravidade` | 13 | derrame pequeno, edema leve etc. rebaixados pela regra |
| `incerteza_no_texto` | 9 | laudo hesitante ("atelectasia versus infiltrado") |
| `erro_mesh` | 3 | MeSH não indexou um achado agudo descrito (IDs 206, 1015, 3419) |
| `termo_mesh_amplo` | 2 | termo MeSH mais forte que o texto |
| `erro_llm` | 2 | LLM leu mal (por exemplo, fratura de eletrodo de marca-passo) |
| `negacao_mal_lida` | 1 | |

**Taxa de ruído estimada no eixo urgente.**

- `llm_correto` entre os 60: **8 de 60 = 13,3%** (IC 95% de Wilson 6,9% a 24,2%); 4 de 30 em cada direção
  (13,3%, IC 5,3% a 29,7%).
- Extrapolando para o eixo inteiro (união dos urgentes por MeSH ou LLM = 419 laudos): **~28 laudos
  claramente errados, ou 6,7%** (IC 95% aproximado de 2,7% a 14,9%).
- Critério do planejamento (mais de 10% = incipiente): **o ponto passa, o IC não exclui 10%.** Se os 21 casos
  ambíguos contassem como erro do MeSH, o ruído iria a **25%** (cenário extremo, apenas para dar o teto).
- Veredito da linha: ⚠️.

**O que a revisão ensina.**

1. Boa parte dos "urgentes só no MeSH" é limitação do segundo rotulador (taxonomia do CheXpert-14), não
   erro do MeSH: 12 dos 30 casos lidos dessa direção são `mesh_correto` por lacuna de taxonomia. O kappa de
   0,52 **subestima** a qualidade do MeSH.
2. As discordâncias que sobram são onde a medicina é incerta: "atelectasia versus infiltrado" e "derrame
   pequeno" ficam na fronteira atenção/urgente. A regra de gravidade é a decisão mais sensível do projeto:
   dos 11 casos revisados rebaixados por ela, 4 foram `mesh_correto` e 7 `ambiguo`; sem formação clínica não
   é possível arbitrar. Dos 8 erros claros do MeSH, 4 são urgentes indevidos (achado crônico ou termo amplo demais) e 4 são
   urgentes não indexados (3 `erro_mesh`, com achado agudo descrito no texto e ausente do MeSH, IDs 206,
   1015 e 3419; e 1 deformidade vertebral aguda fora da taxonomia). Isso sugere revisão por radiologista
   antes de qualquer uso real.
3. O LLM também erra (fratura de eletrodo lida como fratura óssea, negação mal lida, fraturas antigas
   tratadas como agudas): **nenhum dos dois rotuladores é verdade de referência.**

## 7. Sensibilidade à regra de gravidade

O candidato campeão (mesmos hiperparâmetros, mesma CV, limiar re-tunado) treinado com e sem a regra. O split
(pertinência por `uid`) é o mesmo; o holdout correspondente usa os rótulos de cada versão. **Os conjuntos
de urgentes diferem** (sem a regra: 365 urgentes no treino e 89 no holdout, contra 264 e 67), então a
comparação vale pela **conclusão**, não pelo número.

| Versão | Urgentes treino / holdout | CV F2 urgente | Holdout F2 (IC 95%) | Holdout recall (IC 95%) | Urgente previsto como normal | Ganho sobre o baseline (holdout, IC pareado) |
|---|---|---|---|---|---:|---|
| Com regra | 264 / 67 | 0,750 ± 0,037 | 0,747 (0,670 a 0,810) | 0,881 (0,800 a 0,949) | 0,0% | +15,7 p.p. (8,2 a 23,0) |
| Sem regra | 365 / 89 | 0,793 ± 0,031 | 0,785 (0,719 a 0,839) | 0,888 (0,820 a 0,954) | 2,2% (2 de 89) | +12,0 p.p. (5,0 a 19,0) |

**Leitura:** os ICs se sobrepõem em F2 e recall, o ML supera o baseline com folga nas duas versões, então a
conclusão **não muda**. A regra deixa o problema um pouco mais difícil (F2 menor) em troca de rótulos mais
coerentes com "urgente de verdade"; sem ela, 2 urgentes passam como normal (com ela, nenhum no holdout).
Os rótulos mais "limpos" não são necessariamente melhores: ver a seção 6 sobre a ambiguidade.

**Transparência sobre o critério.** O plano do projeto fixou "resultado muda de conclusão" sem operacionalizar. Na
primeira execução usamos "zero urgentes previstos como normal nas duas versões", o que dava "muda" (2,2%
sem a regra). Depois adotamos "ML supera o baseline nas duas versões e os ICs de F2 e recall se sobrepõem".
Como essa definição foi escolhida **após** ver o primeiro resultado, o veredito fica em ⚠️, e não em ✅: a
conclusão sobre o *valor do ML* é robusta, mas a regra de gravidade **define o problema** (quais laudos
contam como urgentes) e tem efeito clínico mensurável. Não há como validá-la sem um radiologista.

## 8. Ganho sobre o baseline, duplicados e cobertura

### 8.1 O ML agrega? (critério: ganho >= 5 p.p.)

| Comparação | F2 urgente ML | F2 urgente baseline | Ganho |
|---|---:|---:|---:|
| CV no treino inteiro | 0,750 | 0,546 | +20,4 p.p. |
| Holdout, campeão versionado (onda 1) | 0,727 | 0,590 | **+13,7 p.p.** |
| Holdout, retreinado no treino inteiro | 0,747 | 0,590 | +15,7 p.p. (IC 95% pareado 8,2 a 23,0) |

Honestidade sobre o baseline: ele tem **recall maior** (97,0% contra 86,6% no holdout) e precisão bem
menor (23,0% contra 44,3%). O ganho do ML é de precisão: ele troca ~10 p.p. de recall por quase o dobro de
precisão. Quem priorizasse recall a qualquer custo poderia preferir as regras; o F2 (recall pesa 2x) é a
métrica escolhida por critério clínico e favorece o ML.

### 8.2 Duplicados: split agrupado x ingênuo

No treino (2.982 laudos), **2.420 textos únicos**: 685 laudos (23,0%) pertencem a 123 grupos de texto
repetido (o maior tem 34 laudos). Por classe: **646 normais**, 39 atenção e **0 urgentes**. Ou seja, 60% dos
1.084 laudos normais do treino repetem o texto de outro: é a classe mais padronizada.

CV do campeão repetida com 5 sementes, `StratifiedGroupKFold` (agrupado) contra `StratifiedKFold` (ingênuo):

| Métrica | Agrupado | Ingênuo | Diferença (ingênuo - agrupado) |
|---|---:|---:|---|
| F2 urgente | 0,750 | 0,746 | **-0,5 p.p.** (dp 0,7) |
| F1 macro | 0,769 | 0,781 | +1,2 p.p. (dp 1,1) |

Nenhuma inflação no urgente, porque **não há urgente duplicado**; o F1 macro infla um pouco (vazamento na
classe normal). O agrupamento continua correto como proteção; só não mudou o resultado que importa.

### 8.3 Cobertura e dependência da impressão

![Comprimento dos laudos](../reports/dataset/text_length.png)

- Comprimento (palavras de findings + impression): mediana 34, p5 15, p95 75; mediana por classe: normal
  26, atenção 39, urgente 47. Só 5,6% têm até 15 palavras.
- **13,0% dos laudos (483) têm só a impressão** (sem `findings`): 157 normais, 264 atenção e 62 urgentes.
- **Dependência da impressão** (teste descritivo, sem retreinar, campeão da onda 1; 646 laudos do holdout com
  as duas seções, 49 urgentes):

| Texto de entrada | F2 urgente (IC 95%) | Recall urgente (IC 95%) | Precisão | Urgente previsto como normal |
|---|---|---|---:|---:|
| Completo (findings + impression) | 67,3% (56,9 a 75,5) | 81,6% (70,6 a 91,5) | 39,6% | 0,0% |
| Só findings | 59,5% (48,2 a 69,2) | 71,4% (58,0 a 83,3) | 35,7% | 4,1% |
| Só impression | 69,2% (59,9 a 76,7) | 91,8% (83,3 a 98,5) | 34,9% | 4,1% |

A **impressão sozinha** reproduz (até supera, dentro do ruído) o desempenho do texto completo; só com os
findings o F2 cai ~8 p.p. Isso é compatível com a hipótese de que **a impressão já contém a conclusão do
radiologista**, e o modelo aprende a lê-la mais do que a inferir do achado. Ressalva: o modelo foi treinado
com o texto concatenado, então texto parcial é uma mudança de distribuição (por exemplo, o TF-IDF de um
texto mais curto tem pesos maiores, o que explica o recall mais alto da impressão com menos precisão); o
resultado é indicativo, não uma medida exata.

## 9. O que o dataset não permite afirmar

- **Um único tipo de exame** (raio-X de tórax PA e lateral). Nada aqui diz como o modelo se comportaria
  em tomografia, ressonância ou outros laudos de texto.
- **Inglês e uma instituição** (Indiana University, década de 2010, hospital da rede acadêmica). Vocabulário,
  estilo e perfil de pacientes de um hospital brasileiro seriam outros: o desempenho na produção pode ser
  pior, e o desvio de distribuição é o risco principal.
- **Rótulo derivado de MeSH, não decidido por clínico para triagem.** O MeSH indexa o que o laudo diz;
  "urgente" foi **definido por regra** (lista de termos mais regra de gravidade), não observado. O desfecho
  clínico real (o paciente precisou de atendimento imediato?) não existe nos dados.
- **Tarefa possivelmente fácil.** A impressão do radiologista já traz a conclusão (seção 8.3); o modelo
  classifica texto que já resume o diagnóstico, não decide a partir de imagem ou prontuário.
- **Classe atenção heterogênea.** Reúne de calcificações incidentais a cardiomegalia e "talvez infiltrado":
  54,8% do conjunto, e onde mora a maior parte das confusões do modelo (na matriz do campeão, 47 atenções
  previstas como normal e 73 como urgente, além de 68 normais previstos como atenção).
- **Poucos urgentes** (331 no total, 67 no holdout): qualquer métrica do urgente tem IC largo (seção 4).
- **Dados estáticos, ondas simuladas.** O dataset não tem datas: as "ondas" do retreino são fatias
  determinísticas do mesmo conjunto, não deriva temporal real. A demonstração do Airflow prova o
  mecanismo (gate recusa um modelo pior), não que a qualidade melhoraria com dados novos.
- **Viés de seleção do gate.** O quality gate escolhe entre poucas versões usando o holdout; isso gera um
  viés otimista pequeno (hiperparâmetros e limiar vêm só da CV do treino).

## 10. Alternativas avaliadas (varredura Kaggle + Hugging Face + literatura, 2026-12-14)

| Base | Por que não |
|---|---|
| Medical Abstracts TC (sugerida no enunciado) | resumos de artigos; rótulo = tipo de doença, não urgência |
| MIMIC-III / MIMIC-IV-ED / MIETIC (sugeridas) | acesso credenciado (PhysioNet) e o termo de uso proíbe redistribuir |
| MTSamples (Kaggle, CC0, ~5 mil) | rótulo = especialidade; mapear para urgência é artificial |
| Triagem ED Yale / ESI (560 mil) | tabular; queixa em colunas binárias, sem texto livre |
| Triagem KTAS Coreia | 1.267 linhas (< 2.000) e licença indefinida |
| Triagem conversacional / multilíngue (HF) | sintéticas, geradas por LLM; não são laudos |
| ROCO / legendas de imagem radiológica (HF) | legendas de figuras de artigos, não laudos |
| BRATECA, SemClinBr (PT-BR) | credenciados ou anotação de entidades, não classificação |
| PadChest (espanhol) | exige cadastro e termo; a amostra pública tem ~15 KB de rótulos |

Escolha: laudos de raio-X de tórax da Indiana University (OpenI), único candidato com texto livre real,
volume suficiente (3.728 laudos úteis), licença que permite uso acadêmico (CC BY-NC-ND 4.0) e um rótulo
estruturado (MeSH) com qualificadores de gravidade.

## 11. O que faríamos com mais tempo ou dados

1. **Rotulagem por radiologistas**, com dupla leitura e concordância medida, sobre um conjunto de
   discordâncias e uma amostra aleatória: troca a "estimativa de ruído" por verdade de referência e dá
   o veredito final sobre a regra de gravidade.
2. **Acesso a MIMIC-CXR** (credenciamento PhysioNet): mais de 200 mil laudos, de outra instituição, o que
   mediria a robustez a mudança de hospital.
3. **Laudos em PT-BR**, de parceria com um hospital, sob LGPD e comitê de ética: o dado de fato do caso de
   uso.
4. **Desfecho clínico como rótulo** (tempo até o atendimento, internação) em vez de regra sobre MeSH.
5. **Mais urgentes** no conjunto de avaliação (centenas), para estreitar o IC a uma meia largura de ~3 p.p.
6. **Representação contextual** (modelo de linguagem biomédico) e **calibração**: testar se o teto atual
   é do TF-IDF ou do rótulo; só vale depois de melhorar o rótulo.
7. **Deriva real**: coletar datas e monitorar a distribuição de entrada ao longo do tempo.

## 12. Reprodução

```bash
docker compose run --rm dev python -m triage.analysis download-llm-labels   # opcional: baixa o CSV do LLM
docker compose run --rm dev python -m triage.analysis all                    # ~10 min
docker compose run --rm dev python -m triage.analysis review-summary         # resume a revisão manual
```

Código em `src/triage/analysis/`; testes em `tests/unit/test_analysis_*.py` (dados sintéticos, offline).
