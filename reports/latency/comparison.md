# Comparação de latência: scikit-learn x ONNX Runtime

- Protocolo: 200 aquecimentos descartados e 2000 medições por cenário, concorrência 1, lotes [1, 8, 32]; textos: holdout (746 laudos, ciclados em ordem fixa).
- Ambiente: serviço `bench` (cgroup `cpu.max`: 100000 100000, i.e. 1 vCPU; 1 GB), Python 3.12.16, scikit-learn 1.10.0, ONNX Runtime 1.32.0, commit d87476d3.
- Cada combinação (modelo, backend) roda num processo próprio, sequencialmente. ONNX Runtime com 1 thread (`intra_op`/`inter_op`), execução sequencial, `ORT_ENABLE_ALL`. Os modelos foram treinados na onda 1, com os hiperparâmetros e limiares da seleção por validação cruzada; o logreg é o próprio campeão versionado.
- Medição única, em uma máquina com WSL2: os números absolutos variam entre execuções (principalmente p99); as razões entre backends são o que importa.

## 1. Resumo: campeão (logreg), lote 1

| Campeão (logreg), lote 1 (ms) | scikit-learn | ONNX | Ganho (speedup) |
| --- | ---: | ---: | ---: |
| HTTP `/predict` p50 | 2,48 | 1,80 | 1,38x |
| HTTP `/predict` p95 | 3,08 | 2,31 | 1,33x |
| HTTP `/predict` p99 | 3,46 | 2,99 | 1,16x |
| In-process (só o modelo) p50 | 0,605 | 0,094 | 6,41x |
| In-process (só o modelo) p95 | 0,724 | 0,139 | 5,23x |
| In-process (só o modelo) p99 | 0,856 | 0,164 | 5,23x |

## 2. Speedup (scikit-learn ÷ ONNX), in-process, por modelo e lote

| Modelo | Lote | p50 sklearn | p50 ONNX | Speedup p50 | p95 sklearn | p95 ONNX | Speedup p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Regressão logística (campeão) | 1 | 0,605 | 0,094 | **6,4x** | 0,724 | 0,139 | **5,2x** |
| Regressão logística (campeão) | 8 | 0,941 | 0,414 | **2,3x** | 1,318 | 0,545 | **2,4x** |
| Regressão logística (campeão) | 32 | 1,912 | 1,484 | **1,3x** | 2,344 | 1,957 | **1,2x** |
| LinearSVC calibrado | 1 | 2,204 | 0,131 | **16,8x** | 2,876 | 0,192 | **15,0x** |
| LinearSVC calibrado | 8 | 2,592 | 0,505 | **5,1x** | 3,417 | 0,704 | **4,9x** |
| LinearSVC calibrado | 32 | 3,625 | 1,692 | **2,1x** | 4,863 | 2,306 | **2,1x** |
| Random forest | 1 | 18,845 | 0,182 | **103,4x** | 29,433 | 0,270 | **108,9x** |
| Random forest | 8 | 19,802 | 0,754 | **26,2x** | 23,951 | 1,069 | **22,4x** |
| Random forest | 32 | 22,464 | 3,488 | **6,4x** | 27,201 | 4,458 | **6,1x** |
| Complement NB (extra) | 1 | 0,723 | 0,109 | **6,6x** | 1,084 | 0,188 | **5,8x** |
| Complement NB (extra) | 8 | 1,122 | 0,439 | **2,6x** | 1,817 | 0,596 | **3,0x** |
| Complement NB (extra) | 32 | 2,117 | 1,554 | **1,4x** | 3,354 | 2,153 | **1,6x** |

## 3. Latências in-process completas

| Modelo | Backend | Lote | p50 (ms) | p95 (ms) | p99 (ms) | Vazão (laudos/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regressão logística (campeão) | scikit-learn | 1 | 0,605 | 0,724 | 0,856 | 1621 |
| Regressão logística (campeão) | scikit-learn | 8 | 0,941 | 1,318 | 1,462 | 8156 |
| Regressão logística (campeão) | scikit-learn | 32 | 1,912 | 2,344 | 2,934 | 16339 |
| Regressão logística (campeão) | ONNX | 1 | 0,094 | 0,139 | 0,164 | 9862 |
| Regressão logística (campeão) | ONNX | 8 | 0,414 | 0,545 | 0,648 | 18745 |
| Regressão logística (campeão) | ONNX | 32 | 1,484 | 1,957 | 2,187 | 20884 |
| LinearSVC calibrado | scikit-learn | 1 | 2,204 | 2,876 | 3,787 | 437 |
| LinearSVC calibrado | scikit-learn | 8 | 2,592 | 3,417 | 4,013 | 2979 |
| LinearSVC calibrado | scikit-learn | 32 | 3,625 | 4,863 | 5,812 | 8480 |
| LinearSVC calibrado | ONNX | 1 | 0,131 | 0,192 | 0,240 | 7144 |
| LinearSVC calibrado | ONNX | 8 | 0,505 | 0,704 | 0,781 | 15163 |
| LinearSVC calibrado | ONNX | 32 | 1,692 | 2,306 | 2,536 | 18068 |
| Random forest | scikit-learn | 1 | 18,845 | 29,433 | 46,271 | 49 |
| Random forest | scikit-learn | 8 | 19,802 | 23,951 | 26,432 | 394 |
| Random forest | scikit-learn | 32 | 22,464 | 27,201 | 30,425 | 1390 |
| Random forest | scikit-learn (n_jobs=1) | 1 | 18,749 | 23,761 | 28,839 | 52 |
| Random forest | scikit-learn (n_jobs=1) | 8 | 19,528 | 24,549 | 28,603 | 397 |
| Random forest | scikit-learn (n_jobs=1) | 32 | 22,630 | 27,605 | 30,952 | 1376 |
| Random forest | ONNX | 1 | 0,182 | 0,270 | 0,323 | 5225 |
| Random forest | ONNX | 8 | 0,754 | 1,069 | 1,330 | 10065 |
| Random forest | ONNX | 32 | 3,488 | 4,458 | 5,156 | 8901 |
| Complement NB (extra) | scikit-learn | 1 | 0,723 | 1,084 | 1,404 | 1298 |
| Complement NB (extra) | scikit-learn | 8 | 1,122 | 1,817 | 2,203 | 6482 |
| Complement NB (extra) | scikit-learn | 32 | 2,117 | 3,354 | 4,263 | 13890 |
| Complement NB (extra) | ONNX | 1 | 0,109 | 0,188 | 0,260 | 8144 |
| Complement NB (extra) | ONNX | 8 | 0,439 | 0,596 | 0,662 | 17634 |
| Complement NB (extra) | ONNX | 32 | 1,554 | 2,153 | 2,548 | 19544 |
| Complement NB (extra) | ONNX int8 | 1 | 0,104 | 0,159 | 0,196 | 8960 |
| Complement NB (extra) | ONNX int8 | 8 | 0,433 | 0,605 | 0,680 | 17679 |
| Complement NB (extra) | ONNX int8 | 32 | 1,551 | 2,023 | 2,302 | 20003 |

## 4. Artefato, tempo de carga e memória

RSS da carga = aumento de memória residente ao carregar o modelo (para o scikit-learn inclui importar scikit-learn/SciPy na primeira carga). A 1ª carga também inclui esses imports; a mediana é das 5 cargas (as 4 últimas já com as bibliotecas em memória). RSS do processo = ao final da medição.

| Modelo | Backend | Artefato (MB) | Carga, mediana de 5 (ms) | Carga, 1ª (ms) | RSS da carga (MB) | RSS do processo (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regressão logística (campeão) | scikit-learn | 0,22 | 14 | 2718 | 94 | 134 |
| Regressão logística (campeão) | ONNX | 0,20 | 10 | 583 | 45 | 89 |
| LinearSVC calibrado | scikit-learn | 0,43 | 16 | 2612 | 95 | 136 |
| LinearSVC calibrado | ONNX | 0,33 | 20 | 580 | 45 | 92 |
| Random forest | scikit-learn | 22,28 | 526 | 3360 | 142 | 185 |
| Random forest | scikit-learn (n_jobs=1) | 22,28 | 563 | 3598 | 142 | 186 |
| Random forest | ONNX | 5,16 | 88 | 699 | 105 | 168 |
| Complement NB (extra) | scikit-learn | 0,36 | 17 | 2722 | 90 | 131 |
| Complement NB (extra) | ONNX | 0,19 | 12 | 545 | 45 | 90 |
| Complement NB (extra) | ONNX int8 | 0,13 | 11 | 584 | 45 | 90 |

Perfil do scikit-learn, lote 1 (mediana em µs por chamada; o classificador é obtido por diferença entre o pipeline e o TF-IDF):

| Modelo | predict_proba (µs) | TF-IDF (µs) | Classificador (µs) | Detalhe |
| --- | ---: | ---: | ---: | ---: |
| Regressão logística (campeão) | 582 | 374 | 208 | - |
| LinearSVC calibrado | 2359 | 391 | 1968 | - |
| Random forest | 18827 | 399 | 18428 | 61 µs por árvore (300 árvores) |

## 5. HTTP (campeão, lote 1, 8 e 32)

API em container (1 vCPU / 1 GB), `MODEL_BACKEND` trocado entre as rodadas (container recriado), mesmo gerador de requisições e mesmos textos do holdout.

| Lote | scikit-learn p50 / p95 / p99 (ms) | ONNX p50 / p95 / p99 (ms) | Speedup p50 / p95 | Vazão (laudos/s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 2,48 / 3,08 / 3,46 | 1,80 / 2,31 / 2,99 | 1,38x / 1,33x | 373 -> 511 |
| 8 | 3,22 / 4,14 / 5,12 | 2,40 / 3,02 / 3,48 | 1,35x / 1,37x | 2312 -> 3250 |
| 32 | 4,58 / 6,00 / 6,98 | 4,40 / 5,71 / 7,20 | 1,04x / 1,05x | 6617 -> 6879 |

Memória do container da API após o benchmark (`docker stats`): scikit-learn 119 MB, ONNX 70 MB.

## 6. Paridade scikit-learn x ONNX (holdout inteiro)

| Modelo | Limiar | Concordância de classe | max abs dp | Paridade |
| --- | ---: | ---: | ---: | ---: |
| Regressão logística (campeão) | 0,40 | 100,00% (0 de 746) | 1,1e-07 | aprovada |
| LinearSVC calibrado | 0,15 | 100,00% (0 de 746) | 1,9e-07 | aprovada |
| Random forest | 0,25 | 100,00% (0 de 746) | 8,8e-07 | aprovada |
| Complement NB (extra) | 0,20 | 100,00% (0 de 746) | 4,6e-06 | aprovada |

## 7. Quantização dinâmica int8 (experimental)

- **Regressão logística (campeão)**: sem operadores quantizáveis (usa operadores do domínio `ai.onnx.ml`); o grafo sai idêntico, o ganho é nulo e nada foi gravado.
- **LinearSVC calibrado**: sem operadores quantizáveis (usa operadores do domínio `ai.onnx.ml`); o grafo sai idêntico, o ganho é nulo e nada foi gravado.
- **Random forest**: sem operadores quantizáveis (usa operadores do domínio `ai.onnx.ml`); o grafo sai idêntico, o ganho é nulo e nada foi gravado.
- **Complement NB (extra)**: quantização aplicada (único modelo com `MatMul`). Paridade com o scikit-learn: concordância de classe 98,93% e max abs dp 2,0e-02, FORA do critério de promoção. Lote 1: p50 0,109 -> 0,104 ms (1,05x), p95 0,188 -> 0,159 ms (1,18x); arquivo 0,19 -> 0,13 MB.

## 8. Conclusão

- **Ponta a ponta (HTTP, campeão, lote 1):** p95 de 3,08 ms para 2,31 ms (1,33x) e p50 de 2,48 ms para 1,80 ms (1,38x). A meta de p95 < 50 ms já era atendida pelo scikit-learn e continua atendida; o ganho percebido pelo cliente é menor que o do modelo puro porque a latência HTTP inclui rede local, FastAPI, validação e serialização, que o ONNX não muda.
- **Modelo puro (in-process), campeão:** lote 1 de 0,605 ms para 0,094 ms no p50 (6,4x) e de 0,724 ms para 0,139 ms no p95 (5,2x). O ganho encolhe com o lote (lote 32: 1,3x no p50), porque o scikit-learn amortiza o custo fixo por chamada.
- **Floresta:** é onde o ONNX mais ganha: 18,84 ms para 0,18 ms no p50 do lote 1 (103x).
- **Sem ganho relevante:** nenhum cenário dos três modelos principais ficou abaixo de 1,2x no p50.
- **Quantização int8:** sem efeito nos três modelos principais (lineares e árvores usam operadores do domínio `ai.onnx.ml`, que a quantização dinâmica não toca). Só o Complement NB tem `MatMul`: lá o ganho de latência é pequeno e vem com perda de paridade (seção 7). Não foi forçada e não é usada em produção.
- **Paridade:** concordância de classe mínima de 100,00% (após o limiar) e diferença máxima de probabilidade de 4,6e-06 entre os modelos exportados, no holdout inteiro; o critério de promoção (concordância >= 99,5% e max abs dp < 1e-4) é atendido com folga.
- **Camada HTTP:** com o ONNX, o `/predict` leva 1,80 ms no p50 e o modelo puro 0,094 ms: cerca de 1,71 ms por requisição são de FastAPI, validação, serialização e rede local, que o ONNX não altera. Por isso o ganho ponta a ponta é bem menor que o do modelo.
- **HTTP sem ganho relevante (< 1,2x):** lote 32 (1,04x no p50); com lotes grandes pesam a tokenização, o JSON e a rede, e o custo fixo do scikit-learn já está amortizado.

**Por que o ganho difere entre os modelos lineares e a floresta?**

- *Modelos lineares (logreg, LinearSVC):* a matemática é minúscula (um produto esparso por uma matriz de coeficientes), então o tempo do scikit-learn é quase todo **sobrecusto por chamada em Python**, e é isso que o grafo ONNX elimina (tokenização, TF-IDF e classificação em C++, numa única passada). No campeão, medido: TF-IDF 374 µs e classificador 208 µs de um total de 582 µs; a conta de fato é pequena, o resto é sobrecusto de Python (tokenização por regex, montagem da matriz esparsa, validação de entrada). No LinearSVC calibrado o classificador é mais caro porque a calibração combina um modelo por fold e por classe. O ganho é maior no lote 1 e diminui com o lote: o custo fixo por chamada é amortizado e sobra o custo proporcional de tokenizar cada laudo, que o ONNX também paga.
- *Floresta aleatória:* o `predict_proba` do scikit-learn percorre as árvores uma a uma num laço em Python (uma chamada por árvore, com validação própria), então o custo cresce com o número de árvores mesmo para um único laudo. Medido: 61 µs por árvore (300 árvores, 18,4 ms no total). No ONNX o `TreeEnsembleClassifier` percorre todas em C++ de uma vez; é onde o ONNX mais ajuda. Fixar `n_jobs=1` no scikit-learn não muda o resultado (linha extra da tabela): o gargalo não é o paralelismo, e sim o laço Python.
- *Memória:* o processo ONNX não importa scikit-learn nem SciPy, então carrega menos código (RSS da carga de ~45 MB contra ~95 MB nos modelos lineares); o artefato da floresta também encolhe (22,3 -> 5,2 MB).

![p95 por modelo e backend (lote 1)](comparison.png)
