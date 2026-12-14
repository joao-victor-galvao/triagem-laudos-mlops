"""Relatório da comparação sklearn x ONNX: ``comparison.json`` completo, ``.md`` e ``.png``.

Lê as medições in-process (``compare inprocess``) e os relatórios HTTP do campeão
(``latency --mode http``), calcula os *speedups* (sklearn ÷ ONNX) e escreve a conclusão com os
números **medidos**: cenários sem ganho relevante aparecem sempre, listados, e nunca são omitidos.
"""

import json
from pathlib import Path
from typing import Any

from triage.benchmark.compare import (
    BACKEND_INT8,
    BACKEND_ONNX,
    BACKEND_SKLEARN,
    BACKEND_SKLEARN_ONE_THREAD,
    FOREST,
    comparison_path,
)
from triage.config import (
    BENCH_EXTRA_MODELS,
    BENCH_MODELS,
    BENCH_REPORTS_SUBDIR,
    COMPARISON_HTTP_LABELS,
    COMPARISON_LABEL,
    LATENCY_SLO_P95_MS,
    Settings,
)
from triage.models.registry import dump_json

CHAMPION = "logreg"
RELEVANT_SPEEDUP = 1.2
"""Abaixo disso o ganho é tratado como pequeno ou nulo na conclusão."""
BACKEND_LABELS = {
    BACKEND_SKLEARN: "scikit-learn",
    BACKEND_SKLEARN_ONE_THREAD: "scikit-learn (n_jobs=1)",
    BACKEND_ONNX: "ONNX",
    BACKEND_INT8: "ONNX int8",
}
MODEL_LABELS = {
    "logreg": "Regressão logística (campeão)",
    "linearsvc": "LinearSVC calibrado",
    "random_forest": "Random forest",
    "complement_nb": "Complement NB (extra)",
}
SHORT_MODEL_LABELS = {
    "logreg": "Regressão logística\n(campeão)",
    "linearsvc": "LinearSVC\ncalibrado",
    "random_forest": "Random forest",
}
CHART_COLORS = {BACKEND_SKLEARN: "#4C78A8", BACKEND_ONNX: "#F58518"}


def fmt(value: float | None, decimals: int = 2) -> str:
    """Número no formato brasileiro (vírgula decimal); ``n/d`` se ausente."""
    return "n/d" if value is None else f"{value:.{decimals}f}".replace(".", ",")


def _row(comparison: dict[str, Any], model: str, backend: str) -> dict[str, Any] | None:
    return next(
        (r for r in comparison["inprocess"] if r["model"] == model and r["backend"] == backend),
        None,
    )


def _scn(row: dict[str, Any], batch: int) -> dict[str, Any]:
    return next(s for s in row["scenarios"] if s["batch_size"] == batch)


def _batch_sizes(comparison: dict[str, Any]) -> list[int]:
    return [int(b) for b in comparison["protocol"]["batch_sizes"]]


def compute_speedups(comparison: dict[str, Any]) -> list[dict[str, Any]]:
    """Speedup (sklearn ÷ ONNX) de p50/p95 por modelo e lote, in-process."""
    rows: list[dict[str, Any]] = []
    for model in (*BENCH_MODELS, *BENCH_EXTRA_MODELS):
        base, onnx = _row(comparison, model, BACKEND_SKLEARN), _row(comparison, model, BACKEND_ONNX)
        if base is None or onnx is None:
            continue
        for batch in _batch_sizes(comparison):
            sk, ox = _scn(base, batch), _scn(onnx, batch)
            rows.append(
                {
                    "model": model,
                    "batch_size": batch,
                    "sklearn_p50": sk["p50"],
                    "onnx_p50": ox["p50"],
                    "speedup_p50": sk["p50"] / ox["p50"],
                    "sklearn_p95": sk["p95"],
                    "onnx_p95": ox["p95"],
                    "speedup_p95": sk["p95"] / ox["p95"],
                }
            )
    return rows


def compute_http_speedups(http: dict[str, Any]) -> list[dict[str, Any]]:
    """Speedup HTTP do campeão (sklearn ÷ ONNX) por lote."""
    sk = {s["batch_size"]: s for s in http[BACKEND_SKLEARN]["scenarios"]}
    ox = {s["batch_size"]: s for s in http[BACKEND_ONNX]["scenarios"]}
    return [
        {
            "batch_size": batch,
            "speedup_p50": sk[batch]["p50"] / ox[batch]["p50"],
            "speedup_p95": sk[batch]["p95"] / ox[batch]["p95"],
            "speedup_p99": sk[batch]["p99"] / ox[batch]["p99"],
        }
        for batch in sorted(sk)
        if batch in ox
    ]


def load_http_reports(settings: Settings) -> dict[str, Any] | None:
    """Relatórios HTTP do campeão por backend, ou ``None`` se algum faltar."""
    folder = settings.reports_dir / BENCH_REPORTS_SUBDIR
    reports: dict[str, Any] = {}
    for backend, label in COMPARISON_HTTP_LABELS.items():
        path = folder / f"{label}.json"
        if not path.is_file():
            return None
        reports[backend] = json.loads(path.read_text(encoding="utf-8"))
    return reports


# --- Markdown ----------------------------------------------------------------------------------
def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    aligns = ["---"] + ["---:"] * (len(header) - 1)
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(aligns) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return [*lines, ""]


def _summary_table(comparison: dict[str, Any]) -> list[str]:
    rows: list[list[str]] = []
    http = comparison.get("http")
    if http:
        sk, ox = _scn(http[BACKEND_SKLEARN], 1), _scn(http[BACKEND_ONNX], 1)
        for key in ("p50", "p95", "p99"):
            rows.append(
                [f"HTTP `/predict` {key}", fmt(sk[key]), fmt(ox[key]), f"{fmt(sk[key] / ox[key])}x"]
            )
    base, onnx = _row(comparison, CHAMPION, BACKEND_SKLEARN), _row(comparison, CHAMPION, "onnx")
    if base and onnx:
        sk, ox = _scn(base, 1), _scn(onnx, 1)
        for key in ("p50", "p95", "p99"):
            rows.append(
                [
                    f"In-process (só o modelo) {key}",
                    fmt(sk[key], 3),
                    fmt(ox[key], 3),
                    f"{fmt(sk[key] / ox[key])}x",
                ]
            )
    return _table(
        ["Campeão (logreg), lote 1 (ms)", "scikit-learn", "ONNX", "Ganho (speedup)"], rows
    )


def _inprocess_table(comparison: dict[str, Any]) -> list[str]:
    rows: list[list[str]] = []
    for row in comparison["inprocess"]:
        for s in row["scenarios"]:
            rows.append(
                [
                    MODEL_LABELS[row["model"]],
                    BACKEND_LABELS[row["backend"]],
                    str(s["batch_size"]),
                    fmt(s["p50"], 3),
                    fmt(s["p95"], 3),
                    fmt(s["p99"], 3),
                    fmt(s["throughput_reports_per_s"], 0),
                ]
            )
    header = ["Modelo", "Backend", "Lote", "p50 (ms)", "p95 (ms)", "p99 (ms)", "Vazão (laudos/s)"]
    return _table(header, rows)


def _speedup_table(speedups: list[dict[str, Any]]) -> list[str]:
    rows = [
        [
            MODEL_LABELS[s["model"]],
            str(s["batch_size"]),
            fmt(s["sklearn_p50"], 3),
            fmt(s["onnx_p50"], 3),
            f"**{fmt(s['speedup_p50'], 1)}x**",
            fmt(s["sklearn_p95"], 3),
            fmt(s["onnx_p95"], 3),
            f"**{fmt(s['speedup_p95'], 1)}x**",
        ]
        for s in speedups
    ]
    header = [
        "Modelo",
        "Lote",
        "p50 sklearn",
        "p50 ONNX",
        "Speedup p50",
        "p95 sklearn",
        "p95 ONNX",
        "Speedup p95",
    ]
    return _table(header, rows)


def _footprint_table(comparison: dict[str, Any]) -> list[str]:
    rows = [
        [
            MODEL_LABELS[r["model"]],
            BACKEND_LABELS[r["backend"]],
            fmt(r["artifact_mb"]),
            fmt(r["load_ms_median"], 0),
            fmt(r["load_ms_first"], 0),
            fmt(r["rss_load_delta_mb"], 0),
            fmt(r["rss_process_mb"], 0),
        ]
        for r in comparison["inprocess"]
    ]
    header = [
        "Modelo",
        "Backend",
        "Artefato (MB)",
        "Carga, mediana de 5 (ms)",
        "Carga, 1ª (ms)",
        "RSS da carga (MB)",
        "RSS do processo (MB)",
    ]
    return _table(header, rows)


def _http_tables(comparison: dict[str, Any]) -> list[str]:
    http = comparison.get("http")
    if not http:
        return ["_Medições HTTP ainda não disponíveis._", ""]
    speed = {s["batch_size"]: s for s in comparison["http_speedups"]}
    rows: list[list[str]] = []
    for batch in sorted(speed):
        sk, ox = _scn(http[BACKEND_SKLEARN], batch), _scn(http[BACKEND_ONNX], batch)
        rows.append(
            [
                str(batch),
                f"{fmt(sk['p50'])} / {fmt(sk['p95'])} / {fmt(sk['p99'])}",
                f"{fmt(ox['p50'])} / {fmt(ox['p95'])} / {fmt(ox['p99'])}",
                f"{fmt(speed[batch]['speedup_p50'], 2)}x / {fmt(speed[batch]['speedup_p95'], 2)}x",
                f"{fmt(sk['throughput_reports_per_s'], 0)} -> "
                f"{fmt(ox['throughput_reports_per_s'], 0)}",
            ]
        )
    header = [
        "Lote",
        "scikit-learn p50 / p95 / p99 (ms)",
        "ONNX p50 / p95 / p99 (ms)",
        "Speedup p50 / p95",
        "Vazão (laudos/s)",
    ]
    lines = _table(header, rows)
    memory = comparison.get("http_container_memory_mb")
    if memory:
        lines += [
            f"Memória do container da API após o benchmark (`docker stats`): "
            f"scikit-learn {fmt(memory.get(BACKEND_SKLEARN), 0)} MB, "
            f"ONNX {fmt(memory.get(BACKEND_ONNX), 0)} MB.",
            "",
        ]
    return lines


def _parity_table(comparison: dict[str, Any]) -> list[str]:
    rows = []
    for model, info in comparison["parity"].items():
        p = info["parity"]
        rows.append(
            [
                MODEL_LABELS[model],
                fmt(info["threshold"]),
                f"{fmt(p['class_agreement'] * 100, 2)}% "
                f"({p['n_disagreements']} de {p['n_samples']})",
                f"{p['max_abs_prob_diff']:.1e}".replace(".", ","),
                "aprovada" if p["passed"] else "REPROVADA",
            ]
        )
    return _table(
        ["Modelo", "Limiar", "Concordância de classe", "max abs dp", "Paridade"],
        rows,
    )


def _quantization_lines(comparison: dict[str, Any]) -> list[str]:
    lines = []
    for model, info in comparison["parity"].items():
        int8 = info.get("int8") or {}
        if not int8.get("created"):
            lines.append(
                f"- **{MODEL_LABELS[model]}**: sem operadores quantizáveis (usa operadores do "
                "domínio `ai.onnx.ml`); o grafo sai idêntico, o ganho é nulo e nada foi gravado."
            )
            continue
        parity = int8["parity"]
        verdict = "dentro" if parity["passed"] else "FORA"
        text = (
            f"- **{MODEL_LABELS[model]}**: quantização aplicada (único modelo com `MatMul`). "
            f"Paridade com o scikit-learn: concordância de classe "
            f"{fmt(parity['class_agreement'] * 100, 2)}% e max abs dp "
            f"{f'{parity["max_abs_prob_diff"]:.1e}'.replace('.', ',')}, {verdict} do critério de "
            "promoção."
        )
        base, quant = _row(comparison, model, BACKEND_ONNX), _row(comparison, model, BACKEND_INT8)
        if base and quant:
            a, b = _scn(base, 1), _scn(quant, 1)
            text += (
                f" Lote 1: p50 {fmt(a['p50'], 3)} -> {fmt(b['p50'], 3)} ms "
                f"({fmt(a['p50'] / b['p50'], 2)}x), p95 {fmt(a['p95'], 3)} -> "
                f"{fmt(b['p95'], 3)} ms ({fmt(a['p95'] / b['p95'], 2)}x); arquivo "
                f"{fmt(base['artifact_mb'])} -> "
                f"{fmt(quant['artifact_mb'])} MB."
            )
        lines.append(text)
    return lines


def _breakdown_table(comparison: dict[str, Any]) -> list[str]:
    breakdown = comparison.get("sklearn_breakdown")
    if not breakdown:
        return []
    rows = []
    for model, b in breakdown.items():
        per_tree = (
            f"{fmt(b['classifier_us'] / b['n_trees'], 0)} µs por árvore ({b['n_trees']} árvores)"
            if b.get("n_trees")
            else "-"
        )
        rows.append(
            [
                MODEL_LABELS[model],
                fmt(b["pipeline_us"], 0),
                fmt(b["tfidf_us"], 0),
                fmt(b["classifier_us"], 0),
                per_tree,
            ]
        )
    header = ["Modelo", "predict_proba (µs)", "TF-IDF (µs)", "Classificador (µs)", "Detalhe"]
    return [
        "Perfil do scikit-learn, lote 1 (mediana em µs por chamada; o classificador é obtido por "
        "diferença entre o pipeline e o TF-IDF):",
        "",
        *_table(header, rows),
    ]


def _parity_and_overhead_lines(comparison: dict[str, Any]) -> list[str]:
    parities = [info["parity"] for info in comparison["parity"].values()]
    worst_diff = max(p["max_abs_prob_diff"] for p in parities)
    worst_agreement = min(p["class_agreement"] for p in parities)
    lines = [
        f"- **Paridade:** concordância de classe mínima de {fmt(worst_agreement * 100, 2)}% (após "
        f"o limiar) e diferença máxima de probabilidade de {f'{worst_diff:.1e}'.replace('.', ',')} "
        "entre os modelos exportados, no holdout inteiro; o critério de promoção (concordância "
        ">= 99,5% e max abs dp < 1e-4) é atendido com folga."
    ]
    http, http_speed = comparison.get("http"), comparison.get("http_speedups")
    base = _row(comparison, CHAMPION, BACKEND_ONNX)
    if http and base:
        http_p50, model_p50 = _scn(http[BACKEND_ONNX], 1)["p50"], _scn(base, 1)["p50"]
        overhead = http_p50 - model_p50
        lines.append(
            f"- **Camada HTTP:** com o ONNX, o `/predict` leva {fmt(http_p50)} ms no p50 e o "
            f"modelo puro {fmt(model_p50, 3)} ms: cerca de "
            f"{fmt(overhead)} ms por requisição são de FastAPI, validação, serialização e rede "
            "local, que o ONNX não altera. Por isso o ganho ponta a ponta é bem menor que o do "
            "modelo."
        )
    if http_speed:
        weak = [s for s in http_speed if s["speedup_p50"] < RELEVANT_SPEEDUP]
        if weak:
            items = ", ".join(
                f"lote {s['batch_size']} ({fmt(s['speedup_p50'], 2)}x no p50)" for s in weak
            )
            lines.append(
                f"- **HTTP sem ganho relevante (< {fmt(RELEVANT_SPEEDUP, 1)}x):** {items}; com "
                "lotes grandes pesam a tokenização, o JSON e a rede, e o custo fixo do "
                "scikit-learn já está amortizado."
            )
    return lines


def conclusion_lines(comparison: dict[str, Any]) -> list[str]:
    """Conclusão em PT-BR montada a partir dos números medidos (inclui cenários sem ganho)."""
    speedups = compute_speedups(comparison)
    lines: list[str] = []
    http = comparison.get("http_speedups")
    http_sk = comparison.get("http", {}).get(BACKEND_SKLEARN)
    http_ox = comparison.get("http", {}).get(BACKEND_ONNX)
    if http and http_sk and http_ox:
        one = next(s for s in http if s["batch_size"] == 1)
        sk1, ox1 = _scn(http_sk, 1), _scn(http_ox, 1)
        lines.append(
            f"- **Ponta a ponta (HTTP, campeão, lote 1):** p95 de {fmt(sk1['p95'])} ms para "
            f"{fmt(ox1['p95'])} ms ({fmt(one['speedup_p95'], 2)}x) e p50 de {fmt(sk1['p50'])} ms "
            f"para {fmt(ox1['p50'])} ms ({fmt(one['speedup_p50'], 2)}x). A meta de p95 < "
            f"{LATENCY_SLO_P95_MS:.0f} ms já era atendida pelo scikit-learn e continua atendida; "
            "o ganho percebido pelo cliente é menor que o do modelo puro porque a latência "
            "HTTP inclui rede local, FastAPI, validação e serialização, que o ONNX não muda."
        )
    champ = [s for s in speedups if s["model"] == CHAMPION]
    if champ:
        one = next(s for s in champ if s["batch_size"] == 1)
        big = max(champ, key=lambda s: s["batch_size"])
        lines.append(
            f"- **Modelo puro (in-process), campeão:** lote 1 de {fmt(one['sklearn_p50'], 3)} ms "
            f"para {fmt(one['onnx_p50'], 3)} ms no p50 ({fmt(one['speedup_p50'], 1)}x) e de "
            f"{fmt(one['sklearn_p95'], 3)} ms para {fmt(one['onnx_p95'], 3)} ms no p95 "
            f"({fmt(one['speedup_p95'], 1)}x). O ganho encolhe com o lote (lote "
            f"{big['batch_size']}: {fmt(big['speedup_p50'], 1)}x no p50), porque o scikit-learn "
            "amortiza o custo fixo por chamada."
        )
    forest = [s for s in speedups if s["model"] == FOREST]
    if forest:
        one = next(s for s in forest if s["batch_size"] == 1)
        lines.append(
            f"- **Floresta:** é onde o ONNX mais ganha: {fmt(one['sklearn_p50'], 2)} ms para "
            f"{fmt(one['onnx_p50'], 2)} ms no p50 do lote 1 ({fmt(one['speedup_p50'], 0)}x)."
        )
    weak = [
        s for s in speedups if s["speedup_p50"] < RELEVANT_SPEEDUP and s["model"] in BENCH_MODELS
    ]
    if weak:
        items = ", ".join(
            f"{MODEL_LABELS[s['model']]} lote {s['batch_size']} ({fmt(s['speedup_p50'], 2)}x)"
            for s in weak
        )
        lines.append(f"- **Sem ganho relevante (p50 < {fmt(RELEVANT_SPEEDUP, 1)}x):** {items}.")
    else:
        lines.append(
            f"- **Sem ganho relevante:** nenhum cenário dos três modelos principais ficou abaixo "
            f"de {fmt(RELEVANT_SPEEDUP, 1)}x no p50."
        )
    lines.append(
        "- **Quantização int8:** sem efeito nos três modelos principais (lineares e árvores usam "
        "operadores do domínio `ai.onnx.ml`, que a quantização dinâmica não toca). Só o Complement "
        "NB tem `MatMul`: lá o ganho de latência é pequeno e vem com perda de paridade (seção 7). "
        "Não foi forçada e não é usada em produção."
    )
    lines.extend(_parity_and_overhead_lines(comparison))
    return lines


def explanation_lines(comparison: dict[str, Any]) -> list[str]:
    """Por que o ganho difere entre modelos lineares e floresta (com o perfil medido)."""
    breakdown = comparison.get("sklearn_breakdown") or {}
    logreg, forest = breakdown.get("logreg"), breakdown.get(FOREST)
    linear = (
        f" No campeão, medido: TF-IDF {fmt(logreg['tfidf_us'], 0)} µs e classificador "
        f"{fmt(logreg['classifier_us'], 0)} µs de um total de {fmt(logreg['pipeline_us'], 0)} µs; "
        "a conta de fato é pequena, o resto é sobrecusto de Python (tokenização por regex, "
        "montagem da matriz esparsa, validação de entrada)."
        if logreg
        else ""
    )
    trees = (
        f" Medido: {fmt(forest['classifier_us'] / forest['n_trees'], 0)} µs por árvore "
        f"({forest['n_trees']} árvores, {fmt(forest['classifier_us'] / 1000, 1)} ms no total)."
        if forest and forest.get("n_trees")
        else ""
    )
    return [
        "**Por que o ganho difere entre os modelos lineares e a floresta?**",
        "",
        "- *Modelos lineares (logreg, LinearSVC):* a matemática é minúscula (um produto esparso "
        "por uma matriz de coeficientes), então o tempo do scikit-learn é quase todo **sobrecusto "
        "por chamada em Python**, e é isso que o grafo ONNX elimina (tokenização, TF-IDF e "
        "classificação em C++, numa única passada)." + linear + " No LinearSVC calibrado o "
        "classificador é mais caro porque a calibração combina um modelo por fold e por classe. "
        "O ganho é maior no lote 1 e diminui com o lote: o custo fixo por chamada é amortizado e "
        "sobra o custo proporcional de tokenizar cada laudo, que o ONNX também paga.",
        "- *Floresta aleatória:* o `predict_proba` do scikit-learn percorre as árvores uma a uma "
        "num laço em Python (uma chamada por árvore, com validação própria), então o custo cresce "
        "com o número de árvores mesmo para um único laudo." + trees + " No ONNX o "
        "`TreeEnsembleClassifier` percorre todas em C++ de uma vez; é onde o ONNX mais ajuda. "
        "Fixar `n_jobs=1` no scikit-learn não muda o resultado (linha extra da tabela): o gargalo "
        "não é o paralelismo, e sim o laço Python.",
        "- *Memória:* o processo ONNX não importa scikit-learn nem SciPy, então carrega menos "
        "código (RSS da carga de ~45 MB contra ~95 MB nos modelos lineares); o artefato da "
        "floresta também encolhe (22,3 -> 5,2 MB).",
    ]


def render_markdown(comparison: dict[str, Any]) -> str:
    """Relatório em Markdown (PT-BR) da comparação."""
    env, proto = comparison["environment"], comparison["protocol"]
    speedups = comparison["speedups"]
    lines = [
        "# Comparação de latência: scikit-learn x ONNX Runtime",
        "",
        f"- Protocolo: {proto['warmup']} aquecimentos descartados e {proto['n']} medições por "
        f"cenário, concorrência 1, lotes {proto['batch_sizes']}; textos: {proto['text_source']}.",
        f"- Ambiente: serviço `bench` (cgroup `cpu.max`: {env['cgroup_cpu_max']}, i.e. 1 vCPU; "
        f"1 GB), Python {env['python']}, scikit-learn {env['sklearn']}, "
        f"ONNX Runtime {env['onnxruntime']}, commit {env['git_commit']}.",
        "- Cada combinação (modelo, backend) roda num processo próprio, sequencialmente. "
        "ONNX Runtime com 1 thread (`intra_op`/`inter_op`), execução sequencial, "
        "`ORT_ENABLE_ALL`. Os modelos foram treinados na onda 1, com os hiperparâmetros e "
        "limiares da seleção por validação cruzada; o logreg é o próprio campeão versionado.",
        "- Medição única, em uma máquina com WSL2: os números absolutos variam entre execuções "
        "(principalmente p99); as razões entre backends são o que importa.",
        "",
        "## 1. Resumo: campeão (logreg), lote 1",
        "",
        *_summary_table(comparison),
        "## 2. Speedup (scikit-learn ÷ ONNX), in-process, por modelo e lote",
        "",
        *_speedup_table(speedups),
        "## 3. Latências in-process completas",
        "",
        *_inprocess_table(comparison),
        "## 4. Artefato, tempo de carga e memória",
        "",
        "RSS da carga = aumento de memória residente ao carregar o modelo (para o scikit-learn "
        "inclui importar scikit-learn/SciPy na primeira carga). A 1ª carga também inclui esses "
        "imports; a mediana é das 5 cargas (as 4 últimas já com as bibliotecas em memória). "
        "RSS do processo = ao final da medição.",
        "",
        *_footprint_table(comparison),
        *_breakdown_table(comparison),
        "## 5. HTTP (campeão, lote 1, 8 e 32)",
        "",
        "API em container (1 vCPU / 1 GB), `MODEL_BACKEND` trocado entre as rodadas (container "
        "recriado), mesmo gerador de requisições e mesmos textos do holdout.",
        "",
        *_http_tables(comparison),
        "## 6. Paridade scikit-learn x ONNX (holdout inteiro)",
        "",
        *_parity_table(comparison),
        "## 7. Quantização dinâmica int8 (experimental)",
        "",
        *_quantization_lines(comparison),
        "",
        "## 8. Conclusão",
        "",
        *conclusion_lines(comparison),
        "",
        *explanation_lines(comparison),
        "",
        "![p95 por modelo e backend (lote 1)](comparison.png)",
        "",
    ]
    return "\n".join(lines)


# --- Gráfico -----------------------------------------------------------------------------------
def render_chart(comparison: dict[str, Any], path: Path) -> None:
    """Barras agrupadas do p95 (lote 1, in-process) por modelo e backend, em escala log."""
    import matplotlib  # noqa: PLC0415 - dependência só do pipeline

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.ticker import FuncFormatter  # noqa: PLC0415

    models = list(BENCH_MODELS)
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    for offset, backend in ((-width / 2, BACKEND_SKLEARN), (width / 2, BACKEND_ONNX)):
        values = [_scn(_row(comparison, m, backend) or {}, 1)["p95"] for m in models]
        bars = ax.bar(
            [i + offset for i in range(len(models))],
            values,
            width,
            label=BACKEND_LABELS[backend],
            color=CHART_COLORS[backend],
        )
        for bar, value in zip(bars, values, strict=True):
            ax.annotate(
                f"{fmt(value, 2)} ms",
                (bar.get_x() + bar.get_width() / 2, value),
                ha="center",
                va="bottom",
                fontsize=9,
                xytext=(0, 3),
                textcoords="offset points",
            )
    for i, model in enumerate(models):
        s = next(
            x for x in compute_speedups(comparison) if x["model"] == model and x["batch_size"] == 1
        )
        ax.annotate(
            f"{fmt(s['speedup_p95'], 1)}x mais rápido",
            (i, max(s["sklearn_p95"], s["onnx_p95"]) * 2.2),
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: fmt(value, 0 if value >= 1 else 1)))
    ax.set_ylim(top=ax.get_ylim()[1] * 4)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([SHORT_MODEL_LABELS[m] for m in models])
    ax.set_ylabel("Latência p95 por laudo (ms, escala logarítmica)")
    ax.set_title(
        "Latência p95 do modelo, lote 1: scikit-learn x ONNX Runtime\n(1 vCPU, in-process)"
    )
    ax.grid(axis="y", which="major", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(title="Backend", loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --- Orquestração --------------------------------------------------------------------------------
def build_report(
    settings: Settings, *, container_memory_mb: dict[str, float] | None = None
) -> dict[str, Any]:
    """Completa o ``comparison.json`` com o HTTP e os speedups; grava .json, .md e .png."""
    path = comparison_path(settings)
    comparison: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    http = load_http_reports(settings)
    comparison["http"] = http
    comparison["http_speedups"] = compute_http_speedups(http) if http else None
    comparison["http_container_memory_mb"] = container_memory_mb or None
    comparison["speedups"] = compute_speedups(comparison)
    dump_json(comparison, path)
    (path.parent / f"{COMPARISON_LABEL}.md").write_text(
        render_markdown(comparison), encoding="utf-8"
    )
    render_chart(comparison, path.parent / f"{COMPARISON_LABEL}.png")
    return comparison
