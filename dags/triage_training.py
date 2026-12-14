"""DAG de retreino por ondas com quality gate (Airflow 3, TaskFlow API).

Este arquivo roda no ambiente do Airflow, que NÃO tem as dependências do projeto. Cada tarefa de
ML usa ``@task.external_python`` para executar no venv isolado ``/opt/triage-venv`` (pandas,
scikit-learn...), e só chama os passos de ``triage.orchestration.steps``: nenhuma regra de negócio
mora na DAG. Por isso os imports ficam dentro das funções (o corpo roda no outro Python).
"""

from datetime import UTC, datetime, timedelta

from airflow.sdk import Param, dag, task

VENV_PYTHON = "/opt/triage-venv/bin/python"
"""Python do venv do projeto (ver docker/airflow.Dockerfile)."""
VENV_TASK = {"python": VENV_PYTHON, "expect_airflow": False, "expect_pendulum": False}
"""Opções do @task.external_python: o venv do projeto não tem Airflow nem pendulum (isolamento),
então o operador não deve esperar o contexto do Airflow lá dentro."""

DOC_MD = """
### Retreino por ondas com quality gate

Simula a chegada de dados novos: o conjunto de avaliação (**holdout**, 20%, agrupado por texto)
é separado **uma única vez** e nunca entra no treino. O restante é liberado em **ondas
cumulativas**: onda 1 = 50%, onda 2 = 75% e onda 3 = 100% do treino. Todas as versões são
comparadas no mesmo holdout.

**Fluxo:** `ingest` → `validate_and_build` → `split` → `train` → `evaluate` →
`export_onnx_and_check_parity` → `quality_gate` → (`branch_on_gate`) → `promote` → `reload_api`
**ou** `skip_promotion`.

`export_onnx_and_check_parity` converte a versão para ONNX e mede a paridade com o scikit-learn no
holdout inteiro (concordância de classe e diferença de probabilidade); é uma tarefa só porque as
das duas etapas compartilham o mesmo modelo carregado.

**Parâmetros do disparo** (UI: *Trigger DAG*; CLI: `airflow dags trigger triage_training --conf`):

- `wave`: onda de treino (1 a 3). Vazio = próxima onda (1 + onda do campeão atual, no máximo 3).
- `label_noise`: fração (0 a 0,5) dos rótulos do treino da onda que é embaralhada. Existe **só
  para demonstração**: prova que o gate recusa um modelo pior. Nunca afeta o holdout.

**Quality gate** (todas as regras precisam passar; sem campeão, promove):

1. F2 da classe urgente do candidato >= a do campeão (empate promove);
2. taxa de urgente classificado como normal do candidato <= a do campeão;
3. os dois foram medidos no mesmo holdout (mesmo `split_hash`; se o campeão não tiver o hash ou
   divergir, ele é reavaliado no holdout atual antes da comparação);
4. paridade ONNX: o candidato precisa ter ONNX válido, com concordância de classe >= 99,5% (após o
   limiar) e diferença máxima de probabilidade < 1e-4 em relação ao scikit-learn. Vale também
   para a primeira versão (sem campeão).

A decisão e os motivos ficam em `models/registry/<versão>/gate.json` e `reports/gate/<versão>.json`.
Se aprovado, a versão vira `models/champion` (com o `model.onnx`) e a API é recarregada via
`POST /admin/reload`.
"""

PARAMS = {
    "wave": Param(
        None,
        type=["null", "integer"],
        minimum=1,
        maximum=3,
        title="Onda de treino",
        description=(
            "Onda cumulativa de treino (1 a 3). Deixe vazio para usar a próxima onda: "
            "1 + onda do campeão atual (no máximo 3)."
        ),
    ),
    "label_noise": Param(
        0.0,
        type="number",
        minimum=0.0,
        maximum=0.5,
        title="Ruído de rótulos (demonstração)",
        description=(
            "Fração (0 a 0,5) dos rótulos do treino da onda que é embaralhada de forma "
            "determinística. Só para demonstrar que o quality gate recusa um modelo pior; "
            "nunca é aplicado ao holdout. Use 0 no retreino normal."
        ),
    ),
}

IO_RETRIES = 2
IO_RETRY_DELAY = timedelta(seconds=30)


@dag(
    dag_id="triage_training",
    description="Retreino por ondas com quality gate, promoção e recarga da API.",
    schedule="@weekly",
    # A 1ª execução agendada é o primeiro domingo após esta data (sem "recuperar" o passado).
    start_date=datetime(2026, 12, 14, tzinfo=UTC),
    catchup=False,
    is_paused_upon_creation=False,
    max_active_runs=1,
    render_template_as_native_obj=True,
    params=PARAMS,
    tags=["triagem", "mlops", "retreino"],
    doc_md=DOC_MD,
)
def triage_training():
    """Define as tarefas e a ordem do retreino."""

    @task.external_python(**VENV_TASK, retries=IO_RETRIES, retry_delay=IO_RETRY_DELAY)
    def ingest() -> dict:
        """Garante o arquivo bruto (baixa do Kaggle só se faltar) e registra o SHA-256."""
        from triage.orchestration import steps

        return steps.ingest(steps.init_run())

    @task.external_python(**VENV_TASK)
    def validate_and_build() -> dict:
        """Rotula, limpa e valida o dataset; grava data/processed/dataset.parquet."""
        from triage.orchestration import steps

        return steps.build_and_validate(steps.init_run())

    @task.external_python(**VENV_TASK)
    def split() -> dict:
        """Cria ou reutiliza o split: o holdout fica congelado."""
        from triage.orchestration import steps

        return steps.split(steps.init_run())

    @task.external_python(**VENV_TASK)
    def train(wave: int | None, label_noise: float) -> dict:
        """Treina os candidatos só com a onda e registra a versão (com ruído opcional)."""
        from triage.orchestration import steps

        settings = steps.init_run()
        return steps.train(
            settings, steps.resolve_wave(settings, wave), label_noise=float(label_noise)
        )

    @task.external_python(**VENV_TASK)
    def evaluate(trained: dict) -> dict:
        """Avalia a versão no holdout fixo e grava as métricas no metadata."""
        from triage.orchestration import steps

        return steps.evaluate(steps.init_run(), trained["version"])

    @task.external_python(**VENV_TASK)
    def export_onnx_and_check_parity(evaluated: dict) -> dict:
        """Exporta a versão para ONNX e mede a paridade com o scikit-learn no holdout."""
        from triage.orchestration import steps

        return steps.export_onnx(steps.init_run(), evaluated["version"])

    @task.external_python(**VENV_TASK)
    def quality_gate(exported: dict) -> dict:
        """Compara candidato e campeão (e exige a paridade ONNX); grava o gate.json."""
        from triage.orchestration import steps

        return steps.quality_gate(steps.init_run(), exported["version"])

    @task.branch
    def branch_on_gate(gate: dict) -> str:
        """Segue para a promoção só se o gate aprovou."""
        return "promote" if gate["promote"] else "skip_promotion"

    @task.external_python(**VENV_TASK)
    def promote(gate: dict) -> dict:
        """Copia a versão aprovada para models/champion."""
        from triage.orchestration import steps

        return steps.promote(steps.init_run(), gate["candidate"]["version"])

    @task.external_python(**VENV_TASK, retries=IO_RETRIES + 1, retry_delay=IO_RETRY_DELAY)
    def reload_api(promoted: dict) -> dict:
        """Pede à API que recarregue o campeão (POST /admin/reload)."""
        from triage.orchestration import steps

        settings = steps.init_run()
        token = settings.admin_token.get_secret_value() if settings.admin_token else ""
        if not token:
            msg = "ADMIN_TOKEN não está configurado; defina-o no .env para recarregar a API."
            raise RuntimeError(msg)
        return steps.reload_api(settings.api_url, token)

    @task
    def skip_promotion(gate: dict) -> None:
        """Mantém o campeão atual e registra por que o candidato foi recusado."""
        print("Promoção ignorada: o campeão atual é mantido.")
        for reason in gate["reasons"]:
            print(f" - {reason}")

    ingested = ingest()
    built = validate_and_build()
    splitted = split()
    trained = train(
        wave="{{ params.wave }}",
        label_noise="{{ params.label_noise }}",
    )
    evaluated = evaluate(trained)
    exported = export_onnx_and_check_parity(evaluated)
    gate = quality_gate(exported)
    branch = branch_on_gate(gate)

    ingested >> built >> splitted >> trained
    promoted = promote(gate)
    branch >> [promoted, skip_promotion(gate)]
    reload_api(promoted)


triage_training()
