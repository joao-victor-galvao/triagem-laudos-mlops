"""Validação estrutural da DAG ``triage_training`` (sem executar tarefas).

Só roda onde o Airflow está instalado (job ``dag-check`` do CI ou a imagem do Airflow); na suíte
principal, sem Airflow, o módulo inteiro é pulado e não afeta a cobertura.
"""

import os
from datetime import timedelta
from pathlib import Path

import pytest

pytest.importorskip("airflow", reason="Airflow não instalado: testes da DAG rodam no job dag-check")

os.environ.setdefault("AIRFLOW__CORE__LOAD_EXAMPLES", "false")

from airflow.dag_processing.dagbag import DagBag

DAGS_DIR = Path(__file__).resolve().parents[2] / "dags"
DAG_ID = "triage_training"
VENV_PYTHON = "/opt/triage-venv/bin/python"

EXPECTED_ORDER = {
    "ingest": {"validate_and_build"},
    "validate_and_build": {"split"},
    "split": {"train"},
    "train": {"evaluate"},
    "evaluate": {"export_onnx_and_check_parity"},
    "export_onnx_and_check_parity": {"quality_gate"},
    "quality_gate": {"branch_on_gate"},
    "branch_on_gate": {"promote", "skip_promotion"},
    "promote": {"reload_api"},
    "skip_promotion": set(),
    "reload_api": set(),
}


@pytest.fixture(scope="module")
def dagbag() -> DagBag:
    return DagBag(dag_folder=str(DAGS_DIR))


@pytest.fixture(scope="module")
def dag(dagbag: DagBag):
    return dagbag.dags[DAG_ID]


def test_dagbag_has_no_import_errors(dagbag: DagBag) -> None:
    assert dagbag.import_errors == {}
    assert DAG_ID in dagbag.dags


def test_task_set_matches_the_design(dag) -> None:
    assert set(dag.task_dict) == set(EXPECTED_ORDER)


def test_task_order(dag) -> None:
    # Tarefas que recebem o resultado do gate também dependem dele diretamente; por isso a
    # relação esperada é de inclusão (o fluxo é o desenhado, sem passos fora de ordem).
    for task_id, downstream in EXPECTED_ORDER.items():
        assert downstream <= dag.get_task(task_id).downstream_task_ids, task_id
    assert dag.get_task("reload_api").downstream_task_ids == set()
    for task_id in ("promote", "skip_promotion"):
        assert "branch_on_gate" in dag.get_task(task_id).upstream_task_ids
    assert dag.get_task("reload_api").upstream_task_ids == {"promote"}


def test_ml_tasks_run_in_the_isolated_venv(dag) -> None:
    external = {"ingest", "validate_and_build", "split", "train", "evaluate"}
    external |= {"export_onnx_and_check_parity", "quality_gate", "promote", "reload_api"}
    for task_id in external:
        task = dag.get_task(task_id)
        assert task.task_type == "_PythonExternalDecoratedOperator", task_id
        assert task.python == VENV_PYTHON, task_id


def test_params_and_defaults(dag) -> None:
    wave, noise = dag.params.get_param("wave"), dag.params.get_param("label_noise")
    assert wave.value is None
    assert noise.value == 0.0
    assert wave.schema["maximum"] == 3 and wave.schema["minimum"] == 1
    assert noise.schema["maximum"] == 0.5 and noise.schema["minimum"] == 0.0
    assert wave.description and noise.description


def test_params_reach_the_train_task(dag) -> None:
    kwargs = dag.get_task("train").op_kwargs
    assert kwargs == {"wave": "{{ params.wave }}", "label_noise": "{{ params.label_noise }}"}
    assert dag.render_template_as_native_obj is True


def test_schedule_and_flags(dag) -> None:
    assert dag.catchup is False
    assert dag.schedule == "@weekly"
    assert dag.max_active_runs == 1


def test_retries_only_on_io_tasks(dag) -> None:
    assert dag.get_task("ingest").retries >= 1
    assert dag.get_task("reload_api").retries >= 1
    assert dag.get_task("reload_api").retry_delay >= timedelta(seconds=1)
    assert dag.get_task("train").retries == 0


def test_documentation_and_tags(dag) -> None:
    assert dag.doc_md and "Quality gate" in dag.doc_md and "onda" in dag.doc_md
    assert "export_onnx_and_check_parity" in dag.doc_md and "paridade" in dag.doc_md
    assert {"triagem", "mlops"} <= set(dag.tags)
