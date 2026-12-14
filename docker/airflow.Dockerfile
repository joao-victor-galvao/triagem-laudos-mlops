# Imagem do Airflow com as dependências do projeto ISOLADAS em um venv próprio.
#
# Por que dois ambientes? O Airflow traz centenas de dependências fixadas (constraints) que
# conflitam com as do pipeline (pandas 3, pyarrow, scikit-learn 1.10...). Em vez de forçar uma
# convivência, o Airflow fica no ambiente dele e as tarefas rodam em /opt/triage-venv via
# @task.external_python. O código do projeto NÃO é copiado: o repositório entra por bind mount em
# /opt/airflow/project e um arquivo .pth no venv aponta para /opt/airflow/project/src.
#
#   requirements : exporta do poetry.lock os grupos `main` e `pipeline` (com hashes).
#   final        : apache/airflow oficial + venv do projeto instalado a partir do export.

ARG AIRFLOW_VERSION=3.4.1

FROM python:3.12-slim AS requirements

ARG POETRY_VERSION=2.5.3

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

RUN pip install "poetry==${POETRY_VERSION}" poetry-plugin-export

WORKDIR /build
COPY pyproject.toml poetry.lock ./
RUN poetry export --only main,pipeline --no-interaction -o requirements.txt

FROM apache/airflow:${AIRFLOW_VERSION}-python3.12

ENV PYTHONDONTWRITEBYTECODE=1 \
    TRIAGE_VENV=/opt/triage-venv

USER root
COPY docker/airflow-entrypoint.sh /triage-entrypoint.sh
RUN chmod 0755 /triage-entrypoint.sh \
    && mkdir -p "${TRIAGE_VENV}" /opt/airflow/project \
    && chown airflow:0 "${TRIAGE_VENV}" /opt/airflow/project

USER airflow
RUN --mount=type=bind,from=requirements,source=/build,target=/build \
    python -m venv "${TRIAGE_VENV}" \
    && "${TRIAGE_VENV}/bin/pip" install --no-cache-dir --require-hashes -r /build/requirements.txt \
    && echo "/opt/airflow/project/src" > "$("${TRIAGE_VENV}/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/triage-project.pth"

ENTRYPOINT ["/usr/bin/dumb-init", "--", "/triage-entrypoint.sh"]
CMD []
