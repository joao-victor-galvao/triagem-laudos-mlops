# Imagem da aplicação. Estágios:
#   base    : Python 3.12 + Poetry + dependências de runtime e do pipeline (sem o projeto).
#   dev     : base + grupo dev (pytest, ruff, mypy...). O código entra por bind mount.
#   builder : instala só o grupo `main` (serviço) num venv em /opt/venv. Não vai para a imagem final.
#   api     : python:slim + venv + código + modelo campeão, usuário não-root, sem Poetry
#             (imagem de produção da API; sem pandas, pyarrow, kaggle nem ferramentas de build).

FROM python:3.12-slim AS base

ARG POETRY_VERSION=2.5.3

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    POETRY_VIRTUALENVS_CREATE=false \
    POETRY_NO_INTERACTION=1

RUN pip install "poetry==${POETRY_VERSION}"

WORKDIR /app

COPY pyproject.toml poetry.lock ./
RUN poetry install --only main,pipeline --no-root

FROM base AS dev

# Pacote `triage` visível sem instalação: o código é montado em /app via bind mount.
ENV PYTHONPATH=/app/src \
    HOME=/home/dev

RUN poetry install --only main,pipeline,dev --no-root \
    && useradd --create-home --uid 1000 dev \
    && chown -R dev:dev /app /home/dev

USER dev

CMD ["bash"]

FROM python:3.12-slim AS builder

ARG POETRY_VERSION=2.5.3

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    POETRY_VIRTUALENVS_CREATE=false \
    POETRY_NO_INTERACTION=1

# Poetry fica no Python do sistema deste estágio; as dependências vão para /opt/venv.
RUN pip install "poetry==${POETRY_VERSION}" && python -m venv /opt/venv

WORKDIR /app
COPY pyproject.toml poetry.lock ./
RUN VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH poetry install --only main --no-root \
    && find /opt/venv -type d -name tests -prune -exec rm -rf {} + \
    && find /opt/venv -type d -name __pycache__ -prune -exec rm -rf {} + \
    && pip --python /opt/venv/bin/python uninstall -y pip setuptools wheel 2>/dev/null || true

FROM python:3.12-slim AS api

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src \
    MODEL_BACKEND=sklearn

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY src/ ./src/
COPY models/champion/ ./models/champion/

RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=2)"]

CMD ["uvicorn", "triage.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--loop", "uvloop", "--http", "httptools"]
