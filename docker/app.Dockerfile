# Imagem da aplicação. Estágios:
#   base : Python 3.12 + Poetry + dependências de runtime (sem o projeto).
#   dev  : base + grupo dev (pytest, ruff, mypy...). O código entra por bind mount.
# O estágio `api` (imagem de produção da API) será adicionado na Etapa 1.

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
RUN poetry install --only main --no-root

FROM base AS dev

# Pacote `triage` visível sem instalação: o código é montado em /app via bind mount.
ENV PYTHONPATH=/app/src \
    HOME=/home/dev

RUN poetry install --only main,dev --no-root \
    && useradd --create-home --uid 1000 dev \
    && chown -R dev:dev /app /home/dev

USER dev

CMD ["bash"]
