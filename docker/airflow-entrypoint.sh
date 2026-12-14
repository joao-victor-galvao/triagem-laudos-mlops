#!/usr/bin/env bash
# Entrypoint do Airflow do projeto: grava o arquivo de senhas do simple auth manager a partir de
# AIRFLOW_ADMIN_PASSWORD (usuário "admin") e delega ao /entrypoint oficial da imagem.
set -euo pipefail

if [[ -n "${AIRFLOW_ADMIN_PASSWORD:-}" && -n "${AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_PASSWORDS_FILE:-}" ]]; then
  python -c 'import json, os; print(json.dumps({"admin": os.environ["AIRFLOW_ADMIN_PASSWORD"]}))' \
    > "${AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_PASSWORDS_FILE}"
fi

exec /entrypoint "$@"
