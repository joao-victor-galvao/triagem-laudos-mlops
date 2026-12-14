# Triagem de laudos com MLOps

Classificação de urgência de laudos de raio-X de tórax (normal / atenção / urgente) servida por API, com CI/CD, retreino orquestrado, monitoramento e otimização de latência.

Tech Challenge Fase 3, pós-graduação em Machine Learning Engineering (FIAP). Em construção.

## Como rodar (desenvolvimento)

Todo o desenvolvimento roda em Docker (não é preciso ter Python instalado):

```bash
docker compose --profile dev build dev
docker compose run --rm dev pytest
docker compose run --rm dev ruff check .
docker compose run --rm dev mypy src
```
