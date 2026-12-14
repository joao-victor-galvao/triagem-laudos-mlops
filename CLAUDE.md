# CLAUDE.md

As convenções deste projeto ficam em **[AGENTS.md](AGENTS.md)**; arquivo único, lido também por
Codex, Cursor e Copilot. Mantido em um só lugar para não haver duas versões divergindo.

@AGENTS.md

---

## Lembretes rápidos

- Documentação em **PT-BR acentuado**, código em **inglês**.
- O caminho do projeto tem **espaços**; sempre entre aspas no shell.
- **Tudo roda via Docker**: `docker compose run --rm dev <comando>`; não há Python no host.
- **Nunca** ajuste hiperparâmetros ou threshold olhando o conjunto de avaliação fixo.
- `ruff check .`, `ruff format --check .`, `mypy src` e `pytest` precisam passar antes de concluir.
