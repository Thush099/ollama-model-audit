# Contributing

```bash
uv sync --extra dev
uv run ruff check .
uv run mypy ollama_model_audit
uv run pytest --cov=ollama_model_audit --cov-report=term-missing --cov-fail-under=80
```
