# Changelog

## [Unreleased]

### Added
- `examples/fake_ollama.py`, a local stand-in server with made-up models for trying the CLI without Ollama.

## [0.1.9] - 2026-12-27

### Added
- Committed `uv.lock` for reproducible dev installs, Ruff/Mypy configuration, enforced `pytest-cov` (`>=80%`), and `pip-audit` scanning in CI.
- Structured `logging.getLogger("ollama_model_audit")` logging with `--verbose` and `LOG_LEVEL` support.
- `CONTRIBUTING.md`, `SECURITY.md`, and Dependabot configuration.
