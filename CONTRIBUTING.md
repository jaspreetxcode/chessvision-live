# Contributing to ChessVision Live

Thank you for your interest in improving ChessVision Live!

## Local Development Setup

1. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install runtime and development dependencies:
   ```bash
   pip install -r requirements-dev.txt
   ```
3. Run the test suite:
   ```bash
   pytest -v
   ```
4. Check formatting and lint rules:
   ```bash
   ruff check .
   ruff format --check .
   ```

## Guidelines

- Keep pull requests focused and include tests for new vision, analyzer, puzzle, or API behavior.
- Avoid committing local databases (`data/`), virtual environments (`.venv/`), SSL certificates (`*.pem`), or environment files (`.env`).
- Follow the formatting rules configured in `pyproject.toml`.
