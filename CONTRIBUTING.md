# Contributing

Thanks for helping. Issues and pull requests are welcome.

## Getting started

```bash
git clone https://github.com/Ajilv/video-verification.git
cd video-verification
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt -r requirements-vision.txt
python scripts/download_models.py
pytest
```

You also need `ffmpeg` on your `PATH` to run the service or the integration
test. The [user guide](docs/USER_GUIDE.md) explains running and calibrating.

## Making a change

1. Open an issue first for anything larger than a small fix, so we can agree
   on the approach.
2. Branch from `main` (`feature/...`, `fix/...`).
3. Add or update tests. Unit tests use synthetic data and need no models.
4. Run the checks CI runs:
   ```bash
   ruff check . && ruff format --check .
   mypy app/
   bandit -c pyproject.toml -r app
   pytest --cov=app --cov-fail-under=90
   ```
5. Open a pull request against `main` describing what changed and why.

## Ground rules

- **Privacy.** Never log or return face embeddings, transcripts, expected
  digits or media. Don't commit recordings or face photos, even of yourself.
- **Thresholds.** Changes to detection thresholds need evidence (recordings,
  measurements); record it in [docs/DESIGN.md](docs/DESIGN.md).
- **Licences.** New dependencies and models must allow commercial use. Add
  them to [docs/THIRD_PARTY_LICENSES.md](docs/THIRD_PARTY_LICENSES.md).
- **Settings.** New settings go in `app/config/settings.py` and `.env.example`.

## Reporting security issues

Please don't open a public issue for a way to fool the verification or a
vulnerability. Use GitHub's private vulnerability reporting (Security tab →
"Report a vulnerability") instead.

By contributing you agree that your contributions are licensed under the
[MIT License](LICENSE).
