"""Placeholder entrypoint -- the real API entrypoint is app/api/main.py
(run via `uvicorn app.api.main:app`). This just confirms scaffolding/config
wiring works end to end.
"""

from app.config import get_settings


def main() -> None:
    settings = get_settings()
    print(f"scaffolding OK -- env={settings.env}")


if __name__ == "__main__":
    main()
