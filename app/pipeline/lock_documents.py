"""Re-locks ~/Documents (chmod 000) -- no face check needed to close it
back up, only to open it (see unlock_documents.py).

Recovery if anything ever goes wrong: you own ~/Documents, so you can
always run `chmod 755 ~/Documents` yourself in Terminal regardless of its
current permission bits -- file ownership overrides the mode for chmod.

Run: python -m app.pipeline.lock_documents
"""

from pathlib import Path

LOCKED_MODE = 0o000
DOCUMENTS_PATH = Path.home() / "Documents"


def main() -> None:
    DOCUMENTS_PATH.chmod(LOCKED_MODE)
    print(f"Locked {DOCUMENTS_PATH}")


if __name__ == "__main__":
    main()
