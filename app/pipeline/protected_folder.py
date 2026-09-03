"""Hide/reveal primitives for Settings.protected_folder_path, orchestrated
by wake_watcher.py: hidden by default on every wake, revealed only when the
owner is recognized on that specific wake, re-hidden again by default on
the next one.

Uses macOS's `chflags hidden`/`nohidden` -- a Finder-visibility flag, NOT a
permission change. Deliberately NOT chmod (see lock_documents.py /
unlock_documents.py's history in this project): chmod 000 blocks actual
file access, which risks locking this project's own code away if it ever
lived inside the protected path (exactly what happened before -- see
README's "Project location" note), and throws real "you don't have
permission" errors at any app that touches the folder while locked.
chflags only affects visibility -- nothing is ever actually inaccessible,
so there's no circular-lock risk, and it's trivially reversible by hand
regardless of this project's state (`chflags nohidden <path>` in Terminal,
or Cmd+Shift+. in Finder to show all hidden items).
"""

import subprocess
from pathlib import Path


def hide_folder(path: Path) -> None:
    subprocess.run(["chflags", "hidden", str(path)], check=False)


def reveal_folder(path: Path) -> None:
    subprocess.run(["chflags", "nohidden", str(path)], check=False)
