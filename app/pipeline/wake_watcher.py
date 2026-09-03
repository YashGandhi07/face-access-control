"""Lightweight wake watcher: registers for macOS's real wake notification
(NSWorkspaceDidWakeNotification, via pyobjc) and runs a single owner-welcome
check (app/pipeline/welcome_once.py) each time the Mac actually wakes --
not on a timer, not a continuously-scanning camera loop. Also runs one
check immediately at startup, covering the login case (this process itself
starts once per login via the LaunchAgent).

If Settings.protected_folder_path is set, that same wake check also gates
that folder's Finder visibility (app/pipeline/protected_folder.py): hidden
by default the instant the Mac wakes, revealed only if that specific wake's
check recognizes the owner, hidden again by default on the next wake. Off
(no-op) if the setting is unset -- the existing welcome-only behavior is
unaffected either way, since the check itself always runs regardless.

Uses the real macOS wake-notification API, not a heuristic (the earlier
approach watched for camera read failures as a proxy for sleep/wake, which
also fired on unrelated transient camera hiccups -- this doesn't have that
problem, since it's driven by the actual OS event, not camera behavior).

Between wake events this process does nothing but wait on the run loop --
no camera held open, no inference running.

Run: python -m app.pipeline.wake_watcher
"""

from pathlib import Path

import structlog
from AppKit import NSWorkspace, NSWorkspaceDidWakeNotification
from Foundation import NSObject
from PyObjCTools import AppHelper

from app.config import get_settings
from app.pipeline.protected_folder import hide_folder, reveal_folder
from app.pipeline.welcome_once import run_welcome_check

logger = structlog.get_logger()


def _run_wake_check() -> None:
    settings = get_settings()
    protected_path: Path | None = None
    if settings.protected_folder_path:
        protected_path = Path(settings.protected_folder_path).expanduser()
        if protected_path.exists():
            hide_folder(protected_path)
        else:
            logger.warning("protected_folder_missing", path=str(protected_path))
            protected_path = None

    granted = run_welcome_check()

    if protected_path is not None:
        if granted:
            reveal_folder(protected_path)
            logger.info("protected_folder_revealed", path=str(protected_path))
        else:
            logger.info("protected_folder_stayed_hidden", path=str(protected_path))


class _WakeObserver(NSObject):
    def onWake_(self, notification: object) -> None:
        logger.info("wake_detected")
        _run_wake_check()


def main() -> None:
    # Must stay referenced -- NSObject subclasses can be garbage collected
    # out from under the notification center otherwise.
    observer = _WakeObserver.alloc().init()
    NSWorkspace.sharedWorkspace().notificationCenter().addObserver_selector_name_object_(
        observer, "onWake:", NSWorkspaceDidWakeNotification, None
    )
    logger.info("wake_watcher_started")
    _run_wake_check()  # covers the login case, since this process itself just started
    AppHelper.runConsoleEventLoop()


if __name__ == "__main__":
    main()
