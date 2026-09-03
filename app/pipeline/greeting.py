"""Builds the spoken/displayed welcome message for a recognized owner --
pure functions (no DB/clock I/O inside), so they're unit-testable without
mocking a session or freezing real time.
"""

from datetime import datetime
from typing import Any

from dateutil import parser as dateutil_parser


def is_birthday_today(birthday: str | None, today: datetime) -> bool:
    if not birthday:
        return False
    try:
        parsed = dateutil_parser.parse(birthday, fuzzy=True)
    except (ValueError, OverflowError):
        return False
    return (parsed.month, parsed.day) == (today.month, today.day)


def build_welcome_message(
    name: str, profile: dict[str, Any], last_seen: datetime | None, today: datetime
) -> str:
    if is_birthday_today(profile.get("birthday"), today):
        message = f"Happy birthday, {name}!"
    else:
        message = f"Welcome, {name}."

    if last_seen is not None:
        # last_seen comes from Postgres as a UTC-aware timestamp; astimezone()
        # with no args converts aware datetimes to local wall time, and is a
        # no-op (attaches local tzinfo) on the naive datetimes tests pass in.
        local_last_seen = last_seen.astimezone()
        message += f" Last seen at {local_last_seen.strftime('%-I:%M %p')}."

    return message
