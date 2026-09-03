from datetime import datetime, timezone

from app.pipeline.greeting import build_welcome_message, is_birthday_today


def test_is_birthday_today_matches_month_and_day_ignoring_year() -> None:
    today = datetime(2026, 6, 27, 9, 0)

    assert is_birthday_today("June 27, 2007", today) is True


def test_is_birthday_today_false_on_other_days() -> None:
    today = datetime(2026, 6, 26, 9, 0)

    assert is_birthday_today("June 27, 2007", today) is False


def test_is_birthday_today_false_when_missing() -> None:
    today = datetime(2026, 6, 27, 9, 0)

    assert is_birthday_today(None, today) is False


def test_is_birthday_today_false_on_unparseable_string() -> None:
    today = datetime(2026, 6, 27, 9, 0)

    assert is_birthday_today("not a date", today) is False


def test_build_welcome_message_plain_first_visit() -> None:
    today = datetime(2026, 1, 1, 9, 0)

    message = build_welcome_message("Yash", {"birthday": "June 27, 2007"}, last_seen=None, today=today)

    assert message == "Welcome, Yash."


def test_build_welcome_message_includes_last_seen() -> None:
    today = datetime(2026, 1, 1, 9, 0)
    last_seen = datetime(2025, 12, 31, 15, 42)

    message = build_welcome_message(
        "Yash", {"birthday": "June 27, 2007"}, last_seen=last_seen, today=today
    )

    assert message == "Welcome, Yash. Last seen at 3:42 PM."


def test_build_welcome_message_converts_utc_last_seen_to_local() -> None:
    # Regression test: AccessLog.created_at comes back from Postgres as a
    # UTC-aware datetime (timestamptz + func.now()). Formatting it directly
    # with strftime prints raw UTC, not local wall time -- that was the bug.
    today = datetime(2026, 1, 1, 9, 0)
    last_seen = datetime(2025, 12, 31, 20, 0, tzinfo=timezone.utc)

    message = build_welcome_message(
        "Yash", {"birthday": "June 27, 2007"}, last_seen=last_seen, today=today
    )

    expected_local = last_seen.astimezone().strftime("%-I:%M %p")
    assert message == f"Welcome, Yash. Last seen at {expected_local}."


def test_build_welcome_message_on_birthday() -> None:
    today = datetime(2026, 6, 27, 9, 0)

    message = build_welcome_message("Yash", {"birthday": "June 27, 2007"}, last_seen=None, today=today)

    assert message == "Happy birthday, Yash!"


def test_build_welcome_message_on_birthday_with_last_seen() -> None:
    today = datetime(2026, 6, 27, 9, 0)
    last_seen = datetime(2025, 6, 27, 8, 5)

    message = build_welcome_message(
        "Yash", {"birthday": "June 27, 2007"}, last_seen=last_seen, today=today
    )

    assert message == "Happy birthday, Yash! Last seen at 8:05 AM."
