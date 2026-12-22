"""Wall-clock labels for simulation time."""

from datetime import timedelta


def model_datetime_iso(model_start, t_seconds) -> str:
    """ISO-8601 UTC timestamp of simulation time ``t_seconds`` after ``model_start``.

    ``model_start`` is the scenario's ``model_start`` (any string pandas can parse;
    naive values are taken as UTC). ``None`` or empty falls back to the 1970 epoch.
    """
    import pandas as pd

    start = pd.Timestamp(model_start or "1970-01-01")
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    return (start + timedelta(seconds=float(t_seconds))).isoformat()
