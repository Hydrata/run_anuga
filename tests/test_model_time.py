"""The evolve log shows model time (model_start + t), not 1970 + t (issue #4)."""

import pytest

from run_anuga.model_time import model_datetime_iso


@pytest.mark.parametrize("model_start, t, expected", [
    ("2024-01-01T00:00:00Z", 0.0, "2024-01-01T00:00:00+00:00"),
    ("2024-01-01T00:00:00Z", 3600, "2024-01-01T01:00:00+00:00"),
    ("2024-01-01T00:00:00", 90.5, "2024-01-01T00:01:30.500000+00:00"),
    ("2024-01-01T05:00:00+05:00", 0, "2024-01-01T00:00:00+00:00"),
    (None, 0, "1970-01-01T00:00:00+00:00"),
    ("", 60, "1970-01-01T00:01:00+00:00"),
])
def test_model_datetime_iso(model_start, t, expected):
    assert model_datetime_iso(model_start, t) == expected
