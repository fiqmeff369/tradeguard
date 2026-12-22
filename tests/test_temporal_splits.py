import pytest

from tradeguard.leakage import validate_temporal_splits


def test_temporal_splits_accept_chronological_ranges_and_purge():
    report = validate_temporal_splits({
        "temporal_splits": {
            "train": {"start": "2024-01-01", "end": "2025-01-01"},
            "validation": {"start": "2025-01-01T01:30:00Z", "end": "2025-07-01"},
            "test": {"start": "2025-07-01T01:30:00Z", "end": "2026-01-01"},
            "purge_minutes": 90,
        }
    })
    assert report["status"] == "PASS"


def test_temporal_splits_detect_overlap():
    report = validate_temporal_splits({
        "temporal_splits": {
            "train": {"start": "2024-01-01", "end": "2025-02-01"},
            "validation": {"start": "2025-01-01", "end": "2025-07-01"},
            "test": {"start": "2025-07-01", "end": "2026-01-01"},
        }
    })
    assert report["status"] == "FAIL"
    assert any("overlap" in error for error in report["details"]["errors"])


@pytest.mark.parametrize("purge", [float("inf"), float("nan"), -1])
def test_temporal_splits_reject_invalid_purge(purge):
    report = validate_temporal_splits({
        "temporal_splits": {
            "train": {"start": "2024-01-01", "end": "2025-01-01"},
            "validation": {"start": "2025-01-02", "end": "2025-07-01"},
            "test": {"start": "2025-07-02", "end": "2026-01-01"},
            "purge_minutes": purge,
        }
    })
    assert report["status"] == "FAIL"


def test_missing_temporal_metadata_is_not_run():
    assert validate_temporal_splits({})["status"] == "NOT RUN"
