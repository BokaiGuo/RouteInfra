import sqlite3
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_sglang_priority_kv_mechanisms import profile_coverage, queue_valid


def test_queue_check_requires_two_decoders_and_queued_competitor():
    row = {"running0": {"first_ns": 12, "last_ns": 94},
           "running1": {"first_ns": 15, "last_ns": 140},
           "queued": {"submitted_ns": 20, "first_ns": 95},
           "target": {"submitted_ns": 30}}
    assert queue_valid(row)
    assert not queue_valid(row | {"running1": {"first_ns": 35, "last_ns": 140}})
    assert not queue_valid(row | {"queued": {"submitted_ns": 20, "first_ns": 25}})


def test_profile_coverage_rejects_unobserved_request_window(tmp_path):
    path = tmp_path / "cuda.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript(
            "CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs INTEGER);"
            "INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (1000);"
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER);"
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (35,50),(95,120);"
        )
    assert profile_coverage(path, {"hot": {"start_unix_ns": 1030, "end_unix_ns": 1080}}) == {"hot": 1}
    with pytest.raises(ValueError, match="activity missing"):
        profile_coverage(path, {"hot": {"start_unix_ns": 1090, "end_unix_ns": 1100}})
