import pytest
from scripts.telemetry.heartbeat import send_heartbeat

def test_heartbeat_payload_keys():
    res = send_heartbeat("gpuhive1", "10.8.100.15")
    assert res["node_id"] == "gpuhive1"
    assert res["status"] == "healthy"
