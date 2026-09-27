import pytest
def test_cluster_node_active_count():
    nodes = [{"id": "gpuhive1", "status": "online"}, {"id": "gpuhive2", "status": "online"}]
    active = [n for n in nodes if n["status"] == "online"]
    assert len(active) == 2
