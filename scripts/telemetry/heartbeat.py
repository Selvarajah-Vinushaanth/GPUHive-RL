"""Periodic node heartbeat transmitter for GPUHive cluster."""
import time

def send_heartbeat(node_id: str, ip: str) -> dict:
    return {"node_id": node_id, "ip": ip, "timestamp": time.time(), "status": "healthy"}
