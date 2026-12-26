"""Tests for the SystemAgent (core.system_agent).

psutil interactions are monkeypatched; no real hardware info is required.
"""

import time

import core.system_agent as sa


def test_execute_unknown_task():
    agent = sa.SystemAgent()
    assert agent.execute("bogus") == {"error": "Unknown system task"}


def test_system_info(monkeypatch):
    monkeypatch.setattr(sa.psutil, "boot_time", lambda: time.time() - 100)
    agent = sa.SystemAgent()
    info = agent.execute("system_info")
    assert "os" in info
    assert "hostname" in info


def test_network_info(monkeypatch):
    monkeypatch.setattr(sa.socket, "gethostbyname", lambda host: "127.0.0.1")
    monkeypatch.setattr(sa.psutil, "net_if_addrs", lambda: {})
    agent = sa.SystemAgent()
    info = agent.execute("network_info")
    assert "ip_address" in info
    assert info["gateway"] == "N/A"


def test_hardware_info(monkeypatch):
    class FakeVM:
        total = 8 * 1024 ** 3
        available = 4 * 1024 ** 3

    class FakeDisk:
        total = 100 * 1024 ** 3
        free = 50 * 1024 ** 3

    monkeypatch.setattr(sa.psutil, "cpu_count", lambda logical: 4)
    monkeypatch.setattr(sa.psutil, "virtual_memory", lambda: FakeVM())
    monkeypatch.setattr(sa.psutil, "disk_usage", lambda drive: FakeDisk())
    monkeypatch.setattr(sa.psutil, "sensors_battery", lambda: None)

    agent = sa.SystemAgent()
    info = agent.execute("hardware_info")
    assert "cpu_cores" in info
    assert info["memory"]["total"] >= 4
