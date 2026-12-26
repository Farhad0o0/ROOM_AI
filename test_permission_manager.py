"""Tests for the primary permission system (permissions package)."""

import json

from permissions import PermissionManager, PermissionLevel
from permissions.action_types import (
    FILE_READ,
    FILE_WRITE,
    FILE_DELETE,
    APP_LAUNCH,
    SYSTEM_SHUTDOWN,
)
from permissions.audit_log import AuditLog


def make_pm(tmp_path):
    pm = PermissionManager()
    # Redirect the audit log to a temp dir so tests don't write files.
    pm._audit = AuditLog(log_dir=str(tmp_path))
    return pm


def test_register_agent_and_level_check(tmp_path):
    pm = make_pm(tmp_path)
    pm.register_agent("file_agent", max_level=PermissionLevel.MEDIUM)

    assert pm.check_permission("file_agent", FILE_READ) is True
    # file_agent is MEDIUM, file.delete is HIGH -> denied by level
    assert pm.check_permission("file_agent", FILE_DELETE) is False


def test_high_level_agent_can_delete(monkeypatch, tmp_path):
    monkeypatch.setattr("builtins.input", lambda *a, **k: "y")
    pm = make_pm(tmp_path)
    pm.register_agent("voice_agent", max_level=PermissionLevel.HIGH)
    # FILE_DELETE requires confirmation -> prompt with "y"
    assert pm.check_permission("voice_agent", FILE_DELETE) is True


def test_shutdown_requires_critical(tmp_path):
    pm = make_pm(tmp_path)
    pm.register_agent("voice_agent", max_level=PermissionLevel.HIGH)
    assert pm.check_permission("voice_agent", SYSTEM_SHUTDOWN) is False


def test_kill_switch(tmp_path):
    pm = make_pm(tmp_path)
    pm.register_agent("agent", max_level=PermissionLevel.HIGH)
    pm.activate_kill_switch()
    assert pm.check_permission("agent", FILE_READ) is False
    assert pm.is_killed is True
    pm.deactivate_kill_switch()
    assert pm.is_killed is False
    assert pm.check_permission("agent", FILE_READ) is True


def test_allowed_actions(tmp_path):
    pm = make_pm(tmp_path)
    pm.register_agent("agent", max_level=PermissionLevel.HIGH, allowed_actions={FILE_READ.name})
    assert pm.check_permission("agent", FILE_READ) is True
    assert pm.check_permission("agent", FILE_WRITE) is False


def test_denied_actions(tmp_path):
    pm = make_pm(tmp_path)
    pm.register_agent("agent", max_level=PermissionLevel.HIGH, denied_actions={FILE_READ.name})
    assert pm.check_permission("agent", FILE_READ) is False


def test_unregistered_agent(tmp_path):
    pm = make_pm(tmp_path)
    assert pm.check_permission("ghost", FILE_READ) is False


def test_confirmation_flow_approved(monkeypatch, tmp_path):
    import builtins

    monkeypatch.setattr("builtins.input", lambda *a, **k: "y")
    pm = make_pm(tmp_path)
    pm.register_agent("agent", max_level=PermissionLevel.HIGH)
    assert pm.check_permission("agent", FILE_DELETE) is True
    assert pm.get_status()["pending_confirmations"] == 0


def test_confirmation_flow_rejected(monkeypatch, tmp_path):
    import builtins

    monkeypatch.setattr("builtins.input", lambda *a, **k: "n")
    pm = make_pm(tmp_path)
    pm.register_agent("agent", max_level=PermissionLevel.HIGH)
    assert pm.check_permission("agent", FILE_DELETE) is False


def test_audit_log_records_grant(tmp_path):
    pm = make_pm(tmp_path)
    pm.register_agent("agent", max_level=PermissionLevel.HIGH)
    assert pm.check_permission("agent", FILE_READ) is True
    # AuditLog names the file audit_<date>.jsonl
    files = list(tmp_path.glob("audit_*.jsonl"))
    assert len(files) == 1
    line = json.loads(files[0].read_text(encoding="utf-8").strip())
    assert line["granted"] is True
    assert line["action"] == FILE_READ.name
