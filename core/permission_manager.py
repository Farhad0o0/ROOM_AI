"""Compatibility shim.

The primary permission system is the `permissions` package
(`permissions.permission_manager`). This module re-exports it so that
existing imports keep working.
"""

from permissions.permission_manager import PermissionManager, AgentPermission
from permissions.action_types import Action, PermissionLevel, ALL_ACTIONS

__all__ = [
    "PermissionManager",
    "AgentPermission",
    "Action",
    "PermissionLevel",
    "ALL_ACTIONS",
]
