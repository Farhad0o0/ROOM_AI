"""
Permission Manager - هسته امنیتی ROOM_AI

مسئولیت‌ها:
- بررسی مجوز هر Action قبل از اجرا
- تأیید کاربر برای عملیات حساس
- Kill Switch فوری
- محدودسازی دسترسی ایجنت‌ها
- ثبت وقایع (Audit Log)
"""

import time
import threading
import logging
from dataclasses import dataclass, field
from typing import Optional

from .action_types import Action, PermissionLevel, ALL_ACTIONS
from .audit_log import AuditLog

logger = logging.getLogger(__name__)


@dataclass
class AgentPermission:
    """سطح دسترسی یک ایجنت"""
    agent_name: str
    max_level: PermissionLevel = PermissionLevel.MEDIUM
    allowed_actions: set = field(default_factory=set)  # خالی = همه مجاز
    denied_actions: set = field(default_factory=set)


class PermissionManager:
    """
    مدیریت مرکزی دسترسی‌ها

    قوانین:
    1. هر ایجنت یک سقف دسترسی (max_level) دارد
    2. Actionهایی که requires_confirmation=True باید تأیید شوند
    3. Kill Switch تمام عملیات را متوقف می‌کند
    4. تمام عملیات HIGH و CRITICAL در Audit Log ثبت می‌شوند
    """

    def __init__(self, auto_approve_timeout: float = 30.0):
        self.auto_approve_timeout = auto_approve_timeout

        # دسترسی ایجنت‌ها
        self._agent_permissions: dict = {}

        # Kill Switch
        self._killed = False
        self._kill_lock = threading.Lock()

        # صف تأیید (برای Actionهایی که نیاز به تأیید دارند)
        self._pending_confirmations: dict = {}
        self._confirmation_lock = threading.Lock()

        # Audit Log
        self._audit = AuditLog()

        # قفل عمومی
        self._lock = threading.RLock()

        logger.info("PermissionManager initialized")

    # ─────────────────────────────────────────
    # ثبت ایجنت
    # ─────────────────────────────────────────

    def register_agent(
        self,
        agent_name: str,
        max_level: PermissionLevel = PermissionLevel.MEDIUM,
        allowed_actions=None,
        denied_actions=None,
    ) -> bool:
        with self._lock:
            self._agent_permissions[agent_name] = AgentPermission(
                agent_name=agent_name,
                max_level=max_level,
                allowed_actions=allowed_actions or set(),
                denied_actions=denied_actions or set(),
            )
            logger.info(
                f"Registered agent: {agent_name} "
                f"(max_level={max_level.name})"
            )
            return True

    def set_agent_level(self, agent_name: str, max_level: PermissionLevel):
        with self._lock:
            if agent_name in self._agent_permissions:
                self._agent_permissions[agent_name].max_level = max_level
                logger.info(f"Updated {agent_name} max_level to {max_level.name}")

    # ─────────────────────────────────────────
    # بررسی مجوز (هسته اصلی)
    # ─────────────────────────────────────────

    def check_permission(
        self,
        agent_name: str,
        action: Action,
        details: Optional[dict] = None,
    ) -> bool:
        """بررسی آیا ایجنت مجوز انجام Action را دارد"""
        if self._killed:
            self._audit.log_event(
                agent_name=agent_name,
                action_name=action.name,
                permission_level=action.level.value,
                granted=False,
                details={"reason": "kill_switch_active", **(details or {})},
            )
            return False

        with self._lock:
            if agent_name not in self._agent_permissions:
                logger.error(f"Agent '{agent_name}' not registered")
                return False

            perm = self._agent_permissions[agent_name]

        if action.name in perm.denied_actions:
            self._audit.log_event(
                agent_name=agent_name,
                action_name=action.name,
                permission_level=action.level.value,
                granted=False,
                details={"reason": "action_denied", **(details or {})},
            )
            return False

        if perm.allowed_actions and action.name not in perm.allowed_actions:
            self._audit.log_event(
                agent_name=agent_name,
                action_name=action.name,
                permission_level=action.level.value,
                granted=False,
                details={"reason": "action_not_in_allowed_list", **(details or {})},
            )
            return False

        if action.level > perm.max_level:
            self._audit.log_event(
                agent_name=agent_name,
                action_name=action.name,
                permission_level=action.level.value,
                granted=False,
                details={
                    "reason": "insufficient_level",
                    "required": action.level.name,
                    "agent_max": perm.max_level.name,
                    **(details or {}),
                },
            )
            return False

        if action.requires_confirmation:
            return self._request_confirmation(agent_name, action, details)

        # مجاز - ثبت در Audit Log
        self._audit.log_event(
            agent_name=agent_name,
            action_name=action.name,
            permission_level=action.level.value,
            granted=True,
            details=details,
        )
        return True

    # ─────────────────────────────────────────
    # تأیید کاربر
    # ─────────────────────────────────────────

    def _request_confirmation(
        self,
        agent_name: str,
        action: Action,
        details: Optional[dict] = None,
    ) -> bool:
        """درخواست تأیید؛ درخواست در pending ذخیره می‌شود و از کاربر خواسته می‌شود."""
        confirmation_id = f"{agent_name}_{action.name}_{int(time.time() * 1000)}"

        with self._confirmation_lock:
            self._pending_confirmations[confirmation_id] = {
                "agent": agent_name,
                "action": action,
                "details": details,
                "requested_at": time.time(),
                "response": None,
            }

        logger.info(
            f"CONFIRMATION REQUIRED: {agent_name} wants to perform "
            f"'{action.name}' (level={action.level.name})"
        )

        approved = self._prompt_for_confirmation(confirmation_id)

        with self._confirmation_lock:
            self._pending_confirmations.pop(confirmation_id, None)

        self._audit.log_event(
            agent_name=agent_name,
            action_name=action.name,
            permission_level=action.level.value,
            granted=approved,
            details={"reason": "user_confirmation", "approved": approved, **(details or {})},
        )

        return approved

    def _prompt_for_confirmation(self, confirmation_id: str) -> bool:
        """پرسش تعیین‌کننده کاربر (y/n). در صورت EOF/KeyboardInterrupt => False."""
        while True:
            try:
                choice = input("\n[Confirm] This action requires explicit confirmation. Proceed? (y/n): ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                return False
            if choice in ("y", "n"):
                break
            print("Please enter y or n.")

        with self._confirmation_lock:
            if confirmation_id in self._pending_confirmations:
                self._pending_confirmations[confirmation_id]["response"] = choice == "y"
        return choice == "y"

    def _log_confirmation(self, entry: dict, granted: bool):
        action = entry["action"]
        self._audit.log_event(
            agent_name=entry["agent"],
            action_name=action.name,
            permission_level=action.level.value,
            granted=granted,
            details={"reason": "user_confirmation", "approved": granted, **(entry.get("details") or {})},
        )

    def approve_pending(self, confirmation_id: str) -> bool:
        """تأیید دستی یک درخواست معلق"""
        with self._confirmation_lock:
            entry = self._pending_confirmations.pop(confirmation_id, None)
        if entry is None:
            return False
        self._log_confirmation(entry, True)
        return True

    def reject_pending(self, confirmation_id: str) -> bool:
        """رد دستی یک درخواست معلق"""
        with self._confirmation_lock:
            entry = self._pending_confirmations.pop(confirmation_id, None)
        if entry is None:
            return False
        self._log_confirmation(entry, False)
        return True

    # ─────────────────────────────────────────
    # Kill Switch
    # ─────────────────────────────────────────

    def activate_kill_switch(self):
        """فعال‌سازی Kill Switch - تمام عملیات متوقف می‌شود"""
        with self._kill_lock:
            self._killed = True
            logger.critical("KILL SWITCH ACTIVATED - all operations halted")

    def deactivate_kill_switch(self):
        """غیرفعال‌سازی Kill Switch"""
        with self._kill_lock:
            self._killed = False
            logger.info("Kill switch deactivated")

    @property
    def is_killed(self) -> bool:
        return self._killed

    # ─────────────────────────────────────────
    # گزارش وضعیت
    # ─────────────────────────────────────────

    def get_status(self) -> dict:
        """گزارش وضعیت فعلی"""
        with self._lock:
            agents = {}
            for name, perm in self._agent_permissions.items():
                agents[name] = {
                    "max_level": perm.max_level.name,
                    "allowed_count": len(perm.allowed_actions),
                    "denied_count": len(perm.denied_actions),
                }

            return {
                "killed": self._killed,
                "registered_agents": len(self._agent_permissions),
                "agents": agents,
                "pending_confirmations": len(self._pending_confirmations),
            }

    def print_status(self):
        """چاپ وضعیت"""
        status = self.get_status()
        print(f"\n{'='*50}")
        print(f"Permission Manager Status")
        print(f"{'='*50}")
        print(f"Kill Switch: {'ACTIVE' if status['killed'] else 'OFF'}")
        print(f"Registered Agents: {status['registered_agents']}")
        print(f"Pending Confirmations: {status['pending_confirmations']}")

        for name, info in status["agents"].items():
            print(f"  {name:20s} max={info['max_level']:10s} "
                  f"allowed={info['allowed_count']} denied={info['denied_count']}")
        print(f"{'='*50}\n")
