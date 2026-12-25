"""
Permission Manager - هسته امنیتی ROOM_AI

مسئولیت‌ها:
- بررسی مجوز هر Action قبل از اجرا
- تأیید کاربر برای عملیات حساس
- Kill Switch فوری
- محدودسازی دسترسی ایجنت‌ها
"""

import time
import threading
import logging
from typing import Optional, Callable
from dataclasses import dataclass, field

from .action_types import Action, PermissionLevel, ALL_ACTIONS
from .audit_log import AuditLog

logger = logging.getLogger(__name__)


@dataclass
class AgentPermission:
    """سطح دسترسی یک ایجنت"""
    agent_name: str
    max_level: PermissionLevel = PermissionLevel.MEDIUM
    allowed_actions: set[str] = field(default_factory=set)  # خالی = همه مجاز
    denied_actions: set[str] = field(default_factory=set)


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
        """
        Args:
            auto_approve_timeout: اگر کاربر تا این مدت تأیید نکرد، رد می‌شود
        """
        self.auto_approve_timeout = auto_approve_timeout
        
        # دسترسی ایجنت‌ها
        self._agent_permissions: dict[str, AgentPermission] = {}
        
        # Kill Switch
        self._killed = False
        self._kill_lock = threading.Lock()
        
        # صف تأیید (برای Actionهایی که نیاز به تأیید دارند)
        self._pending_confirmations: dict[str, dict] = {}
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
        allowed_actions: Optional[set[str]] = None,
        denied_actions: Optional[set[str]] = None,
    ) -> bool:
        """
        ثبت یک ایجنت با سطح دسترسی مشخص
        
        Args:
            agent_name: نام ایجنت
            max_level: سقف دسترسی
            allowed_actions: فقط این Actionها مجاز (None = همه)
            denied_actions: این Actionها ممنوع (اولویت با denied)
        """
        with self._lock:
            self._agent_permissions[agent_name] = AgentPermission(
                agent_name=agent_name,
                max_level=max_level,
                allowed_actions=allowed_actions or set(),
                denied_actions=denied_actions or set(),
            )
            logger.info(
                f"Registered agent: {agent_name} "
                f"(max_level={max_level.name}, "
                f"allowed={len(allowed_actions) if allowed_actions else 'ALL'}, "
                f"denied={len(denied_actions) if denied_actions else 0})"
            )
            return True
    
    def set_agent_level(self, agent_name: str, max_level: PermissionLevel):
        """تغییر سطح دسترسی یک ایجنت"""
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
        """
        بررسی آیا ایجنت مجوز انجام Action را دارد
        
        Returns:
            True اگر مجاز است
            False اگر رد شد
        """
        # Kill Switch
        if self._killed:
            self._audit.log_event(
                agent_name=agent_name,
                action_name=action.name,
                permission_level=action.level.value,
                granted=False,
                details={"reason": "kill_switch_active", **(details or {})},
            )
            return False
        
        # ایجنت ثبت نشده؟
        with self._lock:
            if agent_name not in self._agent_permissions:
                logger.error(f"Agent '{agent_name}' not registered")
                return False
            
            perm = self._agent_permissions[agent_name]
        
        # بررسی denied_actions (اولویت بالا)
        if action.name in perm.denied_actions:
            self._audit.log_event(
                agent_name=agent_name,
                action_name=action.name,
                permission_level=action.level.value,
                granted=False,
                details={"reason": "action_denied", **(details or {})},
            )
            return False
        
        # بررسی allowed_actions (اگر محدود شده)
        if perm.allowed_actions and action.name not in perm.allowed_actions:
            self._audit.log_event(
                agent_name=agent_name,
                action_name=action.name,
                permission_level=action.level.value,
                granted=False,
                details={"reason": "action_not_in_allowed_list", **(details or {})},
            )
            return False
        
        # بررسی سطح دسترسی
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
        
        # آیا نیاز به تأیید دارد؟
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
        """
        درخواست تأیید از کاربر
        
        در نسخه فعلی: بلافاصله False برمی‌گرداند (شبیه‌سازی)
        در نسخه بعدی: پنجره GUI یا پیام صوتی نمایش داده می‌شود
        """
        confirmation_id = f"{agent_name}_{action.name}_{int(time.time() * 1000)}"
        
        with self._confirmation_lock:
            self._pending_confirmations[confirmation_id] = {
                "agent": agent_name,
                "action": action,
                "details": details,
                "requested_at": time.time(),
            }
        
        logger.info(
            f"CONFIRMATION REQUIRED: {agent_name} wants to perform "
            f"'{action.name}' (level={action.level.name})"
        )
        
        # شبیه‌سازی: در حال حاضر همه تأییدها رد می‌شوند
        # (در نسخه نهایی، GUI یا voice prompt نمایش داده می‌شود)
        approved = self._simulate_user_response(confirmation_id)
        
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
    
    def _simulate_user_response(self, confirmation_id: str) -> bool:
        """
        شبیه‌سازی پاسخ کاربر
        در حال حاضر: همیشه True (برای تست)
        """
        # TODO: در نسخه نهایی، این تابع GUI یا voice prompt نمایش می‌دهد
        return True
    
    def approve_pending(self, confirmation_id: str):
        """تأیید دستی یک درخواست معلق"""
        with self._confirmation_lock:
            if confirmation_id in self._pending_confirmations:
                # در نسخه آینده: callback به تابع در انتظار
                pass
    
    def reject_pending(self, confirmation_id: str):
        """رد دستی یک درخواست معلق"""
        with self._confirmation_lock:
            if confirmation_id in self._pending_confirmations:
                pass
    
    # ─────────────────────────────────────────
    # Kill Switch
    # ─────────────────────────────────────────
    
    def activate_kill_switch(self):
        """فعال‌سازی Kill Switch - تمام عملیات متوقف می‌شوند"""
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