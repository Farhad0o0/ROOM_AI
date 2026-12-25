"""
ثبت وقایع امنیتی (Audit Log)
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class AuditLog:
    """ثبت تمام عملیات حساس برای بررسی امنیتی"""
    
    def __init__(self, log_dir: str = "logs/audit"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.current_log = self._get_today_log()
    
    def _get_today_log(self) -> Path:
        """فایل لاگ امروز"""
        today = datetime.now().strftime("%Y-%m-%d")
        return self.log_dir / f"audit_{today}.jsonl"
    
    def log_event(
        self,
        agent_name: str,
        action_name: str,
        permission_level: int,
        granted: bool,
        details: Optional[dict] = None,
    ):
        """
        ثبت یک رویداد
        
        Args:
            agent_name: نام ایجنت درخواست‌کننده
            action_name: نام Action
            permission_level: سطح دسترسی
            granted: آیا مجوز داده شد؟
            details: جزئیات اضافه
        """
        event = {
            "timestamp": datetime.now().isoformat(),
            "agent": agent_name,
            "action": action_name,
            "level": permission_level,
            "granted": granted,
            "details": details or {},
        }
        
        # نوشتن به فایل JSONL
        with open(self.current_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
        
        # اگر رد شده، هشدار
        if not granted:
            logger.warning(
                f"PERMISSION DENIED: {agent_name} -> {action_name} "
                f"(level={permission_level})"
            )
        else:
            logger.debug(
                f"PERMISSION GRANTED: {agent_name} -> {action_name}"
            )