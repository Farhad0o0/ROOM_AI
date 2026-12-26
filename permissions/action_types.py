"""
تعریف Actionها و سطوح دسترسی
"""

from enum import IntEnum
from dataclasses import dataclass
from typing import Optional


class PermissionLevel(IntEnum):
    """سطوح دسترسی - عدد بالاتر = دسترسی بیشتر"""
    READ_ONLY = 0    # فقط خواندن
    LOW = 1          # عملیات ساده (باز کردن برنامه)
    MEDIUM = 2       # تغییر وضعیت (نوشتن فایل)
    HIGH = 3         # عملیات حساس (حذف، اجرای دستور)
    CRITICAL = 4     # بسیار حساس (خاموش کردن، رجیستری)


@dataclass(frozen=True)
class Action:
    """تعریف یک عملیات قابل اجرا"""
    name: str                        # نام یکتا: "file.delete"
    level: PermissionLevel           # سطح دسترسی
    description: str                 # توضیح برای نمایش به کاربر
    requires_confirmation: bool      # آیا تأیید کاربر لازم است؟
    category: str                    # دسته: "file", "system", "network"
    
    def __hash__(self):
        return hash(self.name)


# ─────────────────────────────────────────────
# تعریف Actionهای پیش‌فرض ROOM_AI
# ─────────────────────────────────────────────

# فایل‌ها
FILE_READ = Action(
    name="file.read",
    level=PermissionLevel.READ_ONLY,
    description="خواندن محتوای فایل",
    requires_confirmation=False,
    category="file",
)

FILE_WRITE = Action(
    name="file.write",
    level=PermissionLevel.MEDIUM,
    description="نوشتن یا تغییر فایل",
    requires_confirmation=False,
    category="file",
)

FILE_DELETE = Action(
    name="file.delete",
    level=PermissionLevel.HIGH,
    description="حذف فایل یا پوشه",
    requires_confirmation=True,
    category="file",
)

# سیستم
APP_LAUNCH = Action(
    name="app.launch",
    level=PermissionLevel.LOW,
    description="باز کردن برنامه",
    requires_confirmation=False,
    category="system",
)

APP_CLOSE = Action(
    name="app.close",
    level=PermissionLevel.MEDIUM,
    description="بستن برنامه",
    requires_confirmation=False,
    category="system",
)

SYSTEM_COMMAND = Action(
    name="system.command",
    level=PermissionLevel.HIGH,
    description="اجرای دستور در CMD/PowerShell",
    requires_confirmation=True,
    category="system",
)

SYSTEM_SHUTDOWN = Action(
    name="system.shutdown",
    level=PermissionLevel.CRITICAL,
    description="خاموش یا ری‌استارت کردن سیستم",
    requires_confirmation=True,
    category="system",
)

# شبکه
NETWORK_REQUEST = Action(
    name="network.request",
    level=PermissionLevel.LOW,
    description="درخواست HTTP",
    requires_confirmation=False,
    category="network",
)

# ورودی/خروجی
INPUT_TYPE = Action(
    name="input.type",
    level=PermissionLevel.MEDIUM,
    description="تایپ کردن متن",
    requires_confirmation=False,
    category="input",
)

INPUT_CLICK = Action(
    name="input.click",
    level=PermissionLevel.MEDIUM,
    description="کلیک کردن ماوس",
    requires_confirmation=False,
    category="input",
)

# CLI / سیستم اطلاعات پایه (بدون نیاز به تأیید جداگانه)
SYSTEM_INFO = Action(
    name="system.info",
    level=PermissionLevel.LOW,
    description="جمع‌آوری اطلاعات سیستم",
    requires_confirmation=False,
    category="system",
)

SYSTEM_NETWORK = Action(
    name="system.network",
    level=PermissionLevel.LOW,
    description="جمع‌آوری اطلاعات شبکه",
    requires_confirmation=False,
    category="system",
)

SYSTEM_HARDWARE = Action(
    name="system.hardware",
    level=PermissionLevel.LOW,
    description="جمع‌آوری اطلاعات سختافزار",
    requires_confirmation=False,
    category="system",
)

LLM_GENERATE = Action(
    name="llm.generate",
    level=PermissionLevel.LOW,
    description="تولید متن از مدل محلی",
    requires_confirmation=False,
    category="llm",
)

# همه Actionها در یک لیست
ALL_ACTIONS = [
    FILE_READ, FILE_WRITE, FILE_DELETE,
    APP_LAUNCH, APP_CLOSE, SYSTEM_COMMAND, SYSTEM_SHUTDOWN,
    NETWORK_REQUEST, INPUT_TYPE, INPUT_CLICK,
    SYSTEM_INFO, SYSTEM_NETWORK, SYSTEM_HARDWARE, LLM_GENERATE,
]