"""تست Permission Manager"""

import logging
logging.basicConfig(level=logging.INFO)

from permissions import PermissionManager, PermissionLevel, ALL_ACTIONS
from permissions.action_types import FILE_READ, FILE_DELETE, SYSTEM_SHUTDOWN, APP_LAUNCH

# ساخت manager
pm = PermissionManager()

# ثبت ایجنت‌ها
pm.register_agent("voice_agent", max_level=PermissionLevel.HIGH)
pm.register_agent("file_agent", max_level=PermissionLevel.MEDIUM)
pm.register_agent("dangerous_agent", max_level=PermissionLevel.LOW)

# تست 1: خواندن فایل (مجاز برای همه)
print("\n--- Test 1: File Read ---")
result = pm.check_permission("file_agent", FILE_READ)
print(f"file_agent -> file.read: {result}")  # باید True باشد

# تست 2: حذف فایل (فقط HIGH به بالا)
print("\n--- Test 2: File Delete ---")
result = pm.check_permission("file_agent", FILE_DELETE)
print(f"file_agent -> file.delete: {result}")  # باید False باشد (MEDIUM < HIGH)

result = pm.check_permission("voice_agent", FILE_DELETE)
print(f"voice_agent -> file.delete: {result}")  # باید True باشد (HIGH >= HIGH)

# تست 3: Shutdown (فقط CRITICAL)
print("\n--- Test 3: System Shutdown ---")
result = pm.check_permission("voice_agent", SYSTEM_SHUTDOWN)
print(f"voice_agent -> system.shutdown: {result}")  # باید False (HIGH < CRITICAL)

# تست 4: Kill Switch
print("\n--- Test 4: Kill Switch ---")
pm.activate_kill_switch()
result = pm.check_permission("voice_agent", APP_LAUNCH)
print(f"After kill switch: {result}")  # باید False باشد

pm.deactivate_kill_switch()
result = pm.check_permission("voice_agent", APP_LAUNCH)
print(f"After deactivate: {result}")  # باید True باشد

# وضعیت
pm.print_status()
print("\nAll tests done!")