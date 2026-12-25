from typing import Dict, Any

class PermissionManager:
    def __init__(self):
        self.risk_levels = {
            "low": ["list_files", "get_system_info"],
            "medium": ["edit_files", "run_script"],
            "high": ["execute_shell", "install_software", "modify_system_settings"]
        }
        self.user_permissions = {
            "read": True,
            "write": False,
            "execute": False
        }

    def check_permission(self, operation: str) -> bool:
        """Check if the user has permission to perform the operation"""
        if operation in self.risk_levels["high"]:
            return self.user_permissions["execute"]
        elif operation in self.risk_levels["medium"]:
            return self.user_permissions["write"]
        elif operation in self.risk_levels["low"]:
            return self.user_permissions["read"]
        return False

    def request_confirmation(self, operation: str) -> bool:
        """Request user confirmation for a high-risk operation"""
        print(f"\n\n\033[93m[WARNING] High-risk operation: {operation}\033[0m")
        print("This action requires explicit confirmation.")
        while True:
            choice = input("\033[92mDo you want to proceed? (y/n) \033[0m").lower()
            if choice in ["y", "n"]:
                return choice == "y"
            print("Please enter y or n.")

    def update_permissions(self, permissions: Dict[str, bool]):
        """Update user permissions"""
        self.user_permissions = permissions