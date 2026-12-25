from core.base_agent import BaseAgent
import psutil
import platform
import socket
import uuid
from datetime import datetime

class SystemAgent(BaseAgent):
    def __init__(self):
        super().__init__("system")
        self.capabilities = ["system_info", "network_info", "hardware_info"]
        self.initialize()

    def initialize(self):
        """Initialize system agent"""
        self.update_status("online")
        self._check_dependencies()

    def _check_dependencies(self):
        """Check for required dependencies"""
        try:
            import psutil
        except ImportError:
            self.update_status("offline")
            print("System agent requires psutil - installation failed")
            return

    def execute(self, task: str) -> Dict[str, Any]:
        """Execute a system-related task"""
        task = task.lower()
        if task == "system_info":
            return self._get_system_info()
        elif task == "network_info":
            return self._get_network_info()
        elif task == "hardware_info":
            return self._get_hardware_info()
        else:
            return {"error": "Unknown system task"}

    def _get_system_info(self) -> Dict[str, Any]:
        """Get system information"""
        return {
            "os": platform.system(),
            "version": platform.version(),
            "hostname": socket.gethostname(),
            "cpu": platform.processor(),
            "architecture": platform.architecture()[0],
            "uptime": str(datetime.now() - datetime.fromtimestamp(psutil.boot_time())),
            "user": os.getenv("USER"),
            "machine_id": uuid.getnode()
        }

    def _get_network_info(self) -> Dict[str, Any]:
        """Get network information"""
        return {
            "ip_address": socket.gethostbyname(socket.gethostname()),
            "gateway": psutil.net_if_addrs().get("Wi-Fi", [])[0][1] if "Wi-Fi" in psutil.net_if_addrs() else "N/A",
            "mac_address": psutil.net_if_addrs().get("Wi-Fi", [])[0][4] if "Wi-Fi" in psutil.net_if_addrs() else "N/A",
            "connected": any(psutil.net_if_addrs().keys())
        }

    def _get_hardware_info(self) -> Dict[str, Any]:
        """Get hardware information"""
        return {
            "cpu_cores": psutil.cpu_count(logical=False),
            "memory": {"total": psutil.virtual_memory().total // 1024 ** 3, "available": psutil.virtual_memory().available // 1024 ** 3},
            "disk": {"total": psutil.disk_usage("C:").total // 1024 ** 3, "free": psutil.disk_usage("C:").free // 1024 ** 3},
            "battery": {"percent": psutil.sensors_battery().percent if psutil.sensors_battery() else 0}
        }