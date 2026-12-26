import os
from typing import Dict, Any

from core.base_agent import BaseAgent
import platform
import socket
import uuid
from datetime import datetime

try:
    import psutil
except ImportError:  # pragma: no cover - depends on environment
    psutil = None


def _require_psutil():
    if psutil is None:
        raise RuntimeError("psutil is required for this operation")
    return psutil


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
        if psutil is None:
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
        psutil = _require_psutil()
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
        psutil = _require_psutil()
        addrs = psutil.net_if_addrs()
        gateway = "N/A"
        mac_address = "N/A"
        for iface, iface_addrs in addrs.items():
            for addr in iface_addrs:
                if addr.family == socket.AF_INET and gateway == "N/A":
                    gateway = addr.address
                if addr.family == socket.AF_LINK and mac_address == "N/A":
                    mac_address = addr.address
        return {
            "ip_address": socket.gethostbyname(socket.gethostname()),
            "gateway": gateway,
            "mac_address": mac_address,
            "connected": bool(addrs)
        }

    def _get_hardware_info(self) -> Dict[str, Any]:
        """Get hardware information"""
        psutil = _require_psutil()
        return {
            "cpu_cores": psutil.cpu_count(logical=False),
            "memory": {"total": psutil.virtual_memory().total // 1024 ** 3, "available": psutil.virtual_memory().available // 1024 ** 3},
            "disk": {"total": psutil.disk_usage("C:").total // 1024 ** 3, "free": psutil.disk_usage("C:").free // 1024 ** 3},
            "battery": {"percent": psutil.sensors_battery().percent if psutil.sensors_battery() else 0}
        }
