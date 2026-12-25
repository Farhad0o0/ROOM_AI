from abc import ABC, abstractmethod
from typing import Dict, Any

class BaseAgent(ABC):
    """Base class for all agents"""

    def __init__(self, name: str):
        self.name = name
        self.status = "offline"
        self.capabilities = []

    @property
    def is_available(self) -> bool:
        """Check if agent is available"""
        return self.status == "online"

    @abstractmethod
    def initialize(self):
        """Initialize agent"""
        pass

    @abstractmethod
    def execute(self, task: str) -> Dict[str, Any]:
        """Execute a task"""
        pass

    def update_status(self, status: str):
        """Update agent status"""
        self.status = status

    def add_capability(self, capability: str):
        """Add a new capability to the agent"""
        if capability not in self.capabilities:
            self.capabilities.append(capability)
