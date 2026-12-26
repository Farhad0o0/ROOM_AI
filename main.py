from typing import Dict, Any

from colorama import Fore, Style, init
init()

from core.llm_manager import LLMManager
from core.resource_manager import ResourceManager
from core.base_agent import BaseAgent
from core.system_agent import SystemAgent
from permissions import PermissionManager, PermissionLevel
from permissions.action_types import (
    SYSTEM_INFO,
    SYSTEM_NETWORK,
    SYSTEM_HARDWARE,
    LLM_GENERATE,
)


class ROOMAI:
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {
            "ollama_url": "http://localhost:11434",
            "max_vram": 8,
            "default_model": "qwen3-8b-local:latest"
        }
        self.llm_manager = LLMManager(self.config)
        self.resource_manager = ResourceManager(self.config)
        self.permission_manager = PermissionManager()
        # The CLI itself is registered as an agent with a HIGH level cap
        # so that level checks work consistently with the permissions package.
        self.permission_manager.register_agent("main", max_level=PermissionLevel.HIGH)
        self.agents = {}
        self._register_agents()
        self._check_ollama_connection()
        self._setup_terminal()

    def _register_agents(self):
        """Register core agents"""
        self.agents["system"] = SystemAgent()
        # Register other agents here later

    def _check_ollama_connection(self):
        """Check if Ollama is running (report, but do not exit)"""
        if not self.llm_manager.check_connection():
            print(Fore.RED + "\n\n[ERROR] Ollama API is not available. Please start Ollama first." + Style.RESET_ALL)

    def _setup_terminal(self):
        """Setup terminal interface"""
        print(Fore.CYAN + "\n\n\033[1mROOM_AI - Modular Desktop AI Assistant\033[0m" + Style.RESET_ALL)
        print(Fore.YELLOW + "\n\n\033[1m[Status] Connecting to Ollama...\033[0m" + Style.RESET_ALL)
        print(Fore.GREEN + "\n\033[1m[Model] Using: " + self.llm_manager.default_model + "\033[0m" + Style.RESET_ALL)
        print(Fore.BLUE + "\n\033[1m[Agents] Registered: system\033[0m" + Style.RESET_ALL)
        print(Fore.MAGENTA + "\n\033[1m[Resources] VRAM limit: " + str(self.resource_manager.vram_limit_gb) + "GB\033[0m" + Style.RESET_ALL)
        print(Fore.WHITE + "\n\033[1m[Permissions] Enabled (kill switch: " + ("ON" if self.permission_manager.is_killed else "OFF") + ")\033[0m" + Style.RESET_ALL)
        print(Fore.WHITE + "\n\033[1mType 'help' for available commands.\033[0m" + Style.RESET_ALL)

    def run(self):
        """Main application loop"""
        while True:
            try:
                raw = input(Fore.WHITE + "\n\033[1mROOM_AI>\033[0m " + Style.RESET_ALL).strip()
            except EOFError:
                break
            except KeyboardInterrupt:
                print(Fore.RED + "\n\033[1m[Interrupted] Exiting...\033[0m" + Style.RESET_ALL)
                break
            if not raw:
                continue

            # Dispatch on a case-insensitive key, but slice the original
            # string so the user's original casing is preserved in prompts.
            command = raw
            key = command.lower()

            if key == "help":
                self._show_help()
            elif key == "status":
                self._show_status()
            elif key == "agents":
                self._show_agents()
            elif key == "model":
                self._show_model()
            elif key == "exit":
                print(Fore.GREEN + "\n\033[1m[Exit] Goodbye!\033[0m" + Style.RESET_ALL)
                break
            elif key.startswith("system ") and len(command) > len("system "):
                self._execute_system_command(command[8:].strip())
            elif key.startswith("llm ") and len(command) > len("llm "):
                self._execute_llm_command(command[4:].strip())
            else:
                print(Fore.RED + "\n\033[1m[Error] Unknown command. Type 'help' for available commands.\033[0m" + Style.RESET_ALL)

    def _show_help(self):
        print(Fore.WHITE + "\n\033[1mAvailable commands:\033[0m" + Style.RESET_ALL)
        print("  help        - Show this help message")
        print("  status      - Show system status")
        print("  agents      - List registered agents")
        print("  model       - Show current model")
        print("  exit        - Exit the application")
        print("  system <cmd> - Execute system commands (e.g., system info)")
        print("  llm <cmd>   - Execute LLM commands (e.g., llm generate 'Hello')")

    def _show_status(self):
        connected = self.llm_manager.check_connection()
        print(Fore.WHITE + "\n\033[1m[Status]\033[0m" + Style.RESET_ALL)
        print(Fore.YELLOW + f"\n\033[1m[Connection] Ollama API is {'available' if connected else 'unavailable'}\033[0m" + Style.RESET_ALL)
        print(Fore.GREEN + "\n\033[1m[Model] Using: " + self.llm_manager.default_model + "\033[0m" + Style.RESET_ALL)
        print(Fore.BLUE + "\n\033[1m[Agents] Registered: system\033[0m" + Style.RESET_ALL)
        print(Fore.MAGENTA + "\n\033[1m[Resources] VRAM used: " + str(self.resource_manager.vram_used_gb) + "GB / " + str(self.resource_manager.vram_limit_gb) + "GB\033[0m" + Style.RESET_ALL)
        print(Fore.WHITE + "\n\033[1m[Permissions] Kill switch: " + ("ON" if self.permission_manager.is_killed else "OFF") + "\033[0m" + Style.RESET_ALL)

    def _show_agents(self):
        print(Fore.WHITE + "\n\033[1m[Agents]\033[0m" + Style.RESET_ALL)
        for agent_name, agent in self.agents.items():
            print(f"  {agent_name}: {agent.name} (Status: {agent.status})")

    def _show_model(self):
        print(Fore.WHITE + "\n\033[1m[Model]\033[0m" + Style.RESET_ALL)
        print(Fore.GREEN + "\n\033[1mCurrent model: " + self.llm_manager.default_model + "\033[0m" + Style.RESET_ALL)
        print(Fore.YELLOW + "\n\033[1mAvailable models: " + ", ".join(self.llm_manager.list_models()) + "\033[0m" + Style.RESET_ALL)

    def _check_action(self, action) -> bool:
        return self.permission_manager.check_permission("main", action)

    def _execute_system_command(self, command):
        mapping = {
            "info": SYSTEM_INFO,
            "network": SYSTEM_NETWORK,
            "hardware": SYSTEM_HARDWARE,
        }
        action = mapping.get(command)
        if action is None:
            print(Fore.RED + "\n\033[1m[Error] Unknown system command. Type 'help' for available commands.\033[0m" + Style.RESET_ALL)
            return
        if not self._check_action(action):
            print(Fore.RED + "\n\033[1m[Error] Permission denied for system command.\033[0m" + Style.RESET_ALL)
            return
        print(Fore.WHITE + "\n\033[1m[System Info]\033[0m" + Style.RESET_ALL)
        print(self.agents["system"].execute(command))

    def _execute_llm_command(self, command):
        parts = command.split()
        if not parts:
            print(Fore.RED + "\n\033[1m[Error] Usage: llm generate <prompt>\033[0m" + Style.RESET_ALL)
            return
        if parts[0] != "generate":
            print(Fore.RED + "\n\033[1m[Error] Unknown LLM command. Type 'help' for available commands.\033[0m" + Style.RESET_ALL)
            return
        if not self._check_action(LLM_GENERATE):
            print(Fore.RED + "\n\033[1m[Error] Permission denied for text generation.\033[0m" + Style.RESET_ALL)
            return
        if len(parts) < 2:
            print(Fore.RED + "\n\033[1m[Error] Usage: llm generate " + Style.RESET_ALL)
            return
        # Preserve the user's original casing in the prompt.
        prompt = " ".join(command.split()[1:])
        response = self.llm_manager.generate(prompt)
        if "error" in response:
            print(Fore.RED + "\n\033[1m[Error] " + response["error"] + "\033[0m" + Style.RESET_ALL)
        else:
            print(Fore.WHITE + "\n\033[1m[LLM Response]\033[0m" + Style.RESET_ALL)
            print(response["response"])
