import os
import sys
import time
from core.llm_manager import LLMManager
from core.resource_manager import ResourceManager
from core.permission_manager import PermissionManager
from core.base_agent import BaseAgent
from core.system_agent import SystemAgent
from colorama import Fore, Style, init
init()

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
        self.agents = {}
        self._register_agents()
        self._check_ollama_connection()
        self._setup_terminal()

    def _register_agents(self):
        """Register core agents"""
        self.agents["system"] = SystemAgent()
        # Register other agents here later

    def _check_ollama_connection(self):
        """Check if Ollama is running"""
        if not self.llm_manager.check_connection():
            print(Fore.RED + "\n\n[ERROR] Ollama API is not available. Please start Ollama first." + Style.RESET_ALL)
            sys.exit(1)

    def _setup_terminal(self):
        """Setup terminal interface"""
        print(Fore.CYAN + "\n\n\033[1mROOM_AI - Modular Desktop AI Assistant\033[0m" + Style.RESET_ALL)
        print(Fore.YELLOW + "\n\n\033[1m[Status] Connecting to Ollama...\033[0m" + Style.RESET_ALL)
        print(Fore.GREEN + "\n\033[1m[Model] Using: " + self.llm_manager.default_model + "\033[0m" + Style.RESET_ALL)
        print(Fore.BLUE + "\n\033[1m[Agents] Registered: system\033[0m" + Style.RESET_ALL)
        print(Fore.MAGENTA + "\n\033[1m[Resources] VRAM limit: " + str(self.resource_manager.vram_limit_gb) + "GB\033[0m" + Style.RESET_ALL)
        print(Fore.WHITE + "\n\033[1m[Permissions] Read: True | Write: False | Execute: False\033[0m" + Style.RESET_ALL)
        print(Fore.WHITE + "\n\033[1mType 'help' for available commands.\033[0m" + Style.RESET_ALL)

    def run(self):
        """Main application loop"""
        while True:
            try:
                command = input(Fore.WHITE + "\n\033[1mROOM_AI>\033[0m " + Style.RESET_ALL).strip().lower()
                if not command:
                    continue

                if command == "help":
                    self._show_help()
                elif command == "status":
                    self._show_status()
                elif command == "agents":
                    self._show_agents()
                elif command == "model":
                    self._show_model()
                elif command == "exit":
                    print(Fore.GREEN + "\n\033[1m[Exit] Goodbye!\033[0m" + Style.RESET_ALL)
                    break
                elif command.startswith("system "): 
                    self._execute_system_command(command[8:].strip())
                elif command.startswith("llm "): 
                    self._execute_llm_command(command[4:].strip())
                else:
                    print(Fore.RED + "\n\033[1m[Error] Unknown command. Type 'help' for available commands.\033[0m" + Style.RESET_ALL)
            except KeyboardInterrupt:
                print(Fore.RED + "\n\033[1m[Interrupted] Exiting...\033[0m" + Style.RESET_ALL)
                break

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
        print(Fore.WHITE + "\n\033[1m[Status]\033[0m" + Style.RESET_ALL)
        print(Fore.YELLOW + "\033[1m[Connection] Ollama API is available\033[0m" + Style.RESET_ALL)
        print(Fore.GREEN + "\033[1m[Model] Using: " + self.llm_manager.default_model + "\033[0m" + Style.RESET_ALL)
        print(Fore.BLUE + "\033[1m[Agents] Registered: system\033[0m" + Style.RESET_ALL)
        print(Fore.MAGENTA + "\033[1m[Resources] VRAM used: " + str(self.resource_manager.vram_used_gb) + "GB / " + str(self.resource_manager.vram_limit_gb) + "GB\033[0m" + Style.RESET_ALL)
        print(Fore.WHITE + "\033[1m[Permissions] Read: True | Write: False | Execute: False\033[0m" + Style.RESET_ALL)

    def _show_agents(self):
        print(Fore.WHITE + "\n\033[1m[Agents]\033[0m" + Style.RESET_ALL)
        for agent_name, agent in self.agents.items():
            print(f"  {agent_name}: {agent.name} (Status: {agent.status})")

    def _show_model(self):
        print(Fore.WHITE + "\n\033[1m[Model]\033[0m" + Style.RESET_ALL)
        print(Fore.GREEN + "\033[1mCurrent model: " + self.llm_manager.default_model + "\033[0m" + Style.RESET_ALL)
        print(Fore.YELLOW + "\033[1mAvailable models: " + ", ".join(self.llm_manager.list_models()) + "\033[0m" + Style.RESET_ALL)

    def _execute_system_command(self, command):
        if not self.permission_manager.check_permission("system_info"): 
            print(Fore.RED + "\n\033[1m[Error] Permission denied for system command.\033[0m" + Style.RESET_ALL)
            return
        if command == "info":
            print(Fore.WHITE + "\n\033[1m[System Info]\033[0m" + Style.RESET_ALL)
            print(self.agents["system"].execute("system_info"))
        elif command == "network":
            print(Fore.WHITE + "\n\033[1m[Network Info]\033[0m" + Style.RESET_ALL)
            print(self.agents["system"].execute("network_info"))
        elif command == "hardware":
            print(Fore.WHITE + "\n\033[1m[Hardware Info]\033[0m" + Style.RESET_ALL)
            print(self.agents["system"].execute("hardware_info"))
        else:
            print(Fore.RED + "\n\033[1m[Error] Unknown system command. Type 'help' for available commands.\033[0m" + Style.RESET_ALL)

    def _execute_llm_command(self, command):
        if command == "generate":
            if not self.permission_manager.check_permission("generate_text"): 
                print(Fore.RED + "\n\033[1m[Error] Permission denied for text generation.\033[0m" + Style.RESET_ALL)
                return
            if len(command.split()) < 2:
                print(Fore.RED + "\n\033[1m[Error] Usage: llm generate "\033[0m" + Style.RESET_ALL)
                return
            prompt = " ".join(command.split()[1:])
            response = self.llm_manager.generate(prompt)
            if "error" in response:
                print(Fore.RED + "\n\033[1m[Error] " + response["error"] + "\033[0m" + Style.RESET_ALL)
            else:
                print(Fore.WHITE + "\n\033[1m[LLM Response]\033[0m" + Style.RESET_ALL)
                print(response["response"])
        else:
            print(Fore.RED + "\n\033[1m[Error] Unknown LLM command. Type 'help' for available commands.\033[0m" + Style.RESET_ALL)