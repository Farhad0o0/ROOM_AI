from desktop.app_manager import open_app
from desktop.window_manager import get_open_windows


def show_help():
    print("""
ROOM_AI Desktop Agent

Available commands:

    open notepad
    open calculator
    open explorer
    windows
    help
    exit
""")


def handle_command(command: str):
    command = command.strip().lower()

    if command == "help":
        show_help()

    elif command.startswith("open "):
        app_name = command[5:].strip()

        success, message = open_app(app_name)

        print(message)

    elif command == "windows":
        windows = get_open_windows()

        if not windows:
            print("No visible windows found.")
            return

        print("\nOpen Windows:")

        for index, window in enumerate(windows, start=1):
            print(
                f"{index}. {window['title']} "
                f"(PID: {window['process_id']})"
            )

    elif command == "exit":
        return False

    else:
        print("Unknown command. Type 'help'.")

    return True


def main():
    print("=" * 40)
    print("       ROOM_AI Desktop Agent")
    print("=" * 40)

    show_help()

    while True:
        try:
            command = input("\nROOM_AI > ")

            if handle_command(command) is False:
                print("ROOM_AI stopped.")
                break

        except KeyboardInterrupt:
            print("\nROOM_AI stopped.")
            break


if __name__ == "__main__":
    main()