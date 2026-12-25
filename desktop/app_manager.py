import subprocess


APP_REGISTRY = {
    "notepad": ["notepad.exe"],
    "calculator": ["calc.exe"],
    "explorer": ["explorer.exe"],
}


def open_app(app_name: str) -> tuple[bool, str]:
    """
    Launch an application from the approved application registry.
    Arbitrary shell commands are not allowed.
    """

    app_name = app_name.lower().strip()

    if app_name not in APP_REGISTRY:
        return False, f"Application '{app_name}' is not allowed."

    try:
        subprocess.Popen(
            APP_REGISTRY[app_name],
            shell=False
        )
        return True, f"Opening {app_name}..."

    except OSError as error:
        return False, f"Could not open {app_name}: {error}"