from pywinauto import Desktop


def get_open_windows() -> list[dict]:
    """
    Return information about visible desktop windows.
    """

    results = []

    try:
        desktop = Desktop(backend="uia")

        for window in desktop.windows():
            try:
                if not window.is_visible():
                    continue

                title = window.window_text().strip()

                if not title:
                    continue

                results.append({
                    "title": title,
                    "process_id": window.process_id(),
                })

            except Exception:
                continue

    except Exception as error:
        print(f"Window enumeration error: {error}")

    return results