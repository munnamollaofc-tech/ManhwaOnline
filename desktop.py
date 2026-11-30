import os
import socket
import sys
import threading
import time
import webview

from app import app


def get_resource_path(relative_path):
    """Resolve resource paths in both normal execution and PyInstaller .exe."""
    base_path = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, relative_path)


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_flask(port):
    app.template_folder = get_resource_path("templates")
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)


def wait_for_server(port, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.15)
    return False


def main():
    port = find_free_port()
    server_thread = threading.Thread(target=start_flask, args=(port,), daemon=True)
    server_thread.start()

    wait_for_server(port)

    webview.create_window(
        title="Manhwa Editor",
        url=f"http://127.0.0.1:{port}",
        width=1360,
        height=860,
        min_size=(960, 640),
        resizable=True,
    )
    webview.start()


if __name__ == "__main__":
    main()
