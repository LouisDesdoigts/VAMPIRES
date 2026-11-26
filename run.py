#!/usr/bin/env python3
"""Launch the local research simulator using the active Python environment."""
import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import webbrowser


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    missing = [name for name in ('jax', 'dLux', 'virgil') if importlib.util.find_spec(name) is None]
    if missing:
        parser.exit(1, 'Missing dependencies: ' + ', '.join(missing) + '\nInstall first: python -m pip install -e .\n')
    url = f'http://127.0.0.1:{args.port}/'
    process = subprocess.Popen([sys.executable, str(root / 'examples/triple_diff_server.py'), '--port', str(args.port)], cwd=root)
    print(f'VAMPIRES research simulator: {url}\nKeep this terminal open. Press Ctrl+C to stop.', flush=True)
    try:
        for _ in range(120):
            if process.poll() is not None:
                return process.returncode
            try:
                with urllib.request.urlopen(url, timeout=1) as response:
                    ready = response.status == 200
                if ready:
                    time.sleep(0.2)
                    if process.poll() is not None:
                        return process.returncode
                    if not args.no_browser:
                        webbrowser.open(url)
                    break
            except OSError:
                time.sleep(0.5)
        return process.wait()
    except KeyboardInterrupt:
        print('\nStopping simulator.')
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    return 0


if __name__ == '__main__':
    sys.exit(main())
