"""Read the current five-hour Codex quota through the local app-server."""

import argparse
from collections.abc import Mapping
import json
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time


def find_codex():
    executable = shutil.which("codex.exe") or shutil.which("codex")
    if executable and Path(executable).suffix.lower() != ".cmd":
        return executable

    # Windows npm installs the native binary beside its shell launchers.
    launcher = executable or shutil.which("codex.cmd")
    if launcher:
        package_dir = Path(launcher).parent / "node_modules/@openai/codex"
        binaries = sorted(package_dir.glob(
            "node_modules/@openai/codex-win32-*/vendor/*/bin/codex.exe"
        ))
        if len(binaries) == 1:
            return str(binaries[0])

    raise RuntimeError("Pass --codex with the path to the native Codex executable.")


def read_limits(executable, timeout):
    request = [
        {"id": 1, "method": "initialize",
         "params": {"clientInfo": {"name": "workflow-experiments", "version": "1"}}},
        {"method": "initialized"},
        {"id": 2, "method": "account/rateLimits/read"},
    ]

    with subprocess.Popen(
        [executable, "app-server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
    ) as process:
        lines = queue.Queue()

        def feed_lines():
            for line in process.stdout:
                lines.put(line)
            lines.put(None)

        reader = threading.Thread(target=feed_lines, daemon=True)
        reader.start()
        deadline = time.monotonic() + timeout
        try:
            for message in request:
                process.stdin.write(json.dumps(message) + "\n")
            process.stdin.flush()
            while time.monotonic() < deadline:
                line = lines.get(timeout=max(0, deadline - time.monotonic()))
                if line is None:
                    break
                response = json.loads(line)
                if response.get("id") == 2:
                    if not isinstance(response.get("result"), dict):
                        raise RuntimeError("Codex did not return rate limits for this login.")
                    return response["result"]
        except queue.Empty:
            pass
        finally:
            process.kill()
            reader.join(timeout=2)

    raise RuntimeError("Codex app-server returned no rate-limit response before exit or timeout.")


def five_hour_window(limits):
    if not isinstance(limits, Mapping):
        raise RuntimeError("Codex did not report rate limits.")
    meters = limits.get("rateLimitsByLimitId")
    snapshot = meters.get("codex") if isinstance(meters, Mapping) else None
    snapshot = snapshot or limits.get("rateLimits")
    if not isinstance(snapshot, Mapping) or snapshot.get("limitId") != "codex":
        raise RuntimeError("Codex did not report its quota meter.")
    window = snapshot.get("primary")
    if not isinstance(window, Mapping):
        raise RuntimeError("Codex did not report its primary quota window.")
    used = window.get("usedPercent")
    resets_at = window.get("resetsAt")
    if (window.get("windowDurationMins") != 300 or type(used) is not int or used < 0
            or type(resets_at) is not int or resets_at <= time.time()):
        raise RuntimeError("Codex did not report a live 300-minute window.")
    return {
        "window_minutes": 300,
        "used_percent": used,
        "remaining_percent": max(0, 100 - used),
        "resets_at_unix": resets_at,
        "limit_reached_type": snapshot.get("limitReachedType"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codex", help="Path to the native Codex executable")
    args = parser.parse_args()
    try:
        limits = read_limits(args.codex or find_codex(), timeout=20)
        print(json.dumps(five_hour_window(limits)))
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
