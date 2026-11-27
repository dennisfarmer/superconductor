"""Start the client and the processes that send it messages.

    python -m superconductor_client                     music server on localhost:9000
    python -m superconductor_client --describe        also start the describe server
    python -m superconductor_client -- --mode calibration

The addresses are the local entry in superconductor_client/addresses.toml:
localhost:9000. The server on this computer (make server) and the SSH tunnel to
the cluster (make tunnel_server) both use that port. The other entries are for
the client container, whose entrypoint picks one.

Before starting anything, the ports the client serves on this computer
(LOCAL_PORTS) are checked. An SSH tunnel that forwards them to the cluster
would take their localhost traffic, so the client stops with a message.
"""
import argparse
import os
import signal
import socket
import subprocess
import sys
import time

from superconductor_client.addresses import AddressError, load_place
from superconductor_client.torch_device import DESCRIBE_NEEDS_GPU, cuda_state_detached

CLIENT_URL = "http://127.0.0.1:9105"
# these two keep the session; the others are started with them and may exit on their own
REQUIRED = ("client", "tracking")
# ports the processes started here serve on this computer
LOCAL_PORTS = {9100: "tracking (camera and prompts pages)", 9101: "midi player",
               9102: "conducting page", 9105: "client_midi"}
DESCRIBE_PORT = {9106: "describe server"}
MUSIC_SERVER_PORT = 9000


def _listener(port):
    """None when nothing answers on 127.0.0.1:port. Otherwise (pid, command line),
    either of which is None when lsof or ps cannot say."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        if sock.connect_ex(("127.0.0.1", port)) != 0:
            return None
    try:
        out = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-Fp"],
                             capture_output=True, text=True, timeout=3).stdout
        pid = next((int(line[1:]) for line in out.splitlines() if line.startswith("p")), None)
        if pid is None:
            return None, None
        command = subprocess.run(["ps", "-p", str(pid), "-o", "command="],
                                 capture_output=True, text=True, timeout=3).stdout.strip()
        return pid, command or None
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None, None


def _is_ssh(command):
    return bool(command) and os.path.basename(command.split()[0]) == "ssh"


def _music_forward_only(command):
    """The ssh command with every -L forward except the music server's left out."""
    words, out, i = command.split(), [], 0
    while i < len(words):
        word = words[i]
        spec = words[i + 1] if word == "-L" and i + 1 < len(words) else word[2:] if word.startswith("-L") else None
        if spec is not None:
            step = 2 if word == "-L" else 1
            local = spec.split(":")[-3] if spec.count(":") >= 2 else ""
            if local != str(MUSIC_SERVER_PORT):
                i += step
                continue
            out.extend(words[i:i + step])
            i += step
            continue
        out.append(word)
        i += 1
    return " ".join(out)


def check_ports(ports):
    """A message saying which of `ports` are already taken and how to free them,
    or None when all are free."""
    taken = {}
    for port in ports:
        owner = _listener(port)
        if owner is not None:
            taken.setdefault(owner, []).append(port)
    if not taken:
        return None
    lines = []
    for (pid, command), held in taken.items():
        names = ", ".join(f"{port} ({ports[port]})" for port in held)
        if _is_ssh(command):
            lines += [
                f"An SSH tunnel is holding the client's local ports: {names}.",
                f"  pid {pid}: {command}",
                "  Requests to those ports go to the cluster instead of to this client,",
                "  and the cluster has nothing listening there, so they are reset.",
                "  (That is the make tunnel_lh tunnel, for a client running on the cluster.)",
                f"  Close the tunnel:  kill {pid}",
                "  Then reopen it with only the music server forwarded:",
                "    make tunnel_server UNIQNAME=<uniqname>",
                f"  which runs  {_music_forward_only(command)}",
            ]
        elif pid is not None:
            lines += [
                f"Already in use: {names}.",
                f"  pid {pid}: {command or '(unknown command)'}",
                "  If that is an earlier client that did not exit, stop it:  kill " + str(pid),
            ]
        else:
            lines += [f"Already in use: {names}.",
                      "  Find the process with  lsof -nP -iTCP -sTCP:LISTEN  and stop it."]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--describe", action="store_true",
                        help="also start the describe server (needs Ollama already running)")
    args, tracking_args = parser.parse_known_args()
    try:
        place = load_place("local")
    except AddressError as exc:
        parser.error(str(exc))
    problem = check_ports({**LOCAL_PORTS, **(DESCRIBE_PORT if args.describe else {})})
    if problem:
        print(problem, file=sys.stderr, flush=True)
        return 1
    server = _listener(MUSIC_SERVER_PORT)
    if server is None:
        print(f"Nothing is listening on localhost:{MUSIC_SERVER_PORT} yet. Start the music server "
              "(make server) or the SSH tunnel (make tunnel_server); the client keeps trying.", flush=True)
    elif server is not None:
        kind = "the SSH tunnel to the cluster" if _is_ssh(server[1]) else "this computer"
        print(f"Music server: localhost:{MUSIC_SERVER_PORT}, {kind}.", flush=True)
    py = sys.executable
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    commands = [
        ("client", [py, "-m", "superconductor_client.client", "--server", place.direct.input]),
    ]
    if args.describe:
        # macOS runs the icon model with MLX. Linux needs a CUDA device this process
        # can open. Without one, skip describe and keep the client.
        gpu_ok = sys.platform == "darwin" or cuda_state_detached() == "ok"
        if gpu_ok:
            commands.append(("describe", [py, "-m", "superconductor_client.describe.describe_server"]))
        else:
            print(f"{DESCRIBE_NEEDS_GPU} Continuing without it.", flush=True)
    commands += [
        ("midi", [py, "-m", "superconductor_client.midi.midi_player"]),
        ("conducting", [py, "-m", "superconductor_client.conducting.conducting_web.server",
                        "--server-url", place.direct.http,
                        "--page-server-url", place.browser.http,
                        "--playback-url", place.browser.playback,
                        "--objects-url", "http://localhost:9100/prompts"]),
        ("tracking", [py, "-m", "superconductor_client.tracking.collab",
                      "--client-url", CLIENT_URL, "--where", place.name, *tracking_args]),
    ]
    procs = []
    shutting_down = False

    def stop(*_):
        nonlocal shutting_down
        if shutting_down:
            return
        shutting_down = True
        for proc in procs:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                except OSError:
                    pass
        deadline = time.time() + 5
        while time.time() < deadline and any(p.poll() is None for p in procs):
            time.sleep(0.1)
        for proc in procs:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except OSError:
                    pass

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        for name, cmd in commands:
            print(f"starting {name}", flush=True)
            procs.append(subprocess.Popen(cmd, env=env, start_new_session=True))
        announced = set()
        while not shutting_down:
            for (name, _), proc in zip(commands, procs):
                code = proc.poll()
                if code is None or name in announced:
                    continue
                announced.add(name)
                if name in REQUIRED:
                    print(f"{name} exited ({code}); stopping the others", flush=True)
                    stop()
                    return code
                print(f"{name} exited ({code})", flush=True)
            time.sleep(0.3)
    finally:
        stop()
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
