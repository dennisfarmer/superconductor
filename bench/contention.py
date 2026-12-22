#!/usr/bin/env python3
"""How much 4K graphics fits on this Mac while the music model runs?

    python3 bench/contention.py                  # mrt2_base, about a minute
    python3 bench/contention.py --model mrt2_small

Runs the graphics load alone, the music model alone, then both together, in native Metal and
in WebGPU (Chrome). Prints a table and saves it to bench/results/. Quit other apps first, and
don't run the music server at the same time. Needs Xcode's command line tools (swiftc), Google
Chrome, and superconductor_server's environment and weights.
"""
import argparse
import http.server
import json
import os
import queue
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FPS = 60


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def model_python():
    """The interpreter that has magenta_rt: superconductor_server's conda environment."""
    base = sh("conda", "info", "--base") if shutil.which("conda") else ""
    bases = [base] + [str(Path.home() / n) for n in ("miniforge3", "miniconda3", "anaconda3")]
    for b in filter(None, bases):
        python = Path(b) / "envs" / "sc_env" / "bin" / "python"
        if python.exists():
            return str(python)
    sys.exit("sc_env not found: run `make setup` in superconductor_server, or pass --python")


class Web:
    """Serves load.html and collects the result the page posts back."""

    def __init__(self):
        self.results = queue.Queue()
        results = self.results

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                found = self.path.startswith("/load.html")
                self.send_response(200 if found else 404)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                if found:
                    self.wfile.write((HERE / "load.html").read_bytes())

            def do_POST(self):
                results.put(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(204)
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def run(self, secs, passes):
        url = f"http://127.0.0.1:{self.server.server_port}/load.html?secs={secs}&passes={passes}&fps={FPS}"
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
            chrome = subprocess.Popen(
                [CHROME, "--headless=new", "--no-first-run", f"--user-data-dir={profile}", url],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                return self.results.get(timeout=secs + 30)
            except queue.Empty:
                return {"error": "no answer from Chrome"}
            finally:
                chrome.terminate()
                chrome.wait()


class Model:
    """model.py running in the background, with its blocks by finish time."""

    def __init__(self, python, name):
        self.blocks, self.ready, self.log = [], threading.Event(), tempfile.TemporaryFile("w+")
        self.process = subprocess.Popen([python, str(HERE / "model.py"), name], text=True,
                                        stdout=subprocess.PIPE, stderr=self.log)
        threading.Thread(target=self._read, daemon=True).start()
        deadline = time.time() + 180
        while not self.ready.wait(0.5):
            if self.process.poll() is not None or time.time() > deadline:
                self.process.kill()
                self.log.seek(0)
                sys.exit(f"the music model did not start:\n{self.log.read()[-2000:]}")

    def _read(self):
        for line in self.process.stdout:
            if line.strip() == "ready":
                self.ready.set()
            elif re.fullmatch(r"[\d.]+ [\d.]+ [01]\s*", line):
                end, ms, gap = line.split()
                self.blocks.append((float(end), float(ms), int(gap)))

    def between(self, start, end):
        seen = [b for b in self.blocks if start <= b[0] <= end]
        if not seen:
            return {}
        return {"ms": statistics.median(b[1] for b in seen), "worst": max(b[1] for b in seen),
                "gaps": sum(b[2] for b in seen), "blocks": len(seen)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mrt2_base")
    ap.add_argument("--python", help="the interpreter with magenta_rt (default: sc_env)")
    ap.add_argument("--passes", default="2,6,12", help="4K passes per frame to try")
    ap.add_argument("--secs", type=int, default=5, help="seconds per test with the model")
    args = ap.parse_args()
    python, levels = args.python or model_python(), [int(x) for x in args.passes.split(",")]

    gpu = sh("system_profiler", "SPDisplaysDataType")
    result = {
        "chip": sh("sysctl", "-n", "machdep.cpu.brand_string"),
        "gpu_cores": int((re.search(r"Total Number of Cores: (\d+)", gpu) or [0, 0])[1]),
        "memory_gb": int(sh("sysctl", "-n", "hw.memsize")) // 2**30,
        "macos": sh("sw_vers", "-productVersion"),
        "power": sh("pmset", "-g", "batt").splitlines()[0],
        "model": args.model, "date": time.strftime("%Y-%m-%d %H:%M"), "rows": [],
    }
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))

    build = tempfile.mkdtemp()
    load = os.path.join(build, "load")
    if subprocess.run(["swiftc", "-O", str(HERE / "load.swift"), "-o", load]).returncode:
        sys.exit("could not build load.swift (xcode-select --install)")
    web = Web()

    def metal(secs, passes):
        return json.loads(sh(load, str(secs), str(passes), str(FPS)) or '{"error": "load failed"}')

    kinds = {"metal": metal, "webgpu": web.run}
    alone = {(k, n): f(3, n) for n in levels for k, f in kinds.items()}
    print("loading the music model ...", flush=True)
    model = Model(python, args.model)
    try:
        t = time.time()
        time.sleep(args.secs)
        result["model_alone"] = model.between(t, time.time())
        for n in levels:
            for k, f in kinds.items():
                t = time.time()
                both = f(args.secs, n)
                # leave out the start and end, when only one of the two may be running
                during = model.between(time.time() - args.secs + 1, time.time() - 0.3)
                result["rows"].append({"api": k, "passes": n, "alone": alone[k, n], "both": both, "model": during})
                time.sleep(1)
    finally:
        model.process.kill()
        shutil.rmtree(build, ignore_errors=True)
    result["swap"] = sh("sysctl", "-n", "vm.swapusage")

    m = result["model_alone"]
    if m:
        print(f"\nmusic model alone: {m['ms']:.1f} ms per 40 ms frame (worst {m['worst']:.1f}), {m['gaps']} gaps in {m['blocks']} blocks")
    print("\n              graphics alone     graphics with the model        model with the graphics")
    print("api    passes  done ms  late     done ms   99%    late          ms/frame  worst  gaps/blocks")
    for r in result["rows"]:
        a, b, m = r["alone"], r["both"], r["model"]
        if "error" in a or "error" in b or not m:
            print(f"{r['api']:7}{r['passes']:4}   {a.get('error') or b.get('error') or 'no model blocks'}")
            continue
        print(f"{r['api']:7}{r['passes']:4}  {a['done']:8.1f} {a['late']:5.0%}  {b['done']:9.1f} {b['p99']:6.1f} {b['late']:6.0%}"
              f"  {m['ms']:14.1f} {m['worst']:7.1f}  {m['gaps']:3}/{m['blocks']}")
    print("\ndone: from a frame's start to its completion; late: over 16.7 ms or skipped.")
    print("The model needs to stay under 40 ms per frame, with 0 gaps.")
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    name = re.sub(r"\W+", "-", result["chip"].lower())
    path = out / f"contention-{name}-{args.model}.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
