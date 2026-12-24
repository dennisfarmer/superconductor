"""The HTTP server: every endpoint of server.composer as POST /function/<name>.

Each takes a JSON body of its arguments and returns {"ok": true, "data": {"result": ...}}.
The endpoints are plain `def`, so FastAPI runs them in its threadpool and a slow call
doesn't block the event loop; one lock serves them one at a time, and the session is
saved after each.

    python -m server.app --port 9103 [--local]
"""

import argparse
import inspect
import os
import signal
import threading
from pathlib import Path
from typing import Any, Callable, Generic, TypeVar, get_type_hints

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, create_model

from server import composer
from server.engine_client import kill_engine, stop_engine

DIST = Path(__file__).resolve().parent.parent / "client" / "dist"

T = TypeVar("T")


class Result(BaseModel, Generic[T]):
    result: T


class Envelope(BaseModel, Generic[T]):
    ok: bool = True
    data: Result[T]


app = FastAPI(title="SuperConductor Composer")
_lock = threading.Lock()
_server: uvicorn.Server | None = None


def shutdown_app() -> dict[str, Any]:
    """Close the app from the page: ask the audio engine to exit, and kill it
    if it hasn't within a few seconds; then this app server exits (through uvicorn's
    exit path, or at once if that hangs). The server stops a moment after this reply,
    so the page receives it."""
    engine_stopped = stop_engine(timeout_s=5.0) or kill_engine()
    threading.Timer(0.4, _stop_server).start()
    # a request or thread that keeps uvicorn from finishing must not keep the app running
    threading.Timer(4.0, lambda: os._exit(0)).start()
    return {"engine_stopped": engine_stopped}


def _stop_server() -> None:
    """Tell this process's uvicorn server to shut down gracefully, as Ctrl-C would."""
    if _server is not None:
        _server.should_exit = True
    else:
        # started by the uvicorn CLI (make dev): its own SIGINT handler exits gracefully
        signal.raise_signal(signal.SIGINT)


ENDPOINTS: list[Callable[..., Any]] = [
    composer.get_state, composer.set_extended, composer.set_key, composer.set_tempo, composer.set_texture,
    composer.set_drums, composer.set_llm, composer.set_synth, composer.set_style_layers, composer.explore,
    composer.add_path, composer.undo, composer.clear_progression, composer.describe, composer.add_chords,
    composer.restart_engine, shutdown_app, composer.set_loop, composer.add_option, composer.commit_progression,
    composer.rename_saved, composer.delete_saved, composer.resume_saved, composer.remove_step, composer.drop_step,
    composer.replace_step, composer.swap_step, composer.get_composer, composer.set_composer,
]


def route(fn: Callable[..., Any]) -> None:
    """POST /function/<name>: a request model from fn's arguments, the envelope around its result."""
    hints = get_type_hints(fn)
    params = inspect.signature(fn).parameters
    camel = "".join(w.capitalize() for w in fn.__name__.split("_"))
    Args = create_model(
        f"{camel}Args",
        **{n: (hints[n], ... if p.default is p.empty else p.default) for n, p in params.items()},
    )

    def endpoint(args: Args) -> Envelope[hints["return"]]:  # type: ignore[valid-type]
        with _lock:
            try:
                result = fn(**{n: getattr(args, n) for n in params})
            finally:
                composer.save_session()
        return {"ok": True, "data": {"result": result}}

    if not any(p.default is p.empty for p in params.values()):
        # nothing required: the body may be left out
        endpoint.__defaults__ = (Args(),)
    endpoint.__name__ = fn.__name__
    app.post(f"/function/{fn.__name__}", summary=(fn.__doc__ or "").split("\n")[0] or None)(endpoint)


for _fn in ENDPOINTS:
    route(_fn)


@app.exception_handler(Exception)
def failed(request: Any, exc: Exception) -> JSONResponse:
    return JSONResponse({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status_code=500)


@app.get("/healthz")
def healthz() -> dict[str, bool]:
    return {"ok": True}


if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="client")


def main() -> None:
    global _server
    ap = argparse.ArgumentParser(description="SuperConductor Composer server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=9103)
    ap.add_argument("--local", action="store_true",
                    help="local mode: the engine runs Magenta itself (make run-local); default: SuperConductor sink")
    a = ap.parse_args()
    composer.LOCAL = a.local
    # 0.0.0.0 is the bind address; the page you open is the loopback one.
    shown = "127.0.0.1" if a.host in ("0.0.0.0", "::") else a.host
    print(f"SuperConductor Composer at http://{shown}:{a.port}", flush=True)
    _server = uvicorn.Server(uvicorn.Config(app, host=a.host, port=a.port))
    _server.run()


if __name__ == "__main__":
    main()
