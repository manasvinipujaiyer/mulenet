"""A small client for a local Ollama server, and a sampler for the server's memory.

Standard library only. Every request is built here, so the settings that matter (temperature 0,
a fixed seed, thinking off, the output format) are in one place and one test. Nothing here reads a
label, a pattern file or the answer key.
"""

import functools
import json
import subprocess
import threading
import time
import urllib.request

HOST = "http://localhost:11434"
TIMEOUT_SECONDS = 900


def request(path: str, body: dict | None = None, host: str = HOST, timeout: float = 30) -> dict:
    """GET (no body) or POST (a JSON body) to the server and return the JSON reply."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    call = urllib.request.Request(
        host + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if body is None else "POST",
    )
    with urllib.request.urlopen(call, timeout=timeout) as reply:
        return json.loads(reply.read())


@functools.cache
def thinking_supported(model: str, host: str = HOST) -> bool:
    """Whether the model reports a ``thinking`` capability (``/api/show``)."""
    return "thinking" in request("/api/show", {"model": model}, host).get("capabilities", [])


def chat(
    messages: list[dict],
    model: str,
    options: dict,
    keep_alive: str | int | None = None,
    host: str = HOST,
    format: str | dict = "json",
) -> dict:
    """One non-streaming chat request in JSON mode with thinking off.

    ``think`` is set to false through Ollama's own request field, not only in the prompt, for a
    model that reports a thinking capability. For a model with none, the field is left out: there
    is no thinking to turn off. By default ``format`` is the plain ``"json"`` mode: the server
    forces valid JSON syntax but not our schema. A JSON schema asks the server to follow it.
    """
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "format": format,
        "options": options,
    }
    if thinking_supported(model, host):
        body["think"] = False
    if keep_alive is not None:
        body["keep_alive"] = keep_alive
    return request("/api/chat", body, host, TIMEOUT_SECONDS)


def full_tag(model: str) -> str:
    """The tag Ollama reports: a name with no tag is ``name:latest``."""
    return model if ":" in model else f"{model}:latest"


def installed_digest(model: str, host: str = HOST) -> str | None:
    """The full digest of an installed model, or ``None`` if it is not installed."""
    for entry in request("/api/tags", None, host).get("models", []):
        if full_tag(model) in (entry.get("name"), entry.get("model")):
            return entry.get("digest")
    return None


def loaded_models(host: str = HOST) -> list[dict]:
    """The models Ollama holds in memory now, with ``size`` and ``size_vram`` in bytes."""
    return request("/api/ps", None, host).get("models", [])


def server_rss_mib(ps_output: str) -> float:
    """Resident memory in MiB of every process whose command contains "ollama".

    ``ps_output`` is the output of ``ps -axo rss=,comm=`` (RSS in KiB).
    """
    total_kib = 0
    for line in ps_output.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0].isdigit() and "ollama" in parts[1].lower():
            total_kib += int(parts[0])
    return total_kib / 1024


def sample_server_rss_mib() -> float:
    out = subprocess.run(
        ["ps", "-axo", "rss=,comm="], capture_output=True, text=True, check=True
    ).stdout
    return server_rss_mib(out)


class MemorySampler:
    """Polls the Ollama server's resident memory in a thread and keeps the highest value."""

    def __init__(self, interval: float = 0.5, sample=sample_server_rss_mib):
        self.interval, self.sample, self.peak_mib = interval, sample, 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak_mib = max(self.peak_mib, self.sample())
            time.sleep(self.interval)

    def __enter__(self) -> "MemorySampler":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self.peak_mib = max(self.peak_mib, self.sample())
