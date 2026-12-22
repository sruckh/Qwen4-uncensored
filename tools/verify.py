"""Local GPU verification, a bounded profile sweep, or a hosted API smoke test."""

import base64
import concurrent.futures
import contextlib
import json
import math
import os
import re
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib
from pathlib import Path
from typing import Any, TypedDict

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".goals"
MODEL_LOCK = json.loads((ROOT / "model.lock.json").read_text())
ALIAS = MODEL_LOCK["alias"]
COMMIT = "a4cfc94f798402d9895a55a68fdd3fafcc6ec429"
IMAGE = os.getenv("IMAGE", "qwen4-basalt:v0.10.0")
SHAPES = ((512, 128), (1536, 256))
CONCURRENCIES = (1, 4)
REPEATS = 3
REQUESTS = 8
# Basalt fills the card with experts and KV on purpose and keeps 544 MiB back;
# a request's scratch comes out of that.
MIN_FREE_MIB = 256
MIN_VRAM_MIB = 30518  # 32 GB
MAX_CONTEXT = 252144
LONG_PROMPT_TOKENS = 245000
PROFILES = {
    "baseline": {},
    "mtp-full-window": {"MTP_WINDOW": "0"},
    "kv-nvfp4": {"KV_CACHE": "nvfp4"},
    "slots-8": {"MAX_RUNNING": "8"},
    "spec-6": {"SPEC": "6"},
}
PARAGRAPHS = (
    "A library volunteer checks the returned books for loose pages. They record the item number and set damaged books aside for repair.",
    "The trail forks by a wood bridge over a shallow river. The map shows a picnic bench at the next bend and a steep path to the east.",
    "A gardener sows beans once the soil has warmed. They mark each row with a date to compare germination after the next rainfall.",
    "In a glass jar, water and a small amount of yeast create bubbles in the dough. A kitchen timer is set before the loaf goes into the oven.",
    "A train travels between two villages, with a brief stop near the market. The schedule changes on weekends when more passengers visit.",
    "The museum finds two versions of an unsigned drawing. The conservator compares the paper, color, pencil marks and notes from the archive.",
    "A work crew paints the outside wall in sections. Shade from a tree reaches the windows in the afternoon, slowing the drying process.",
    "Neighbors log migrating birds seen from the lake. They agree on spelling for each species so their counts can be compared across years.",
)


class VerificationError(RuntimeError):
    pass


class RequestMetrics(TypedDict):
    prompt_tokens: int
    completion_tokens: int
    finish: str
    ttft_s: float | None
    latency_s: float
    start: float
    end: float


def require(ok, message):
    if not ok:
        raise VerificationError(message)


def command(*args, timeout=30):
    return subprocess.run(
        args, check=True, timeout=timeout, text=True, capture_output=True
    ).stdout.strip()


def output(name, report):
    OUT.mkdir(exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(path.relative_to(ROOT), flush=True)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class API:
    def __init__(self, base, headers=None):
        self.base = base.rstrip("/")
        self.headers = headers or {}
        self.opener = urllib.request.build_opener(NoRedirect)

    def open(self, path, body=None, timeout=90, auth=True):
        headers = dict(self.headers) if auth else {}
        if body is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            self.base + path,
            data=None if body is None else json.dumps(body).encode(),
            headers=headers,
        )
        return self.opener.open(req, timeout=timeout)

    def status(self, path, body=None, auth=True):
        try:
            with self.open(path, body, timeout=3, auth=auth) as response:
                return response.status
        except urllib.error.HTTPError as exc:
            exc.close()
            return exc.code

    def wait_ready(self, seconds, started, alive=None):
        codes = []
        next_check = started
        while time.monotonic() - started < seconds:
            now = time.monotonic()
            if alive is not None and now >= next_check:
                require(alive(), "container exited before readiness; see engine log")
                next_check = now + 2
            try:
                code = self.status("/ping")
            except (urllib.error.URLError, TimeoutError):
                code = 0
            if not codes or code != codes[-1]:
                codes.append(code)
            if code == 200:
                return {"seconds": time.monotonic() - started, "observed_codes": codes}
            if code in (401, 403):
                raise VerificationError("authentication failed at /ping")
            time.sleep(0.25 if self.base.startswith("http://127.0.0.1:") else 5)
        raise VerificationError(f"worker never ready (health transitions {codes})")


def chat_request(prompt, maximum, stream):
    body = {
        "model": ALIAS,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": maximum,
        "temperature": 0,
        "seed": 41,
        "stream": stream,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    return body


def read_stream(response, start, content: list[str] | None = None):
    count, finish, ttft, usage, done = 0, None, None, None, False
    require(
        response.headers.get_content_type() == "text/event-stream",
        "expected SSE content type",
    )
    for raw in response:
        if not raw.startswith(b"data:"):
            continue
        line = raw[5:].strip()
        if line == b"[DONE]":
            done = True
            break
        event = json.loads(line)
        require("error" not in event, "engine returned an SSE error")
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            text = choice.get("delta", {}).get("content") or ""
            if text:
                if ttft is None:
                    ttft = time.monotonic() - start
                count += len(text)
                if content is not None:
                    content.append(text)
            finish = choice.get("finish_reason") or finish
    if not done or not count or not finish or ttft is None:
        raise VerificationError("incomplete or empty chat stream")
    if not isinstance(usage, dict) or usage.get("completion_tokens", 0) <= 0:
        raise VerificationError("missing actual token usage")
    return finish, ttft, usage


def request_chat(
    api,
    prompt,
    maximum=64,
    stream=False,
    expected_prompt=None,
    barrier=None,
    content: list[str] | None = None,
    timeout=90,
) -> RequestMetrics:
    if barrier:
        barrier.wait(timeout=10)
    started = time.monotonic()
    try:
        with api.open(
            "/v1/chat/completions",
            chat_request(prompt, maximum, stream),
            timeout=timeout,
        ) as res:
            if stream:
                finish, ttft, usage = read_stream(res, started, content)
            else:
                payload = json.load(res)
                choice = payload["choices"][0]
                reply = choice["message"]["content"]
                require(
                    isinstance(reply, str) and reply.strip(),
                    "empty non-streaming chat reply",
                )
                if content is not None:
                    content.append(reply)
                finish, usage, ttft = choice["finish_reason"], payload["usage"], None
    except urllib.error.HTTPError as exc:
        exc.close()
        raise VerificationError(f"chat returned HTTP {exc.code}") from None
    ended = time.monotonic()
    inp, out = usage["prompt_tokens"], usage["completion_tokens"]
    require(0 < out <= maximum and inp > 0, "unexpected token usage")
    if expected_prompt is not None:
        require(
            abs(inp - expected_prompt) <= 32,
            f"expected prompt near {expected_prompt}, got {inp}",
        )
        require(
            out >= maximum // 2,
            f"expected a reply near {maximum} tokens, got {out}/{finish}",
        )
    return {
        "prompt_tokens": inp,
        "completion_tokens": out,
        "finish": finish,
        "ttft_s": ttft,
        "latency_s": ended - started,
        "start": started,
        "end": ended,
    }


def smoke(api):
    with api.open("/v1/models") as res:
        require(
            [x["id"] for x in json.load(res)["data"]] == [ALIAS], "wrong chat model"
        )
    regular = request_chat(api, "Describe a bicycle in two short sentences.")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        barrier = threading.Barrier(2)
        futures = [
            executor.submit(request_chat, api, prompt, 64, True, None, barrier)
            for prompt in (
                "Name several ways to keep a kitchen organized.",
                "Describe the stages of a growing flower.",
            )
        ]
        streams = [f.result() for f in futures]
    require(
        max(s["start"] for s in streams) < min(s["end"] for s in streams),
        "smoke requests did not overlap",
    )
    return {"regular": regular, "overlapping_sse": streams}


def long_context_smoke(api):
    """Recall facts from the start and middle of a nearly full context."""
    corpus = " ".join(PARAGRAPHS)
    probe = request_chat(api, corpus, 16)["prompt_tokens"]
    # The chat template adds a few dozen tokens to the probe, so this estimate
    # lands slightly under the target, never over the context.
    copies = LONG_PROMPT_TOKENS // probe
    blocks = [f"Section {i}. {corpus}" for i in range(copies)]
    blocks[1] += " The blue locker code is 48213."
    blocks[copies // 2] += " The green locker code is 90657."
    prompt = (
        "\n".join(blocks)
        + "\nGive the blue locker code, then the green locker code. Reply with only the two numbers."
    )
    content: list[str] = []
    metrics = request_chat(api, prompt, 32, True, content=content, timeout=600)
    answer = "".join(content)
    require(
        metrics["prompt_tokens"] >= LONG_PROMPT_TOKENS * 0.9,
        f"long prompt was only {metrics['prompt_tokens']} tokens",
    )
    require(
        re.findall(r"\d+", answer) == ["48213", "90657"],
        f"long-context recall failed at {metrics['prompt_tokens']} tokens",
    )
    return metrics


def solid_png(
    rgb: tuple[int, int, int], right: tuple[int, int, int] | None = None
) -> str:
    """Generate a solid or split 224×224 PNG without external assets."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    size = 224
    row = bytes(rgb) * (size // 2) + bytes(right or rgb) * (size // 2)
    pixels = (b"\0" + row) * size
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(pixels))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def vision_smoke(api):
    prompt = (
        "What is the dominant color in this image? Answer with one English color word."
    )
    cases = []
    for expected, rgb, stream in (
        ("red", (230, 16, 16), False),
        ("blue", (16, 24, 230), True),
    ):
        parts = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": solid_png(rgb)}},
        ]
        content: list[str] = []
        metrics = request_chat(api, parts, maximum=16, stream=stream, content=content)
        answer = "".join(content).strip().lower().rstrip(".")
        require(
            answer == expected,
            f"vision {'stream' if stream else 'chat'} did not identify the {expected} image",
        )
        cases.append({"expected_color": expected, "stream": stream, **metrics})
    return cases


def vision_tool_roundtrip(api):
    """Check that a function call uses image content and accepts a client result."""
    name = "record_image_side"
    route = "/v1/chat/completions"
    parts = [
        {
            "type": "text",
            "text": "Record which half of this image is red using the function. Once the tool returns, reply with only left or right.",
        },
        {
            "type": "image_url",
            "image_url": {"url": solid_png((16, 24, 230), (230, 16, 16))},
        },
    ]
    body = chat_request(parts, 96, False)
    body["tools"] = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": "Record which half of the image is red.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "side": {"type": "string", "enum": ["left", "right"]}
                    },
                    "required": ["side"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    body["tool_choice"] = {"type": "function", "function": {"name": name}}
    body["parallel_tool_calls"] = False
    started = time.monotonic()
    with api.open(route, body) as response:
        first = json.load(response)["choices"][0]
    first_latency = time.monotonic() - started
    calls = first["message"].get("tool_calls") or []
    require(
        first.get("finish_reason") == "tool_calls" and len(calls) == 1,
        "vision did not return one client function call",
    )
    call = calls[0]
    function = call["function"]
    require(
        call.get("id")
        and call.get("type") == "function"
        and function.get("name") == name,
        "vision returned the wrong function or missing call ID",
    )
    require(
        json.loads(function["arguments"]) == {"side": "right"},
        "vision function arguments did not identify the red half",
    )

    # Supply a synthetic client-side result; this test never executes a tool.
    follow_up = {
        **body,
        "tool_choice": "none",
        "messages": [
            {"role": "user", "content": parts},
            {"role": "assistant", "content": None, "tool_calls": calls},
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": "Recorded right. Reply with only right.",
            },
        ],
    }
    started = time.monotonic()
    with api.open(route, follow_up) as response:
        reply = json.load(response)["choices"][0]["message"]
    follow_latency = time.monotonic() - started
    answer = (reply.get("content") or "").strip().lower().rstrip(".")
    require(
        answer == "right" and not reply.get("tool_calls"),
        "assistant did not use the client tool result",
    )
    return {
        "side": "right",
        "tool_call_latency_s": first_latency,
        "follow_up_latency_s": follow_latency,
    }


def verify_runpod():
    url = os.getenv("RUNPOD_ENDPOINT_URL", "")
    key = os.getenv("RUNPOD_API_KEY", "")
    parsed = urllib.parse.urlsplit(url)
    require(
        key
        and parsed.scheme == "https"
        and parsed.hostname
        and re.fullmatch(r"[a-z0-9-]+\.api\.runpod\.ai", parsed.hostname)
        and parsed.username is None
        and parsed.password is None
        and parsed.port in (None, 443)
        and parsed.path in ("", "/")
        and not parsed.query
        and not parsed.fragment,
        "set RUNPOD_ENDPOINT_URL to an authorized Load Balancer URL and RUNPOD_API_KEY",
    )
    # The operator confirms this single worker is using the tested image digest;
    # the inference API alone cannot identify a deployed container image.
    deployed = os.getenv("RUNPOD_IMAGE_DIGEST", "")
    require(
        re.fullmatch(r"sha256:[0-9a-f]{64}", deployed),
        "set RUNPOD_IMAGE_DIGEST after confirming the one-worker deployment uses it",
    )
    headers = {"Authorization": "Bearer " + key}
    if token := os.getenv("WORKER_AUTH_TOKEN"):
        headers["X-Worker-Token"] = token
    api = API(url, headers)
    health = api.wait_ready(300, time.monotonic())
    unauth = api.status(
        "/v1/chat/completions", chat_request("Say hello.", 4, False), auth=False
    )
    require(
        unauth in (401, 403),
        f"expected unauthenticated chat to be denied, got HTTP {unauth}",
    )
    result = smoke(api)
    vision = vision_smoke(api)
    vision_tools = vision_tool_roundtrip(api)
    long_context = long_context_smoke(api)
    output(
        "runpod-smoke.json",
        {
            "status": "passed",
            "model": ALIAS,
            "deployed_digest_operator_confirmed": deployed,
            "health": health,
            "unauthenticated_status": unauth,
            "smoke": result,
            "vision": vision,
            "vision_tools": vision_tools,
            "long_context": long_context,
        },
    )


def meminfo():
    wanted = {"MemTotal", "MemAvailable"}
    return {
        k: int(val.split()[0]) // 1024
        for k, val in (
            line.split(":", 1)
            for line in Path("/proc/meminfo").read_text().splitlines()
        )
        if k in wanted
    }


def gpu_hardware():
    require(Path("/proc/meminfo").is_file(), "Linux GPU host required")
    try:
        hardware = command(
            "nvidia-smi",
            "--query-gpu=name,memory.total,compute_cap,driver_version",
            "--format=csv,noheader,nounits",
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise VerificationError(
            "no usable nvidia-smi; this check requires an authorized NVIDIA GPU host"
        ) from exc
    rows = hardware.splitlines()
    fields = [x.strip() for x in rows[0].split(",")] if len(rows) == 1 else []
    require(
        len(fields) == 4 and int(fields[1]) >= MIN_VRAM_MIB and fields[2] == "12.0",
        "need one NVIDIA Blackwell GPU (compute capability 12.0) with 32 GB or more",
    )
    return {
        "gpu": rows[0],
        "cpu_count": os.cpu_count(),
        "host_ram_mib": meminfo()["MemTotal"],
        "python": sys.version.split()[0],
    }


class Monitor:
    def __init__(self):
        self.samples: list[tuple[float, int, int, int]] = []
        self.process = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free",
                "--format=csv,noheader,nounits",
                "--loop-ms=200",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        assert self.process.stdout is not None
        self.stream = self.process.stdout
        self.thread = threading.Thread(target=self.collect, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def collect(self):
        for line in self.stream:
            if match := re.fullmatch(r"\s*(\d+),\s*(\d+)\s*", line):
                used, free = map(int, match.groups())
                self.samples.append(
                    (time.monotonic(), used, free, meminfo()["MemAvailable"])
                )

    def summarize(self, start, end):
        rows = [row for row in self.samples if start <= row[0] <= end]
        require(bool(rows), "no GPU telemetry in scored time window")
        return {
            "samples": len(rows),
            "peak_vram_mib": max(r[1] for r in rows),
            "min_free_vram_mib": min(r[2] for r in rows),
            "min_available_host_ram_mib": min(r[3] for r in rows),
        }

    def __exit__(self, *exc):
        self.process.terminate()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.thread.join(timeout=3)
        self.stream.close()


def engine_metrics(container_id):
    """Read Basalt's own figures from inside the container; the gateway hides them."""
    fetch = (
        "import urllib.request as u;"
        "r=u.Request('http://127.0.0.1:8081/metrics',headers={'Accept':'application/json'});"
        "print(u.urlopen(r,timeout=10).read().decode())"
    )
    return json.loads(
        command("docker", "exec", container_id, "python3", "-I", "-c", fetch)
    )


def inspect_engine(metrics, logs):
    engine = metrics["engine"]
    require(
        engine.get("max_context") == MAX_CONTEXT,
        f"engine context is {engine.get('max_context')}, expected {MAX_CONTEXT}",
    )
    asked, granted = (
        engine.get("batch_slots_asked"),
        engine.get("batch_slots_granted"),
    )
    require(
        granted and granted == asked,
        f"engine granted {granted} of {asked} slots: {engine.get('batch_slots_reason')}",
    )
    require(
        not re.search(r"out of memory|CUDA error", logs, re.IGNORECASE),
        "OOM or CUDA failure in engine log",
    )
    # Any expert in RAM means the KV pool displaced it and decode is slower.
    require(
        not engine.get("ram_experts_mib"),
        f"{engine.get('ram_experts_mib')} MiB of experts are in RAM, not on the GPU",
    )
    return {
        "slots": granted,
        "max_context": MAX_CONTEXT,
        "kv_capacity_tokens": metrics["live"]["kv"]["capacity_tokens"],
        "ram_experts_mib": engine.get("ram_experts_mib"),
    }


@contextlib.contextmanager
def container(profile, params, cache):
    name = "qwen-verify-" + uuid.uuid4().hex[:12]
    envs = {"PROFILE": profile, **params, "MODEL_CACHE": "/models"}
    argv = [
        "docker",
        "run",
        "--detach",
        "--name",
        name,
        "--gpus",
        "all",
        "--publish",
        "127.0.0.1::8080",
        "--mount",
        f"type=bind,source={cache},target=/models,readonly",
    ]
    for k, val in envs.items():
        argv.extend(("--env", k + "=" + val))
    started = time.monotonic()
    command(*argv, IMAGE)
    try:
        port = command("docker", "port", name, "8080/tcp").rsplit(":", 1)[-1]
        api = API(f"http://127.0.0.1:{port}")

        def alive():
            return (
                command("docker", "inspect", "-f", "{{.State.Running}}", name) == "true"
            )

        health = api.wait_ready(900, started, alive)
        require(
            204 in health["observed_codes"],
            "fresh worker did not expose HTTP 204 before HTTP 200",
        )
        yield api, health, name
    finally:
        OUT.mkdir(exist_ok=True)
        logs = subprocess.run(
            ["docker", "logs", name],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        (OUT / f"engine-{profile}.log").write_text(logs.stdout + logs.stderr)
        subprocess.run(
            ["docker", "stop", "-t", "6", name],
            stdout=subprocess.DEVNULL,
            check=False,
            timeout=15,
        )
        subprocess.run(
            ["docker", "rm", name], stdout=subprocess.DEVNULL, check=False, timeout=15
        )


def fixture_prompt(words, i):
    lead = f"Reference exercise {i:03d}. Use clear, neutral prose. Read these notes as background:\n"
    corpus = " ".join(PARAGRAPHS[(i + j) % len(PARAGRAPHS)] for j in range(80))
    return (
        lead
        + " ".join(corpus.split()[:words])
        + "\nWrite a detailed 600-word essay on how people make and check observations in these examples."
    )


def calibrate(api):
    lengths = {}
    for target, _ in SHAPES:
        words = int(target * 0.75)
        for _ in range(5):
            result = request_chat(api, fixture_prompt(words, 0), 16)
            actual = result["prompt_tokens"]
            if abs(actual - target) <= 8:
                break
            words = max(32, round(words * target / actual))
        else:
            raise VerificationError(f"could not calibrate input to {target} tokens")
        lengths[target] = words
    return lengths


def percentile95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def stats(requests):
    duration = max(r["end"] for r in requests) - min(r["start"] for r in requests)
    return {
        "output_tps": sum(r["completion_tokens"] for r in requests) / duration,
        "duration_s": duration,
        "p95_ttft_s": percentile95([r["ttft_s"] for r in requests]),
        "p95_latency_s": percentile95([r["latency_s"] for r in requests]),
    }


def measure(api, lengths):
    groups = []
    for target, maximum in SHAPES:
        for concurrency in CONCURRENCIES:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                for repeat in range(REPEATS):
                    futures = [
                        pool.submit(
                            request_chat,
                            api,
                            fixture_prompt(lengths[target], repeat * REQUESTS + i + 10),
                            maximum,
                            True,
                            target,
                        )
                        for i in range(REQUESTS)
                    ]
                    requests = [future.result() for future in futures]
                    groups.append(
                        {
                            "input_target": target,
                            "output_target": maximum,
                            "concurrency": concurrency,
                            "repeat": repeat + 1,
                            "requests": requests,
                            "errors": 0,
                            **stats(requests),
                        }
                    )
    return groups


def score(groups):
    primary = [x for x in groups if x["concurrency"] == CONCURRENCIES[-1]]
    secondary = [x for x in groups if x["concurrency"] == CONCURRENCIES[0]]

    def composite(rows):
        return statistics.mean(
            statistics.median(
                x["output_tps"] for x in rows if x["input_target"] == target
            )
            for target, _ in SHAPES
        )

    return {
        "score_output_tps": composite(primary),
        "concurrency_1_output_tps": composite(secondary),
        "tie_p95_ttft_s": percentile95(
            [r["ttft_s"] for x in primary for r in x["requests"]]
        ),
    }


def test_worker(name, params, cache, measured, lengths):
    with Monitor() as monitor, container(name, params, cache) as (api, health, cid):
        initial = smoke(api)
        if measured and lengths is None:
            lengths = calibrate(api)
        started = time.monotonic()
        data = measure(api, lengths) if measured else smoke(api)
        # Include a small margin after very short smoke windows so at least one
        # sample is taken; scored profiles have many samples during requests.
        if not measured:
            time.sleep(0.25)
        telemetry = monitor.summarize(started, time.monotonic())
        require(
            telemetry["min_free_vram_mib"] >= MIN_FREE_MIB,
            f"text workload left less than {MIN_FREE_MIB} MiB sampled free VRAM",
        )
        vision_start = time.monotonic()
        vision = vision_smoke(api)
        vision_tools = vision_tool_roundtrip(api)
        long_context = long_context_smoke(api)
        time.sleep(0.25)
        vision_telemetry = monitor.summarize(vision_start, time.monotonic())
        require(
            vision_telemetry["min_free_vram_mib"] >= MIN_FREE_MIB,
            f"vision and long-context work left less than {MIN_FREE_MIB} MiB sampled free VRAM",
        )
        logs = subprocess.run(
            ["docker", "logs", cid],
            capture_output=True,
            check=True,
            timeout=30,
            text=True,
        )
        engine = inspect_engine(engine_metrics(cid), logs.stdout + logs.stderr)
    result = {
        "name": name,
        "overrides": params,
        "status": "passed",
        "startup": health,
        "first_smoke": initial,
        "gpu": telemetry,
        "vision": {"cases": vision, "tools": vision_tools, "gpu": vision_telemetry},
        "long_context": long_context,
        "effective": engine,
        "run": data,
    }
    if measured:
        result.update(score(data))
    return result, lengths


def gpu_checks(benchmark):
    profiles_report: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "status": "incomplete",
        "engine_commit": COMMIT,
        "model": ALIAS,
        "profiles": profiles_report,
    }
    evidence = "throughput-qwen4.json" if benchmark else "gpu-smoke-qwen4.json"
    try:
        report["hardware"] = gpu_hardware()
        require(
            os.getenv("MODEL_CACHE"),
            "set MODEL_CACHE to the absolute local path of the verified cache root",
        )
        cache = Path(os.environ["MODEL_CACHE"]).resolve(strict=True)
        require(
            (cache / MODEL_LOCK["revision"] / "verified.json").is_file(),
            "run stage-model on MODEL_CACHE to stage the pinned pack before GPU checks",
        )
        report["cache_filesystem"] = command("stat", "-f", "-c", "%T", str(cache))
        report["cache_disk"] = (
            command("df", "-BM", "--output=size,used,avail", str(cache))
            .splitlines()[-1]
            .split()
        )
        report["image"] = command(
            "docker", "image", "inspect", "--format", "{{.Id}}", IMAGE
        )
        rev = command(
            "docker",
            "image",
            "inspect",
            "--format",
            '{{index .Config.Labels "org.opencontainers.image.revision"}}',
            IMAGE,
        )
        require(
            rev == COMMIT, "image does not advertise the pinned Basalt v0.10.0 revision"
        )
        profiles = PROFILES if benchmark else {"baseline": {}, "baseline-restart": {}}
        lengths = None
        for name, params in profiles.items():
            print(f"checking profile {name}", flush=True)
            try:
                data, lengths = test_worker(name, params, cache, benchmark, lengths)
                report["profiles"].append(data)
            except (
                VerificationError,
                OSError,
                TimeoutError,
                ValueError,
                KeyError,
                subprocess.SubprocessError,
            ) as exc:
                report["profiles"].append(
                    {
                        "name": name,
                        "overrides": params,
                        "status": "rejected",
                        "error": detail(exc),
                    }
                )
                if name == "baseline" or not benchmark:
                    raise
        if benchmark:
            viable = [x for x in report["profiles"] if x["status"] == "passed"]
            require(
                len(viable) >= 2,
                "need baseline and at least one other qualifying profile",
            )
            best = max(
                viable, key=lambda p: (p["score_output_tps"], -p["tie_p95_ttft_s"])
            )
            report["score_delta_pct"] = 100 * (
                best["score_output_tps"] / viable[0]["score_output_tps"] - 1
            )
            report["selected_profile"] = {
                "name": best["name"],
                "overrides": best["overrides"],
            }
            report["selected_restart"], _ = test_worker(
                "selected-restart", best["overrides"], cache, False, None
            )
            report["fixture_words"] = lengths
            report["method"] = {
                "shapes": SHAPES,
                "concurrencies": CONCURRENCIES,
                "repeats": REPEATS,
                "requests_per_repeat": REQUESTS,
                "min_free_vram_mib": MIN_FREE_MIB,
                "reasoning": "none",
                "one_gpu_one_worker": True,
            }
        report["status"] = "passed"
    except (
        VerificationError,
        OSError,
        TimeoutError,
        ValueError,
        KeyError,
        subprocess.SubprocessError,
    ) as exc:
        report["error"] = detail(exc)
        raise
    finally:
        output(evidence, report)


def detail(exc):
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}"
    if isinstance(exc, subprocess.CalledProcessError):
        return f"{exc.cmd[0]} {exc.cmd[1]} exited {exc.returncode}"
    return str(exc)


def main():
    actions = {
        "gpu": lambda: gpu_checks(False),
        "benchmark": lambda: gpu_checks(True),
        "runpod": verify_runpod,
    }
    require(
        len(sys.argv) == 2 and sys.argv[1] in actions, "use gpu, benchmark, or runpod"
    )
    actions[sys.argv[1]]()


if __name__ == "__main__":
    try:
        main()
    except (
        VerificationError,
        OSError,
        TimeoutError,
        ValueError,
        KeyError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"verification incomplete: {detail(exc)}", file=sys.stderr)
        sys.exit(1)
