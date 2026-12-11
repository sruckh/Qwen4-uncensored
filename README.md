# Qwen4 on Runpod Serverless

**Serve Qwen4 text and vision chat through an OpenAI-compatible API.** One Runpod Load Balancer routes requests to one CUDA llama.cpp process per worker, where concurrent requests can share a batch.

`Qwen4-35B-A3B-Uncensored-AD-Q5_K_M` · **llama.cpp v1.1.1** · **One 24 GB-class GPU per worker**

[Quick start](#quick-start) · [Runpod setup](#runpod-setup) · [API examples](#api-examples) · [Verification](#verification-and-tuning)

> [!NOTE]
> **Runpod startup, text chat, and image description have been verified with a live client.** The bundled defaults are a starting point, not a measured throughput profile.

## How requests flow

```mermaid
flowchart TD
    client["OpenAI client"] --> edge["Runpod Load Balancer"]
    edge --> gateway
    subgraph worker ["One 24 GB-class GPU worker"]
        gateway["Gateway · port 8080"] --> engine["llama.cpp v1.1.1"]
    end
    engine -.-> cache["Verified shards + F16 projector"]
```

The gateway handles readiness and request validation; llama.cpp generates responses and streams them back through the same connection. On startup the worker checks Runpod's managed Hugging Face cache first, then a verified local cache. Direct downloads are off unless you enable them.

## Quick start

Use Linux amd64, Docker with the NVIDIA Container Toolkit, a CUDA 12.8-compatible driver, and one visible 24 GB-class NVIDIA GPU. For a first qualification, plan for **64 GB host RAM** and **55 GB free on an SSD** for the model cache, in addition to Docker storage. These are starting provisions, not measured minimums.

### 1. Build the image

```sh
make check  # Go 1.26, Python 3, Ruff and Pyright; no GPU or model required
make build
export IMAGE=qwen4-runpod:v1.1.1
export MODEL_CACHE=/path/to/local-ssd/qwen-models
```

### 2. Stage the model for local tests

On Runpod, you can [use the managed model cache](#model-cache-and-bootstrap) instead. For local testing, create the cache outside the repository and make it writable to UID/GID `10001` for staging and readable to that UID for serving. [`model.lock.json`](model.lock.json) pins both shards and AtomicChat’s F16 vision projector by revision, size, and SHA-256. The three files total **44.55 GB** and are not bundled in the image.

```sh
docker run --rm --mount "type=bind,source=$MODEL_CACHE,target=/models" \
  "$IMAGE" stage-model --cache /models
```

Staging does not require a GPU. An existing verified text cache downloads **only the 0.90 GB projector**.

<details>
<summary>Import local files or audit a cache</summary>

Mount the directory containing the three files read-only at `/input` and add `--source /input` to `stage-model` to import without downloading.

```sh
docker run --rm --mount "type=bind,source=$MODEL_CACHE,target=/models,readonly" \
  "$IMAGE" verify-model --cache /models
```

The weight shards live under `<cache>/<revision>`; the projector lives under `<cache>/.vision/<revision>`. Each entry has a verification receipt. Worker startup checks the receipts and file metadata; `verify-model` rehashes all three files. If an entry is damaged, stage to a new cache path instead of overwriting files used by a live worker.

</details>

### 3. Qualify on one GPU

```sh
make verify-gpu
make benchmark
```

These commands use the exported `IMAGE` and `MODEL_CACHE`, launch temporary local containers with a read-only cache, and write results under `.goals/`. See [what counts as a pass](#verification-and-tuning) before deploying.

## Runpod setup

1. Import this GitHub repository (branch `main`, root `Dockerfile`) or, if you manage the image yourself, deploy the verified image by its immutable digest.
2. Choose a **Load Balancing** endpoint, not a queued `/run` or `/runsync` endpoint. Select one compatible 24 GB GPU per worker. For initial verification, set active workers and maximum workers to **1**.
3. In Runpod's **Model** field, select `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` to use the managed cache. A separate volume isn't required when the managed cache has all three files. See [Model cache and bootstrap](#model-cache-and-bootstrap) for fallback options.
4. Expose **HTTP port `8080`** and set the health check path to **`/ping`**. Leave the container entrypoint alone and don't expose llama.cpp’s loopback port `8081`.

The image already supplies these values. You can set them explicitly in Runpod to match the endpoint configuration:

| Worker variable | Value |
| --- | --- |
| `PORT` | `8080` |
| `PORT_HEALTH` | `8080` |
| `HEALTH_CHECK_PATH` | `/ping` |
| `MODEL_CACHE` | `/runpod-volume/models` |

Keep Runpod authentication enabled. Set `RUNPOD_API_KEY` in the **client** environment, not the worker. `/ping` returns `204` while staging/loading, `200` when ready, and `503` when unavailable. Use bounded readiness retries after scale-to-zero and back off on `429`.

<details>
<summary>Optional worker settings</summary>

- **Extra authentication:** set `WORKER_AUTH_TOKEN` as a secret and send it as `X-Worker-Token` if the endpoint forwards that header. Neither credential is passed to llama.cpp.
- **Tuning:** see [`runpod.env.example`](runpod.env.example). Leave the starting settings alone until you have results on your target GPU.

</details>

### Model cache and bootstrap

The worker checks sources in this order:

1. **[Runpod managed cache](https://docs.runpod.io/serverless/endpoints/model-caching).** The worker discovers Hugging Face snapshots under `/runpod-volume/huggingface-cache/hub` (`HF_HUB_CACHE` overrides the path). It looks for the pinned revision first. Another cached revision is usable only if all three pinned files match their SHA-256 checksums. llama.cpp opens the two shards and projector directly from the snapshot. No extra copy or Hugging Face download is made. Runpod may cache all quantizations in the upstream repository; the worker only opens the three locked files.
2. **Verified volume.** If the managed cache isn't usable, the worker checks `MODEL_CACHE` for receipts under `models/<revision>` and `models/.vision/<revision>` when using the default path. If `MODEL_SOURCE_CACHE` is set, it can also copy from a pre-staged verified volume to local SSD. A separate Pod mounted to the same network volume typically stages files at `/workspace/models` for the worker to read at `/runpod-volume/models`.
3. **Opt-in worker download.** Set `MODEL_AUTO_STAGE=1` only if you want the worker to fetch missing pinned files directly from Hugging Face. Attach writable **persistent** storage at `MODEL_CACHE` with at least **55 GB free** for an empty cache. The Docker worker runs as UID/GID `10001`; that user needs write access for staging. No `HF_TOKEN` is needed by the worker for this public model. If Runpod needs a token for its managed Model feature, use the console's token field. A worker-side download may take longer and incur worker charges; it stays unready during bootstrap.

A managed cache hit is checked by SHA-256 on first use. A successful check saves a small receipt under `MODEL_BOOTSTRAP_STATE` (default: `$MODEL_CACHE/.bootstrap`) when that path is writable. Later workers skip hashing only if that receipt still matches the pinned files and their metadata. Managed cache files are not modified. If no writable receipt storage is available, a managed hit still works, but later workers may verify it again. Every worker still loads llama.cpp before becoming ready.

## API examples

- **OpenAI base URL:** `https://ENDPOINT_ID.api.runpod.ai/v1`
- **Chat endpoint:** `POST /v1/chat/completions`
- **Model discovery:** `GET /v1/models`

For this Load Balancer, use the endpoint subdomain rather than the shared `api.runpod.ai/v2/ENDPOINT_ID/openai/v1` URL used by Runpod's packaged vLLM endpoints. Existing Chat Completions clients can keep their SDK and change the base URL and model ID.

### Text chat

Set `RUNPOD_ENDPOINT_URL` to `https://ENDPOINT_ID.api.runpod.ai` (without `/v1`) and supply your Runpod API key in `RUNPOD_API_KEY`.

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url=os.environ["RUNPOD_ENDPOINT_URL"].rstrip("/") + "/v1",
    api_key=os.environ["RUNPOD_API_KEY"],
)

reply = client.chat.completions.create(
    model="Qwen4-35B-A3B-Uncensored-AD-Q5_K_M",
    messages=[{"role": "user", "content": "Why do shadows change length during the day?"}],
    max_tokens=128,
)
print(reply.choices[0].message.content)
```

### Image chat

Send typed parts in a `user` message to the same endpoint. Replace `BASE64_ENCODED_PNG` with encoded PNG bytes, or use `data:image/jpeg;base64,` for JPEG.

```json
{
  "model": "Qwen4-35B-A3B-Uncensored-AD-Q5_K_M",
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "What is shown in this image?"},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,BASE64_ENCODED_PNG"}}
    ]
  }],
  "max_tokens": 128,
  "stream": true
}
```

Set `stream: true` for server-sent events. For streaming token counts, also pass `"stream_options": {"include_usage": true}`. If you configured a worker token, add `X-Worker-Token` through the SDK’s `default_headers`.

| Limit | Value |
| --- | --- |
| Request body | 1 MiB text-only; 6 MiB with images |
| Images | Up to 2 inline PNG or JPEG images |
| Decoded size | 2 MiB per image |
| Dimensions | 4,096 pixels per side; 4,194,304 pixels combined |
| Baseline context | 8,192 tokens per slot, including text, images, tool definitions, and output |
| Output budget | 256 tokens when omitted; `max_tokens` / `max_completion_tokens` above the per-slot context is capped to `CONTEXT_PER_SLOT − 1`, not rejected |
| Default image budget | 1,024 tokens per image; configurable up to 2,048 |
| Concurrency | `2 × SLOTS` chat requests per worker (4 at baseline); more get `429` with `Retry-After: 1` |
| Timeouts | 20 s to receive the whole request, including the body; 10 min per request at the worker |

Other request rules enforced by the gateway:

- `model` must be exactly the alias returned by `/v1/models`.
- Send only one of `max_tokens` and `max_completion_tokens`; the value must be a positive integer.
- `n` must be `1`. `response_format` accepts `text` or `json_object` without a custom schema, and `modalities` accepts only `text`.
- Unrecognized fields, such as client metadata, are dropped before the request reaches llama.cpp. Top-level media fields (`image`, `audio`, `input`, and similar) are rejected rather than dropped.

Remote image URLs, local file paths, audio, video, `/v1/responses`, and `/v1/embeddings` are not supported.

### Client-managed function calling

You can send OpenAI Chat Completions `tools` of type `function` in the same request as an image. `tool_choice` accepts `auto`, `none`, `required`, or a named function. If the assistant returns `tool_calls`, the client can return the result as a `tool` message with the matching `tool_call_id`; keep the assistant's call in the conversation history. Streaming responses are passed through as SSE.

The worker does not execute tools. Built-in server tools and agent mode remain off. Only local JSON Schema references are allowed, and use plain-text response mode when tools are active.

## Verification and tuning

| Command | What it checks |
| --- | --- |
| `make check` | Offline lint, type checks, cache integrity, and HTTP contracts |
| `make verify-gpu` | Text and image inference, a vision-plus-tool round trip, overlapping text streams, and sampled VRAM headroom on one GPU |
| `make benchmark` | Text throughput at concurrency 1 and 2, with vision and function-call latency and VRAM recorded separately |
| `make verify-runpod` | Authenticated readiness, denial without auth, chat streaming, image answers, and a client tool round trip on an authorized hosted endpoint |

The smoke tests check different answers for red and blue images in regular and streamed chat. A separate case asks the model to locate the red half of an image, return that side in a function call, and accept a synthetic client result in a follow-up. AtomicChat has not qualified vision with these edited weights. [Upstream issue #33943](https://github.com/ggml-org/llama.cpp/issues/33943) reports slow image processing with a different Qwen4 configuration, so test the exact deployed pair before relying on it.

For the hosted check, confirm the endpoint runs one worker with the verified digest. Set `RUNPOD_ENDPOINT_URL`, `RUNPOD_IMAGE_DIGEST` (`sha256:…`), and `RUNPOD_API_KEY` before running `make verify-runpod`. This sends billable requests; the public API cannot confirm the digest or replica count for you.

<details>
<summary>How profiles are compared</summary>

The baseline keeps routed experts on CPU, runs eligible compute on CUDA, and lazily reads the host per-layer embedding table. The sweep compares partial expert placement, GPU expert caching, and a quantized KV/higher-slot profile with identical text workloads. A profile must also pass the vision cases and retain at least **1,024 MiB sampled free VRAM** during text and image checks. Ranking uses aggregate generated tokens per second at concurrency 2, then time to first token. A valid baseline can win; no speedup is assumed.

Use `selected_profile.overrides` in `.goals/throughput-qwen4.json` only after a passing run. Requalify when changing the GPU, host CPU/RAM, storage, model, or runtime. Test a local SSD copy before relying on mmap from a remote volume.

The baseline uses `IMAGE_MIN_TOKENS=1024`, `IMAGE_MAX_TOKENS=1024`, `BATCH=2048`, `UBATCH=2048`, and `CONTEXT_PER_SLOT=8192`. Remove stale Runpod overrides from earlier builds (such as a 256-token image cap, a 512-token batch, or `CONTEXT_PER_SLOT=4096`) to use the new defaults. For more detail, try `IMAGE_MAX_TOKENS=2048`, `BATCH=4096`, and `UBATCH=4096`; the default context already fits two 2,048-token images. Keep `UBATCH` at least twice `IMAGE_MAX_TOKENS`, `BATCH` at least `UBATCH`, and `CONTEXT_PER_SLOT` (2,048–32,768) above twice `IMAGE_MAX_TOKENS`; the worker refuses to start otherwise. llama.cpp allocates `SLOTS × CONTEXT_PER_SLOT` tokens of KV cache (16,384 at baseline), so raising the context raises VRAM use. Recheck VRAM headroom and latency before rolling out the larger profile. If the projector leaves too little GPU headroom, test `MMPROJ_OFFLOAD=off make verify-gpu` and compare image latency.

</details>

## Troubleshooting

- **`model bootstrap failed`** — Check the `bootstrap:` log lines for the managed cache path, an incomplete snapshot, or a checksum mismatch. Confirm the Runpod Model field points to the exact AtomicChat repo. If using fallback staging, check the `MODEL_CACHE` mount, UID/GID permissions, free space, and both staged receipts.
- **CUDA allocation failure** — Check the NVIDIA runtime, visibility of exactly one GPU, driver compatibility, and the profile. Start from the baseline before trying unqualified settings.
- **Slow startup or erratic throughput** — Compare direct volume reads with an SSD copy and keep copy and startup time separate from warm throughput.
- **`400` or `413` from chat** — The message names the failed check (model alias, image format or size, tool schema, or token limit). Image chat that fails while text works is usually an image limit or a client-side model ID mismatch, not missing vision support.
- **Hosted `404` or an auth error** — Check endpoint type, the Load Balancer hostname, the `/v1` base path, and the Runpod key. Do not use a queued endpoint URL.

[AtomicChat model card](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · [llama.cpp v1.1.1 server reference](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/server/README.md) · [Runpod Load Balancing](https://docs.runpod.io/serverless/load-balancing/overview)
