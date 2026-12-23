# Qwen4 on Runpod Serverless

**Serve Qwen4 text and vision chat through an OpenAI-compatible API, with a 252,144-token context.** One Runpod Load Balancer routes requests to one [Basalt](https://github.com/jesdga95/basalt) process per worker, where concurrent requests can share a batch.

`Qwen4-35B-A3B-Uncensored-1.8-NVFP4` · **Basalt v0.10.0** · **One 32 GB or larger Blackwell GPU per worker**

[Quick start](#quick-start) · [Runpod setup](#runpod-setup) · [API examples](#api-examples) · [Verification](#verification-and-tuning)

> [!NOTE]
> **Text chat and image input work on a live Runpod endpoint.** A nearly full context, several requests at once, and the tuning profiles have not been measured on a GPU yet.

## How requests flow

```mermaid
flowchart TD
    client["OpenAI client"] --> edge["Runpod Load Balancer"]
    edge --> gateway
    subgraph worker ["One Blackwell GPU worker"]
        gateway["Gateway · port 8080"] --> engine["Basalt v0.10.0"]
    end
    engine -.-> cache["Verified .basalt pack"]
```

The gateway handles readiness and request validation; Basalt generates responses and streams them back through the same connection. On startup the worker checks Runpod's managed Hugging Face cache first, then a verified local cache. Direct downloads are off unless you enable them.

## Quick start

Use Linux amd64, Docker with the NVIDIA Container Toolkit, driver **580.95.05 or newer**, and one visible Blackwell GPU with **32 GB or more** (compute capability 12.0: RTX 5090, RTX PRO 4500/5000/6000). RTX 40-series, Ada, Ampere, B200, and B300 GPUs cannot run this build. Plan for **44 GB host RAM** and **40 GB free on an SSD** for the model, in addition to Docker storage.

### 1. Build the image

```sh
make check  # Go 1.26, Python 3, Ruff and Pyright; no GPU or model required
make build
export IMAGE=qwen4-basalt:v0.10.0
export MODEL_CACHE=/path/to/local-ssd/qwen-models
```

### 2. Stage the model for local tests

On Runpod, you can [use the managed model cache](#model-cache-and-bootstrap) instead. For local testing, create the cache outside the repository and make it writable to UID/GID `10001` for staging and readable to that UID for serving. [`model.lock.json`](model.lock.json) pins AtomicChat’s 1.8 NVFP4 pack by revision, size, and SHA-256. It is one **35.13 GB** file with the tokenizer, drafter, and vision encoder inside, and is not bundled in the image.

```sh
docker run --rm --mount "type=bind,source=$MODEL_CACHE,target=/models" \
  "$IMAGE" stage-model --cache /models
```

Staging does not require a GPU. The GGUF cache used by the llama.cpp worker cannot be reused.

<details>
<summary>Import local files or audit a cache</summary>

Mount the directory containing the pack read-only at `/input` and add `--source /input` to `stage-model` to import without downloading.

```sh
docker run --rm --mount "type=bind,source=$MODEL_CACHE,target=/models,readonly" \
  "$IMAGE" verify-model --cache /models
```

The pack lives under `<cache>/<revision>` with a verification receipt. Worker startup checks the receipt and file metadata; `verify-model` rehashes the file. If an entry is damaged, stage to a new cache path instead of overwriting files used by a live worker.

</details>

### 3. Qualify on one GPU

```sh
make verify-gpu
make benchmark
```

These commands use the exported `IMAGE` and `MODEL_CACHE`, launch temporary local containers with a read-only cache, and write results under `.goals/`. See [what counts as a pass](#verification-and-tuning) before deploying.

## Runpod setup

1. Import this GitHub repository (branch `main`, root `Dockerfile`) or, if you manage the image yourself, deploy the verified image by its immutable digest.
2. Choose a **Load Balancing** endpoint, not a queued `/run` or `/runsync` endpoint. Select one 32 GB or larger Blackwell GPU per worker, and allow only **CUDA 13.0 and newer** hosts. For initial verification, set active workers and maximum workers to **1**.
3. In Runpod's **Model** field, select `AtomicChat/Qwen4-35B-A3B-Uncensored-Basalt` to use the managed cache. A separate volume isn't required when the managed cache has the pack. See [Model cache and bootstrap](#model-cache-and-bootstrap) for fallback options.
4. Expose **HTTP port `8080`** and set the health check path to **`/ping`**. Leave the container entrypoint alone and don't expose Basalt’s loopback port `8081`.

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

- **Extra authentication:** set `WORKER_AUTH_TOKEN` as a secret and send it as `X-Worker-Token` if the endpoint forwards that header. Neither credential is passed to Basalt.
- **Tuning:** see [`runpod.env.example`](runpod.env.example). Leave the starting settings alone until you have results on your target GPU.

</details>

### Model cache and bootstrap

The worker checks sources in this order:

1. **[Runpod managed cache](https://docs.runpod.io/serverless/endpoints/model-caching).** The worker discovers Hugging Face snapshots under `/runpod-volume/huggingface-cache/hub` (`HF_HUB_CACHE` overrides the path). It looks for the pinned revision first. Another cached revision is usable only if the pinned file matches its SHA-256 checksum. Basalt opens the pack directly from the snapshot. No extra copy or Hugging Face download is made. Runpod may also cache the v6 pack from the same repository; the worker only opens the locked file.
2. **Verified volume.** If the managed cache isn't usable, the worker checks `MODEL_CACHE` for a receipt under `models/<revision>` when using the default path. If `MODEL_SOURCE_CACHE` is set, it can also copy from a pre-staged verified volume to local SSD. A separate Pod mounted to the same network volume typically stages files at `/workspace/models` for the worker to read at `/runpod-volume/models`.
3. **Opt-in worker download.** Set `MODEL_AUTO_STAGE=1` only if you want the worker to fetch the pinned file directly from Hugging Face. Attach writable **persistent** storage at `MODEL_CACHE` with at least **40 GB free** for an empty cache. The Docker worker runs as UID/GID `10001`; that user needs write access for staging. No `HF_TOKEN` is needed by the worker for this public model. If Runpod needs a token for its managed Model feature, use the console's token field. A worker-side download may take longer and incur worker charges; it stays unready during bootstrap.

A managed cache hit is checked by SHA-256 on first use. A successful check saves a small receipt under `MODEL_BOOTSTRAP_STATE` (default: `$MODEL_CACHE/.bootstrap`) when that path is writable. Later workers skip hashing only if that receipt still matches the pinned file and its metadata. Managed cache files are not modified. If no writable receipt storage is available, a managed hit still works, but later workers may verify it again. Every worker still loads the model into VRAM before becoming ready.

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
    model="Qwen4-35B-A3B-Uncensored-1.8-NVFP4",
    messages=[{"role": "user", "content": "Why do shadows change length during the day?"}],
    max_tokens=128,
)
print(reply.choices[0].message.content)
```

### Image chat

Send typed parts in a `user` message to the same endpoint. Replace `BASE64_ENCODED_PNG` with encoded PNG bytes, or use `data:image/jpeg;base64,` for JPEG.

```json
{
  "model": "Qwen4-35B-A3B-Uncensored-1.8-NVFP4",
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
| Request body | 8 MiB text-only; 30 MB with images (Runpod's own limit) |
| Images | Up to 8 inline PNG or JPEG images, counting those in earlier messages |
| Image file size | 20 MiB per image; base64 adds a third, so all images together must stay near 20 MiB |
| Dimensions | 16,384 pixels per side; 64 megapixels per image; 128 megapixels combined |
| Context | 252,144 tokens per request, including text, images, tool definitions, and output |
| Output budget | 8,192 tokens when omitted; larger values are shortened to the room left in the context, not rejected |
| Image tokens | Set by Basalt from the image dimensions, up to 16,384 per image |
| Concurrency | Twice the running slots per worker (8 on 32 GB, 16 on 96 GB); more get `429` with `Retry-After: 1` |
| Timeouts | 60 s to receive the whole request, including the body; 10 min per request at the worker |

Other request rules enforced by the gateway:

- `model` must be exactly the alias returned by `/v1/models`.
- Send only one of `max_tokens` and `max_completion_tokens`; the value must be a positive integer.
- `n` must be `1`. `response_format` accepts `text` or `json_object` without a custom schema, and `modalities` accepts only `text`.
- Unrecognized fields, such as client metadata, are dropped before the request reaches Basalt. Top-level media fields (`image`, `audio`, `input`, and similar) are rejected rather than dropped.

Remote image URLs, local file paths, audio, video, `/v1/responses`, and `/v1/embeddings` are not supported.

### Client-managed function calling

You can send OpenAI Chat Completions `tools` of type `function` in the same request as an image. `tool_choice` accepts `auto`, `none`, `required`, or a named function. If the assistant returns `tool_calls`, the client can return the result as a `tool` message with the matching `tool_call_id`; keep the assistant's call in the conversation history. Streaming responses are passed through as SSE.

The worker does not execute tools. Built-in server tools and agent mode remain off. Only local JSON Schema references are allowed, and use plain-text response mode when tools are active.

## Verification and tuning

| Command | What it checks |
| --- | --- |
| `make check` | Offline lint, type checks, cache integrity, and HTTP contracts |
| `make verify-gpu` | Text and image inference, a vision-plus-tool round trip, overlapping text streams, recall in a 245,000-token prompt, and sampled VRAM headroom on one GPU |
| `make benchmark` | Text throughput at concurrency 1 and 4, with vision and function-call latency and VRAM recorded separately |
| `make verify-runpod` | Authenticated readiness, denial without auth, chat streaming, image answers, a client tool round trip, and long-context recall on an authorized hosted endpoint |

The smoke tests check different answers for red and blue images in regular and streamed chat. A separate case asks the model to locate the red half of an image, return that side in a function call, and accept a synthetic client result in a follow-up. The GPU check also fails if Basalt grants fewer slots than asked or moves any expert out of VRAM.

For the hosted check, confirm the endpoint runs one worker with the verified digest. Set `RUNPOD_ENDPOINT_URL`, `RUNPOD_IMAGE_DIGEST` (`sha256:…`), and `RUNPOD_API_KEY` before running `make verify-runpod`. This sends billable requests; the public API cannot confirm the digest or replica count for you.

<details>
<summary>How the settings are chosen</summary>

The worker reads the card's VRAM at startup and sizes itself. An int8 cache costs about 12,100 bytes per token, so one full 252,144-token conversation takes 3.05 GB. About 25.2 GB is set aside for the weights with every expert on the GPU, buffers, and working room.

| Card | Running slots | KV held from start |
| --- | --- | --- |
| 32 GB | 4 | 504,288 tokens: two full contexts, or four of 126,072 |
| 48 GB | 4 | Full: every slot can use the whole context at once |
| 96 GB | 8 | Full |

On a 32 GB card, conversations that together exceed the pool take VRAM from the experts, which slows decoding.

| Variable | Default | Why |
| --- | --- | --- |
| `MAX_CONTEXT` | `252144` | Startup fails if one full context cannot fit beside the experts |
| `KV_CACHE` | `int8` | Basalt's recommendation for this model. `nvfp4` is smaller at a small quality cost; `fp16` doubles the size |
| `MAX_RUNNING`, `KV_POOL_TOKENS` | From VRAM | See above |
| `PLE_IO` | `ram` | Locks the 10.7 GiB n-gram table in RAM so replies do not wait on network storage. Use `direct` with a fast local NVMe and little RAM |
| `SPEC`, `MTP_WINDOW` | `8`, `32768` | Basalt's defaults. This pack has the MTP drafter only |
| `CONVERSATION_CACHE_MIB` | `8192` | Keeps displaced conversations in RAM so a returning chat is not read again |
| `REASONING_EFFORT` | `none` | Matches the earlier worker, which ran with reasoning off |

Basalt normally stops thinking at about 75% of the output limit to leave room for the answer. The worker turns that off with `--answer-room 0`, so with reasoning on, a long think can use the whole limit; give those requests a generous `max_tokens`.

`make benchmark` compares the defaults with a full MTP window, `nvfp4` KV, eight slots, and shorter drafts. A profile must also pass the vision and long-context cases. Apply `selected_profile.overrides` from `.goals/throughput-qwen4.json` only after a passing run, and requalify when changing the GPU, storage, model, or runtime.

</details>

## Troubleshooting

- **`model bootstrap failed`** — Check the `bootstrap:` log lines for the managed cache path, an incomplete snapshot, or a checksum mismatch. Confirm the Runpod Model field points to the exact AtomicChat repo. If using fallback staging, check the `MODEL_CACHE` mount, UID/GID permissions, free space, and the staged receipt.
- **`compute capability` or `driver is too old`** — The endpoint picked an unsupported GPU or host. Allow only Blackwell pools and CUDA 13.0 or newer.
- **CUDA allocation failure** — Check that exactly one GPU is visible and nothing else uses it, then lower `MAX_RUNNING` or `KV_POOL_TOKENS`.
- **Out of host memory at startup** — Set `PLE_IO=direct` or lower `CONVERSATION_CACHE_MIB`.
- **Slow startup or erratic throughput** — Compare direct volume reads with an SSD copy and keep copy and startup time separate from warm throughput.
- **`400` or `413` from chat** — The message names the failed check (model alias, image format or size, tool schema, or token limit). Image chat that fails while text works is usually an image limit or a client-side model ID mismatch, not missing vision support.
- **Hosted `404` or an auth error** — Check endpoint type, the Load Balancer hostname, the `/v1` base path, and the Runpod key. Do not use a queued endpoint URL.

[AtomicChat model card](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-Basalt) · [Basalt v0.10.0 documentation](https://github.com/jesdga95/basalt/tree/v0.10.0/docs) · [Runpod Load Balancing](https://docs.runpod.io/serverless/load-balancing/overview)
