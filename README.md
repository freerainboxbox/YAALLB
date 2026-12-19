## Yet Another Apple LLM Load Balancer

[![Tests](https://github.com/freerainboxbox/YAALLB/actions/workflows/ci.yml/badge.svg)](https://github.com/freerainboxbox/YAALLB/actions/workflows/ci.yml)

A VRAM-aware LLM load balancer, quick and dirty, to point to your existing LLM runners.

Currently targets LM Studio, antirez/ds4, llama.cpp, dflash-mlx, mlx-lm, mlx-vlm, oMLX, and Splash. More may be supported later.

You can specify a VRAM limit on your Apple Silicon Mac in MB, and YAALLB will set `iogpu.wired_limit_mb` to that limit and respect your memory by evicting the least-impact resident models when a new load would exceed the budget.

## Layout

```
main.py            FastAPI app, OpenAI-compatible routes, CLI launcher
scheduling.py      VRAM-aware model scheduler and eviction
log.py             Colored, ISO-timestamped logging to stderr
abstractions/      Base types: Provider, Model, ModelDescriptor, LoadOptions; routing
providers/         Concrete providers: LMStudioProvider, DwarfStarProvider, LlamaCppProvider, DflashProvider, MlxLmProvider, MlxVlmProvider, OmlxProvider, SplashProvider
tools/             ds4_estimate.c + ds4_spec_probe.c + ds4-estimate.mk: footprint estimator built inside your ds4 tree
config.json        Provider instances per type ("lms", "ds4", "llama_cpp", ...)
tests/             pytest suite
pyproject.toml     Project metadata and dependencies (uv-managed)
```

## Running

Start the server with:

```sh
uv run python main.py
```

The server binds to `127.0.0.1:4343` by default. Configure the bind address
and port via CLI flags; `--address 0.0.0.0` binds everywhere:

```sh
uv run python main.py --address 0.0.0.0 --port 8000
```

Run `uv run python main.py --help` (or pass an invalid command) for the
full CLI documentation.

## Config

Provider instances are configured in `config.json` at the top of the repo
(override the path with `--config`). The format maps a provider `type` to a
list of instance config objects:

```jsonc
{
  "wired_limit_mb": 24576,
  "vram_limit_mb": 23552,  // optional scheduler budget, <= wired_limit_mb
  "yaallb": {
    "address": "127.0.0.1",
    "port": 4343,
    "ctx_length": 4096,
  },
  "ds4": [
    {
      // config for instance 0
    },
    {
      // config for instance 1
    },
    // ...
  ],
  "lms": [
    // ...
  ],
  // ... (other provider types, defined later)
}
```

When relevant, providers can have API keys specified at the provider level as `"api_key"`.

The `yaallb` object holds server-level settings: `address` and `port` are the
bind address/port, and `ctx_length` is the default context length used when a
request specifies no `context_length`. `max_tokens` is a client-side constraint
on the number of tokens emitted and is **not** used for context sizing — only
`context_length` (or the default) drives the model's context window. The CLI
flags `--address` and `--port` override these only when explicitly passed;
otherwise config.json is the source of truth.

When a chat request omits `max_tokens`, YAALLB defaults it to the provider's
configured context length (for spawned providers like dflash/llama_cpp/ds4),
so the upstream never falls back to a small CLI `max_tokens` and stops
mid-thought (dflash's `--max-tokens` CLI default is 512). An explicit client
`max_tokens` is always respected.

The position in each list is that instance's `_instance_id`. Types that are
absent are simply disabled. Each instance object is applied on top of the
provider's built-in defaults, so you only need to write the fields you want
to override.

Each provider instance may carry an optional `model_overrides` map, keyed by
model ID, of per-model parameters. `ctx_length` there overrides the default
context length for that model (when the request doesn't set one), and any
other keys (e.g. `temperature`, `top_p`) are injected into the forwarded
request body as defaults when the client didn't specify them:

```json
{
  "lms": [
    {
      "host": "127.0.0.1",
      "port": 1234,
      "model_overrides": {
        "qwen/qwen3-0.6b-mlx": { "ctx_length": 8192, "temperature": 0.7 }
      }
    }
  ]
}
```

A few keys are **YAALLB-internal** — they configure YAALLB behavior and are
consumed locally, never forwarded to the upstream API:

- `on_start` — `"always"` or `"once"` preloads the model at startup, in
  config order. `"always"` models are also added to the scheduler's protected
  set (never evicted); `"once"` models are preloaded but evicted like any
  other. A singular `on_start` model that cannot fit the VRAM budget fails
  startup (`red` log + non-zero exit) rather than starting degraded.
- `allow_non_streaming` — `true` permits serving `stream: false` requests by
  forwarding them directly (best-effort, no success guarantee) instead of
  refusing them; the endpoint is streaming-only by default.
- `supports_streaming` — `false` marks a model that physically cannot stream
  (e.g. a diffusion LLM); such a model rejects `stream: true` requests.
- `vram_mib` — manual VRAM estimate override in MiB for `mlx-lm`, `mlx-vlm`, and `omlx` models.

Two top-level keys control VRAM. `wired_limit_mb` (default `24576`) is the
hardware Metal VRAM cap YAALLB writes to `iogpu.wired_limit_mb` on startup.
`vram_limit_mb` (optional, defaults to `wired_limit_mb`) is the *software*
budget YAALLB's scheduler enforces and evicts against. It is clamped to be
strictly <= `wired_limit_mb`, so the software scheduler never asks for more
headroom than the hardware allows — set it below the wired limit to leave
breathing room for other VRAM-heavy tasks. When a new load would exceed it,
YAALLB picks the **least-impact eviction set** from the resident models
(those reporting `memory() > 0`):

- Candidate A: the smallest single resident model that alone frees enough.
- Candidate B: greedily accumulate resident models smallest-to-next-smallest
  until the freed total covers the shortfall.

Whichever set over-evicts the least (is closest to the shortfall) is chosen,
ties breaking toward the single model. If neither candidate can free enough,
the request fails rather than over-committing. Models reporting `memory() == 0`
(future cloud providers) are never evicted and load without eviction.

Each provider instance may carry an optional `safety_buffer_mib` key: a fixed
MiB headroom added on top of the provider's `memory()` estimate. The scheduler
budgets and evicts against `memory() + safety_buffer_mib`, so a provider whose
estimator under-reports (e.g. llama-fit-params, which does not account for
mmproj files) can reserve extra room to avoid OOM. Models reporting a raw
`memory() == 0` but a non-zero safety buffer are treated as VRAM-holding for
eviction purposes.

Every load/eviction log line reports the **VRAM impact** and the previous
total usage -> new usage, e.g. with 1000 MiB already loaded and a 2000 MiB
model incoming:

```
load model=... provider=... ctx=... +2000 MiB computed impact (1000 -> 3000)
unload model=... provider=... -2000 MiB computed impact (1000 -> -1000)
```

The sign is `+` for a load and `-` for an eviction (or prune); the numbers
are the effective footprint including any safety buffer.

Requests for an eviction target are **line-cut** (served first out of the
queue) and **drained** (in-flight I/O completes) before the model is actually
unloaded, so no request is cut off mid-generation.

A request claims its model for exactly as long as it lives: the claim is taken
when the request is scheduled and returned when the request ends — **including
when the client hangs up**. An editor that aborts a completion, a chat stopped
with Esc, or an extension host that exits mid-generation cancels the request
wherever it is parked (waiting on a model load, in the provider startup-retry
loop, or relaying tokens), and the claim dies with it, so ctrl+e, the TTL sweep
and budget reallocation all see the model as idle again. A model whose load
finished for a client that already left stays resident as an ordinary idle
model; a request abandoned *before* the coordinator reaches it is dropped
without loading its model at all.

Pressing **ctrl+e** in the terminal prunes every resident model that is idle.
It is a manual cleanup/eviction override — useful when you want to free VRAM
without a new load forcing evictions. Idle means **no request holds it and no
request is waiting on it**: in-flight I/O keeps a model resident, and so does a
request that is still queued for it or being served toward it — including a
request that names one of the other ids of a single-resident instance (ds4
answers every id from its one loaded model). A model a request is waiting on
logs `prune skipped model=...: a request is waiting on it` instead of being
torn down, and its pruning is never queued. That distinction matters most for
providers whose unload terminates a spawned server: pruning a model a request
is about to be forwarded to would error that client out or cost it a full
respawn. A model whose unload is already in flight is never granted to a new
request either — the request waits for the teardown and then loads cleanly.
YAALLB puts stdin in cbreak mode and reads one byte at a time, so ctrl+e is
delivered immediately (it is not a signal). The prune skips `on_start:
"always"` (protected) models and requires stdin to be a TTY (it no-ops when
headless/piped).

`ttl` (top-level, optional) is an idle-eviction timer in **seconds**: a
resident model that has not finished a request for `>= ttl` seconds is
auto-evicted in the background (skipping protected models, models with
in-flight I/O, and models a request is queued for, so a running generation is
never cut off and a queued request never loses its model). Setting `ttl` to
`0` or omitting it
disables the feature.

On startup YAALLB sets the macOS Metal VRAM cap to match `wired_limit_mb` via
`sudo sysctl iogpu.wired_limit_mb=<mb>`. It first reads the current value (no
privileges needed); if it already matches, no write is attempted, so you only
need `sudo` once after a reboot — unless you change `wired_limit_mb`. The write
runs under sudo: YAALLB logs a warning and continues (the software scheduler
still enforces the budget) when sudo is denied or a password is required.

Each provider's `host`/`port` (or `endpoint_uri`) doubles as the reverse-proxy
target: `/v1/chat/completions` schedules a model, then forwards the request
body to `{endpoint_uri}/chat/completions` and relays the upstream response
back. `stream: true` requests are proxied as an SSE stream. The model stays
in-flight (so it isn't evicted) until the upstream reply completes.

`/v1/chat/completions` is **streaming-only** by default:

- Requests that don't set `stream: true` are refused with a `400` error
  (`code: stream_required`) rather than silently downgraded, unless the model
  opts in via `allow_non_streaming: true` in its `model_overrides` — then the
  request is forwarded once directly, and the upstream status/body is passed
  through unchanged (best-effort, no success-code guarantee).
- A model configured `supports_streaming: false` rejects `stream: true`
  requests with a `400` (`code: model_does_not_support_streaming`), since it
  physically cannot stream.
- Every streaming request gets an immediate **prelim SSE event**
  (`{"status": "processing", "model": ..., "choices": []}`) so the client sees
  a `200` and knows YAALLB is awake before the scheduler finishes a
  potentially long model load. A `200` here is **not** confirmation that a
  full reply will come: if the downstream provider fails, the failure is
  delivered as an **SSE error event** within the same `200` stream — never as
  a `503`/`500`/4XX body, which the client would just reject.

When a provider isn't ready yet (e.g. ds4-server is still starting up), the
forward is **retried internally** up to `STARTUP_ATTEMPTS` (10) times, then an
SSE error event (`code: provider_start_failed`, or `model_not_ready` for a
spawned provider whose model never became ready) is emitted. Each failure bumps
a per-provider startup counter, and the counter resets once the provider
serves a request successfully.

A non-200 from a provider that boots its model *before* it answers HTTP is not a
readiness signal, so it is not retried: `ds4-server` loads its GGUF at launch
(YAALLB only marks a ds4 model loaded once `/v1/models` already answers), so a
400 from it is its verdict on *this request* — a prompt over the server's
context, `ignore_eos` without an explicit `temperature: 0`, an image while it
was started without `--vision`. Such an answer, and every other non-404 error
from LM Studio, is relayed as an SSE error event (`code: upstream_error`) with
the upstream body in it, rather than being retried ten times and surfacing as
`model_not_ready`.

## Cached VRAM estimates

Providers that cannot import their model classes into YAALLB's own process
(e.g. dflash-mlx, which is spawned as a subprocess) still need a pre-load
VRAM projection for the scheduler's eviction/OOM decisions. Rather than
rebuild the expensive lazy model graph on every `Model.memory()` call, YAALLB
precomputes each such provider's footprint **once at startup** and caches it.
dflash-mlx is the first cached-VRAM-estimate provider; this section records
the convention later ones should follow.

**Cache key** — `sha256` of the canonical serialization of the *frozen* YAALLB
config (`frozendict.deepfreeze` → canonical JSON bytes with `sort_keys=True`).
This is deterministic across processes — plain `hash()` of a frozendict salts
string hashes per-process and can't be recalled across restarts — and it
changes whenever `config.json` changes, so a changed config naturally produces
a fresh cache file. Key order in `config.json` does not matter.

**Cache file** — `/tmp/yaallb/<sha256 hex>.json`.

**Content** — a top-level key per provider type, mapping model id →
ctx-independent footprint components:

```json
{ "dflash-mlx": { "qwen-gdn": {
    "target_weight_bytes": ..., "draft_weight_bytes": ...,
    "draft_kv_bytes": ..., "draft_context_bytes": ... } } }
```

The components are deliberately **ctx-independent**: `Model.memory()` is
called per-request with a `ctx_length` (target KV scales with it), and the
cache key holds no ctx — so a flat projected-MiB in the cache would go stale
for long-context requests. Instead the cache stores the expensive weight
bytes + fixed analytical terms, and `memory()` adds the ctx-scaled target KV
at call time (O(1) arithmetic + a header-only `config.json` read).

**Startup behavior** (`providers/dflash_cache.py`, wired in `main.py` before
the scheduler starts): derive the key, and either **recall** the cache file
if it exists (logging a found-cache event) or **compute** the impact for
every dflash-mlx provider (logging progress per provider) and store it.
`memory()` draws from the cache; on a miss it recomputes on the fly
(defensive) rather than returning a stale/zero estimate.

**Not every provider caches.** `ds4` (see below) deliberately does not, because
none of the convention's assumptions hold for it: its footprint is computed by
the ds4 build itself in a subprocess that costs well under a second, it has no
ctx-independent part worth storing (the entire context/KV/scratch term depends
on the model shape that GGUF records), and the ctx to price changes per
request. ds4 instead memoizes estimates per process and warms the configured
contexts at startup.

### Providers

#### ds4

`ds4` is spawned and terminated by YAALLB (it has no native load/unload), so
each instance needs to know how to launch `ds4-server` from a working
directory.

| key             | default          | required                                                                 |
| --------------- | ---------------- | ------------------------------------------------------------------------ |
| `ds4_dir`       | —                | yes — path to your ds4 build; the working directory the server runs from |
| `gguf_path`     | —                | yes — path to the GGUF model loaded by ds4 (relative to `ds4_dir`)       |
| `host`          | `127.0.0.1`      | no — ds4 bind address, also the reverse-proxy target                     |
| `port`          | `8000`           | no — ds4 bind port, also the reverse-proxy target                        |
| `binary`        | `./ds4-server`   | no — program to run, relative to `ds4_dir`                               |
| `options`       | `{}`             | no — overrides for ds4-server flags (see below)                          |
| `estimate_binary` | `./ds4-estimate` | no — footprint estimator, relative to `ds4_dir` (see "VRAM footprint")   |
| `ctx_length`    | —                | no — provider-level context length, overrides the per-model one          |
| `model_profile` | detected         | no — which ds4 model family this instance serves (see "served models")   |
| `custom-prefix` | —                | no — text in front of every model ID this instance publishes (see below) |
| `env`           | `{}`             | no — extra environment for `ds4-server` **and** the footprint estimator   |
| `ready_timeout` | `120`            | no — seconds to wait for a spawned `ds4-server` to answer                 |

`ctx_length` is available as a provider-level override,
and is a key in the provider object (see usage below) rather than model-level (so NOT in the "options" key).
ds4 sets `--ctx` once at startup and **every** ID it serves inherits it (see
"Served models"), so the provider-level `ctx_length` (when set) overrides any
per-model `ctx_length` and is what `/v1/models` reports for every one of them.
Left unset, an instance is spawned at the context its own model family was
built for, which is per-family rather than hardcoded (see "Served models").

`options` keys are the ds4-server flag names with dashes turned into
underscores. A flag is only emitted when its value differs from the default
shown below (booleans only when `true`), so `ds4-server` applies its own
defaults for everything you don't set.

| options key                          | flag                                   | kind  | default |
| ------------------------------------ | -------------------------------------- | ----- | ------- |
| `vision`                             | `--vision`                             | value | —       |
| `backend`                            | `--backend`                            | value | —       |
| `metal`                              | `--metal`                              | flag  | false   |
| `cuda`                               | `--cuda`                               | flag  | false   |
| `rocm`                               | `--rocm`                               | flag  | false   |
| `cpu`                                | `--cpu`                                | flag  | false   |
| `gpu_vram`                           | `--gpu-vram`                           | value | —       |
| `gpu_devices`                        | `--gpu-devices`                        | value | —       |
| `cuda_tensor_parallel`               | `--cuda-tensor-parallel`               | flag  | false   |
| `tokens`                             | `-n`                                   | value | —       |
| `threads`                            | `-t`                                   | value | —       |
| `power`                              | `--power`                              | value | 100     |
| `ssd_streaming`                      | `--ssd-streaming`                      | flag  | false   |
| `ssd_streaming_cold`                 | `--ssd-streaming-cold`                 | flag  | false   |
| `ssd_streaming_cache_experts`        | `--ssd-streaming-cache-experts`        | value | —       |
| `ssd_streaming_full_layers`          | `--ssd-streaming-full-layers`          | value | —       |
| `ssd_streaming_preload_experts`      | `--ssd-streaming-preload-experts`      | value | —       |
| `simulate_used_memory`               | `--simulate-used-memory`               | value | —       |
| `prefill_chunk`                      | `--prefill-chunk`                      | value | —       |
| `mtp`                                | `--mtp`                                | flag  | false   |
| `mtp_model`                          | `--mtp-model`                          | value | —       |
| `mtp_draft`                          | `--mtp-draft`                          | value | 1       |
| `mtp_margin`                         | `--mtp-margin`                         | value | 3       |
| `mtp_timing`                         | `--mtp-timing`                         | flag  | false   |
| `dspark`                             | `--dspark`                             | flag  | false   |
| `dspark_confidence`                  | `--dspark-confidence`                  | value | —       |
| `mtp_exact_sampling`                 | `--mtp-exact-sampling`                 | flag  | false   |
| `dspark_strict`                      | `--dspark-strict`                      | flag  | false   |
| `quality`                            | `--quality`                            | flag  | false   |
| `warm_weights`                       | `--warm-weights`                       | flag  | false   |
| `cors`                               | `--cors`                               | flag  | false   |
| `trace`                              | `--trace`                              | value | —       |
| `batched_session`                    | `--batched-session`                    | value | —       |
| `mixed_prefill_quantum`              | `--mixed-prefill-quantum`              | value | 128     |
| `kv_disk_dir`                        | `--kv-disk-dir`                        | value | —       |
| `kv_disk_space_mb`                   | `--kv-disk-space-mb`                   | value | 4096    |
| `kv_cache_min_tokens`                | `--kv-cache-min-tokens`                | value | 512     |
| `kv_cache_cold_max_tokens`           | `--kv-cache-cold-max-tokens`           | value | 30000   |
| `kv_cache_continued_interval_tokens` | `--kv-cache-continued-interval-tokens` | value | 10000   |
| `kv_cache_boundary_trim_tokens`      | `--kv-cache-boundary-trim-tokens`      | value | 32      |
| `kv_cache_boundary_align_tokens`     | `--kv-cache-boundary-align-tokens`     | value | 2048    |
| `kv_cache_reject_different_quant`    | `--kv-cache-reject-different-quant`    | flag  | false   |
| `disable_exact_dsml_tool_replay`     | `--disable-exact-dsml-tool-replay`     | flag  | false   |
| `tool_memory_max_ids`                | `--tool-memory-max-ids`                | value | 100000  |
| `dir_steering_file`                  | `--dir-steering-file`                  | value | —       |
| `dir_steering_ffn`                   | `--dir-steering-ffn`                   | value | —       |
| `dir_steering_attn`                  | `--dir-steering-attn`                  | value | —       |

For example, the manual command

```sh
./ds4-server -m ./ds4flash-0731.gguf --kv-disk-dir /tmp/ds4-0731-kv \
  --kv-disk-space-mb 262144 --ctx 1000000
```

is configured as:

```json
{
  "ds4": [
    {
      "ds4_dir": "/path/to/ds4",
      "gguf_path": "./ds4flash-0731.gguf",
      "host": "127.0.0.1",
      "port": 8000,
      "options": {
        "kv_disk_dir": "/tmp/ds4-0731-kv",
        "kv_disk_space_mb": 262144
      },
      "ctx_length": 1000000
    }
  ]
}
```

**Served models** — one `ds4-server` answers for whatever the GGUF you handed
it *is*, under a fixed set of IDs, and it has no model list YAALLB could read
before it is running (nothing is spawned when config is parsed). So the IDs
come from two places, in this order:

1. **ds4 itself.** The footprint estimator answers `model_family`, `model_name`
   and `model_aliases` for the shape it opened, so the first estimate tells the
   provider what its GGUF turned out to be *and under which IDs ds4 answers for
   it* — and that list, not a hand-written one, is what the instance then
   registers, advertises and budgets. That first estimate is the cheapest
   context, so the shape is known before the expensive ones are priced. A ds4
   pull that renames, adds or drops a listed ID therefore cannot leave YAALLB
   advertising an ID the engine does not answer (which a client would only find
   out by getting an error back) or hiding one it does. DeepSeek is the default
   of that mapping only for the two shapes ds4's own server answers with the
   `deepseek-v4` ids: a shape none of ds4's family predicates covers — a ds4
   that grew a fifth model — is reported as `unknown`, never as DeepSeek.
2. **`providers/ds4_models.py`**, for the window before a GGUF has been opened,
   and for the aliases ds4 deliberately keeps out of its own model list. Its
   list per family mirrors what `ds4-server` would answer `/v1/models` with
   (`send_models()`, the same table `tools/ds4_estimate.c` reports), and
   `tests/test_ds4_models.py` checks it against that file, so the fallback
   cannot silently drift from the engine either.

The registry's families, and the context each is spawned at when nothing asked
for one:

- `deepseek4` — `deepseek-v4-flash`, `deepseek-v4-pro`, plus the thinking
  aliases `deepseek-chat` and `deepseek-reasoner`. Native context 1000000.
- `deepseek41` — `deepseek-v4.1-flash` alone: ds4's alias tables have no V4.1
  entries at all (effort there comes from `reasoning_effort`). No documented
  ceiling.
- `qwen4exp` — `qwen3.8-flash-next`, `-chat`, `-reasoner`, plus ds4's own
  `qwen3.8-flash-next-no-think`, `qwen3.8-flash-next-nothink` and the
  `qwen/`-prefixed set (ds4 has no `qwen/`-prefixed no-thinking spelling, so
  none is invented here). Native context 262144.
- `glm53` — `glm-5.3-flash`, `-chat`, `-reasoner`, plus `-no-think`, `-nothink`
  and the same three under `zai/`. No documented ceiling.
- `glm52` — `glm-5.2`, `-chat`, `-reasoner`, plus `-no-think`, `-nothink` and
  the same three under `zai/`. No documented ceiling.

`unknown` is not a family here on purpose. It is the sentinel the estimator
reports for a shape no ds4 family predicate covers, and with no profile the
provider keeps the model list config asked for and warns once per shape, rather
than presenting DeepSeek's ids for a GGUF that does not answer to them. Its
footprint is unaffected: ds4 measured it for the shape it actually opened.

The names after "plus" in each family are its `thinking_aliases`, and they are
the only thing the registry is allowed to add on top of what ds4 says it
serves: every one of them is an entry of ds4's own alias tables
(`ds4_server.c` `server_model_alias_known()`, `model_alias_disables_thinking()`,
`model_alias_enables_thinking()`), because an invented spelling there is an ID
whose requests fail.

- They are **routable IDs naming one resident model**: `single_resident`, and
  ds4 uses the alias only to pick defaults, so `on_start` one alias and every
  other one still routes to the same weights. `model_overrides` are keyed by the
  id a request asked for, so they work per alias.
- The `-chat`/`-reasoner`/`-no-think`/`-nothink` spellings are ds4's
  thinking-mode aliases, and registering them is what makes thinking mode a
  *per-request* choice. ds4's chat endpoint honours them but its own `/v1/models`
  omits them; YAALLB lists them too — deliberately, because a client that only
  ever uses listed models would otherwise never find the choice.
- `--ctx` is not in the options registry: it comes from `ctx_length`, and every
  alias inherits that one value.
- A family with no documented ceiling (`—`) is spawned at the 1000000 this
  provider hardcoded before any registry existed, rather than an invented
  number. Going past a shape's native context is ds4's own decision to make, via
  its environment knobs — e.g. `DS4_QWEN4_YARN_FACTOR` for Qwen3.8 Flash Next —
  set through `env`, which reaches the estimator too because a resized context
  costs differently.
- What `/v1/models` reports as `name` is ds4's own shape name once a GGUF has
  been opened, which is what separates Flash from PRO (one family, one profile)
  and catches renamed shapes like Vision Experimental.
- `model_profile` overrides detection. It accepts a family key or any of its
  IDs (`"model_profile": "qwen3.8-flash-next"`), a typo fails startup with the
  names it accepts, and a disagreement with what ds4 reports is logged while
  config keeps winning.
- `custom-prefix` renames what one instance **publishes**: every ID above is
  registered, advertised, routed and budgeted with that text in front
  (`"custom-prefix": "acme/"` → `acme/deepseek-v4-flash`, `acme/deepseek-chat`).
  The spelling with a dash is the documented one, and `custom_prefix` is
  accepted too; two spellings that disagree, or a prefix that is not text, fail
  startup like any other wrong ds4 key. An empty prefix renames nothing.
- The reason that key exists is that one ds4 build answers a **fixed** set of
  IDs: two instances of one family advertise the same strings otherwise, and
  routing hands every request to whichever instance config.json lists first.
  `acme/` is arbitrary — anything that makes an instance's IDs its own works
  (`qwen/`, `instance-0/`, `team-a/`).
- A prefix never reaches ds4. It is taken back off the `model` field of the
  forwarded request, because ds4 matches aliases by exact string
  (`ds4_server.c` `server_model_alias_known`, `model_alias_disables_thinking`,
  `model_alias_enables_thinking`), so an `acme/deepseek-chat` that arrived
  verbatim would be an unknown model answering with thinking left on.
  Everything internal — family detection, the registry, ds4's thinking tables —
  keeps speaking ds4's own IDs, and `model_overrides` (with `on_start` in it)
  is keyed by the ID a request asked for, so under a prefix it takes the
  prefixed spelling.
- A GGUF ds4 recognises but YAALLB has no profile for keeps being presented as
  `deepseek-v4-flash` and its aliases, with a warning naming the family it saw;
  add the family to `providers/ds4_models.py` to serve it properly.
- A size-only estimate (the estimator missing or stale, see below) carries no
  shape, so it does not use up the one chance to learn which family a tree
  serves.

**More than one ds4 instance** — instances that point at the same `ds4_dir`
share one estimator build (one build per distinct tree), and they may point at
different GGUFs of different families. Each instance is its own `ds4-server`
process, so each needs its own `port`, and — because ds4 refuses to start a
second process on the default `/tmp/ds4.lock` — its own `DS4_LOCK_FILE` in
`env`:

```json
{
  "ds4_dir": "/path/to/ds4",
  "gguf_path": "./qwen38-flash-next.gguf",
  "port": 8001,
  "ctx_length": 32768,
  "env": { "DS4_LOCK_FILE": "/tmp/ds4-qwen.lock" }
}
```

**VRAM footprint** — `Model.memory()` for a ds4 model reports what **ds4 itself**
computes, not a formula YAALLB maintains. The context/KV/scratch footprint
depends on the model shape recorded in the GGUF (Flash and Pro differ in layer
count and per-layer compression ratios), the backend, the effective prefill
chunk, and the SSD streaming mode, and drafter/MTP support GGUFs add mapped
weights on top; ds4 already does exactly this arithmetic for its own
`context buffers … MiB` startup log. `tools/ds4_estimate.c` opens the GGUF
metadata-only (`inspect_only`), asks ds4 for the components, and prints one JSON
line — including `model_name`, `model_family` and `model_aliases`, which is how
YAALLB learns what a GGUF actually is (see "Served models").

You do not build it. On startup YAALLB builds the estimator into every `ds4_dir`
config.json names, exactly once per distinct tree, from inside that tree with an
absolute `-f`:

```sh
# what YAALLB runs itself, per ds4_dir in config.json
(cd /path/to/ds4 && make -f /path/to/yaallb/tools/ds4-estimate.mk)
```

The fragment reads the ds4 tree's own `Makefile`, so it links whatever that tree
was built with (Metal/CUDA/ROCm objects and link flags come from it), and it is
additive: it writes `ds4-estimate` and `ds4_estimate.host.o` next to
`ds4-server` and rewrites nothing else. It also compiles `tools/ds4_spec_probe.c`
against that tree's `ds4.h` to learn whether the tree can report per-session
drafter graph scratch at all (see the drafter paragraph below); the probe reads the
tree and writes nothing to it. Make does no work at all when the tree
is already current, which is also why the estimator cannot quietly go stale
against an updated ds4 any more — the next startup relinks it. A tree built
with `make cpu` has no GPU objects to link against, so the link is retried once
as

```sh
(cd /path/to/ds4 && make -f /path/to/yaallb/tools/ds4-estimate.mk DS4_ESTIMATE_CPU_ONLY=1)
```

and both attempts are reported when both fail.

Building the estimator *adds to* a compiled engine; it never produces one. A
tree with neither `ds4.o` nor `ds4_cpu.o` fails startup with the `cd <tree> &&
make` to run first, rather than being scheduled on a guess.

The estimator is spawned with `ds4_dir` as its cwd — so a relative `gguf_path` means
the same thing it does in config.json — and takes its own ds4 instance lock, so
estimating never disturbs (or is refused by) a running `ds4-server`.

`main.py` warms the footprint for each ds4 provider's configured contexts at
startup, one line each:

```
… ds4 VRAM estimate model=./ds4flash-0731.gguf ctx=1000000 family=deepseek4 sessions=1 projected=99088 MiB source=ds4
```

Requests that ask for a ctx nobody warmed pay one estimator run — well under a
second (~0.3s measured against an 80.8 GiB GGUF), since it only maps the GGUF
and reads its metadata — and are memoized afterwards.

Counted in the projection: GGUF bytes (main model plus `mtp_model`/`vision`
support GGUFs — the whole support file, which is conservative), `batched_session`
× ds4's caches and drafter scratch (each resident session gets its own session
caches and its own draft buffers), and a fixed process overhead
(`DS4_PROCESS_OVERHEAD_MIB` in `providers/dwarfstar_estimate.py`).

The chunk-sized transients inside a context term are the exception: on Metal,
batched sessions share one prefill workspace, so raw+compressed KV is counted
per session and the workspace exactly once (`docs/SERVER.md`: "an extra slot
costs its caches rather than another few GiB of transients"). That is not a
rounding choice — for Qwen3.8 Flash Next the transients are 7928 MiB of a
~9000 MiB context at ds4's default `--prefill-chunk`, so charging them per
session would evict for a saving ds4 does not make. Other backends keep private
session graphs, and there every session is charged its full context term.

The drafter half comes from ds4's `ds4_engine_spec_graph_memory_estimate()`:
DSpark target-hidden capture buffers, verifier frontier snapshots, MTP projection
buffers, draft logits, and the draft-side host buffers. None of it follows from
file sizes, and none of it is in ds4's *context* estimate either. On Flash 0731 +
its DSpark support GGUF (3 stages, 3 target layers, block 5) at `ctx=1000000` on
Metal it is 218.98 MiB capture + 86.66 MiB verifier graph + 1.00 MiB host =
**306.64 MiB per session**, on top of 5712 MiB of support GGUF. The capture
buffers (like the support GGUF itself) are budgeted even with `dspark` off,
because ds4 maps the support model and configures capture as soon as it is
loaded; only the verifier half needs `dspark` or a legacy MTP support model.
That accessor is **not in released ds4**, so it cannot be a link requirement:
`ds4-estimate.mk` probes the tree for it and builds the estimator with those
terms only when the tree answers. A tree without it builds the same estimator
and prints `spec_graph_supported: null` — "this ds4 cannot tell", not "this
model has no such graph" — and YAALLB then budgets `DS4_DRAFTER_SCRATCH_FALLBACK_MIB`
per session where ds4's accessor would have answered (one warning per tree, the
context and GGUF terms still exact), and still 0 for the families that accessor
declines anyway (Qwen3.8, GLM, V4.1). Neither path under-budgets DSpark in
silence; a tree whose accessor exists but no longer matches the probe degrades to
null as well, so a ds4 update cannot break startup with a compile error.
A tree carrying that accessor also prints, with `DS4_SPEC_MEM_REPORT=1`, what
each session allocated next to what was projected, flagging any sizing drift.

Not counted, and to be covered with `safety_buffer_mib` when you use them:

- Per-GPU placement (`--gpu-vram`, `--gpu-devices`, `--cuda-tensor-parallel`).
  Those are exposed as options, because they change what a backend does, but the
  projection above is machine-total, so cover the difference with
  `safety_buffer_mib`.
- The multi-machine flag families are not in the options registry at all
  (`--role`, `--layers`, `--listen`, `--coordinator`, `--dist-*`,
  `--tensor-parallel`, `--transport`, `--rdma-*`, `--debug-hash`): they move or
  re-slice the model in ways this projection does not describe, and YAALLB
  schedules one machine. `--chdir` is absent for the same reason — the provider
  already sets the working directory.
- `--mtp-model` with `--ssd-streaming`: ds4 refuses that combination at boot, so
  such a config fails at load rather than being mis-budgeted.

**If the estimator cannot run** (a failed build, a wrong model path, a ds4 tree
it cannot be linked against), YAALLB logs one warning per (model, ctx)
configuration and budgets the model from its **real GGUF bytes plus a flat
context term** — but only where such a term has been measured: 16416
bytes/token, the DeepSeek V4 Flash Metal slope, plus
`DS4_DRAFTER_SCRATCH_FALLBACK_MIB` per session when a drafter is configured.
For a family whose footprint is not one straight line (Qwen3.8 Flash Next, GLM:
their transients follow `--prefill-chunk`) there is no measured slope to fall
back to, and YAALLB refuses to price them from another family's numbers — since
the build is automatic, arriving here means that build needs fixing. A fallback
answer carries no model shape, so it never becomes an instance's model list
(see "Served models"). Fallbacks are memoized like real estimates, so the
request path stays cheap. An estimator of an older schema — one that would
silently under-budget DSpark, or cannot say which model a GGUF is — is rejected
with the same rebuild hint.

#### lms

LM Studio serves its own API natively; instances only need `host` and
`port` (defaults `127.0.0.1` and `1234`), plus `api_key` when server
authentication is enabled.

YAALLB drives LM Studio through its management REST API (`/api/v1`):
`getModelsDescriptors` lists LLMs from `GET /api/v1/models`, `loadModel`
posts to `POST /api/v1/models/load` (with `context_length`), and `unloadModel`
posts to `POST /api/v1/models/unload`. VRAM estimates still come from the
`lms` CLI (`--estimate-only`). This is a limitation of the LM Studio API.

LM Studio blocks on `POST /api/v1/models/load` until the model finishes
loading, so YAALLB gives that call a long timeout (`LMS_LOAD_TIMEOUT`, 300s)
and then **polls** `GET /api/v1/models` until the model key appears as a
loaded LLM (`LMS_LOAD_MAX_WAIT`, 600s). A load timeout or LM Studio's
"still loading" 4XX is treated as still-in-progress and never forwarded to
the client as an error; only a true failure (auth `401`, 5XX, or the model
never becoming ready within the deadline) raises.

#### llama_cpp

`llama_cpp` is spawned and terminated by YAALLB (it has no native load/unload),
so each instance needs to know how to launch `llama-server` from the directory
holding the llama.cpp binaries.

| key             | default     | required                                                                         |
| --------------- | ----------- | -------------------------------------------------------------------------------- |
| `llama_cpp_dir` | —           | yes — path to your llama.cpp build (binaries live here)                          |
| `gguf_path`     | —           | yes — path to the GGUF model loaded by llama-server, relative to `llama_cpp_dir` |
| `host`          | `127.0.0.1` | no — llama-server bind address, also the reverse-proxy target                    |
| `port`          | `8080`      | no — llama-server bind port, also the reverse-proxy target                       |
| `ctx_length`    | —           | no — provider-level context length, overrides the per-model one                  |
| `alias`         | —           | yes — the OAI model ID this provider presents                                    |
| `options`       | `{}`        | no — core option overrides for llama-server/llama-fit-params flags (see below)   |
| `extra_options` | —           | no — extra `llama-server` flags, inserted verbatim into the launch command       |

Unlike `lms`, `llama_cpp` is a **single-model** provider: one instance serves
one `gguf_path` (plus its `alias`) and holds at most one resident model, which
serves every request routed to that alias.

YAALLB drives it by spawning `llama-server` from `llama_cpp_dir`:

```sh
{llama_cpp_dir}/llama-server -m {gguf_path} -c {ctx_length} -a {alias} \
  --host {host} --port {port}
```

The relevant `llama-server` flags YAALLB emits:

| flag             | meaning                                                                                                       |
| ---------------- | ------------------------------------------------------------------------------------------------------------- |
| `-m, --model`    | model path to load (`gguf_path`)                                                                              |
| `-c, --ctx-size` | prompt context size; comes from `_effective_ctx` (provider `ctx_length`, else the request's `context_length`) |
| `-a, --alias`    | model name alias presented over the server's API (`alias`)                                                    |
| `--host`         | bind address (`host`, emitted only when it differs from default)                                              |
| `--port`         | bind port (`port`, emitted only when it differs from default)                                                 |

`host`/`port` are emitted only when they differ from llama-server's defaults
(`127.0.0.1` and `8080`), so llama-server applies its own defaults otherwise.
`-a` is always emitted when `alias` is configured, so `/v1/models` presents the
OAI model ID YAALLB routes on. VRAM estimates come from `llama-fit-params`
(the same build) via `-m <gguf>` `--ctx-size <n>` `--fit-print on`, summing the
`<model> <context> <compute>` columns across every non-`Host` device.

`llama-fit-params` and `llama-server` share the llama.cpp **common params**
(threads, batch, KV cache types, `-ngl` GPU layers, LoRA/control vectors, RoPE
and YaRN scaling, device/split options, etc.). These are the options that can
change the memory footprint, so YAALLB exposes them as **core options** in an
`options` map that is passed to **both** binaries — the server on launch and
llama-fit-params for the VRAM estimate, keeping the estimate in sync with the
actual configuration.

`options` keys are the flag names with dashes turned into underscores. A flag
is only emitted when its value differs from the default shown below (booleans
only when `true`), so llama-server/llama-fit-params apply their own defaults
for everything you don't set. `-c/--ctx-size` is deliberately absent — it comes
from `ctx_length` at load time.

| options key             | flag                      | kind  | default |
| ----------------------- | ------------------------- | ----- | ------- |
| `ngl`                   | `--gpu-layers`            | value | —       |
| `cache_type_k`          | `--cache-type-k`          | value | —       |
| `cache_type_v`          | `--cache-type-v`          | value | —       |
| `flash_attn`            | `--flash-attn`            | value | —       |
| `swa_full`              | `--swa-full`              | flag  | false   |
| `parallel`              | `--parallel`              | value | —       |
| `batch_size`            | `-b`                      | value | —       |
| `ubatch_size`           | `-ub`                     | value | —       |
| `split_mode`            | `--split-mode`            | value | —       |
| `tensor_split`          | `--tensor-split`          | value | —       |
| `main_gpu`              | `--main-gpu`              | value | —       |
| `device`                | `--device`                | value | —       |
| `override_tensor`       | `--override-tensor`       | value | —       |
| `cpu_moe`               | `--cpu-moe`               | flag  | false   |
| `n_cpu_moe`             | `--n-cpu-moe`             | value | —       |
| `load_mode`             | `--load-mode`             | value | —       |
| `no_host`               | `--no-host`               | flag  | false   |
| `lora`                  | `--lora`                  | value | —       |
| `lora_scaled`           | `--lora-scaled`           | value | —       |
| `control_vector`        | `--control-vector`        | value | —       |
| `control_vector_scaled` | `--control-vector-scaled` | value | —       |
| `threads`               | `-t`                      | value | —       |
| `threads_batch`         | `-tb`                     | value | —       |
| `mlock`                 | `--mlock`                 | flag  | false   |
| `rope_scaling`          | `--rope-scaling`          | value | —       |
| `rope_scale`            | `--rope-scale`            | value | —       |
| `rope_freq_base`        | `--rope-freq-base`        | value | —       |
| `rope_freq_scale`       | `--rope-freq-scale`       | value | —       |
| `yarn_orig_ctx`         | `--yarn-orig-ctx`         | value | —       |
| `yarn_ext_factor`       | `--yarn-ext-factor`       | value | —       |
| `yarn_attn_factor`      | `--yarn-attn-factor`      | value | —       |
| `yarn_beta_slow`        | `--yarn-beta-slow`        | value | —       |
| `yarn_beta_fast`        | `--yarn-beta-fast`        | value | —       |
| `cache_type_k_draft`    | `--cache-type-k-draft`    | value | —       |
| `cache_type_v_draft`    | `--cache-type-v-draft`    | value | —       |
| `rpc`                   | `--rpc`                   | value | —       |

Options that are **not** in this overlap — `llama-server`-only flags (`--host`,
`--port`, `--alias`, `--api-key`, speculative/MTP heads, sampling, CORS, UI,
etc.) and on-by-default negatable flags (`--no-kv-offload`, `--no-repack`,
`--no-mmap`) — go in `extra_options`.

`extra_options` is a raw string of any additional `llama-server` flags that
YAALLB inserts **verbatim** into the launch command after its own flags and
core options — so it can override them (e.g. a different `--port`). It is
tokenized like a shell would (no shell is invoked), so quotes and paths with
spaces survive. Paths inside `extra_options` are treated as absolute, or
relative to `llama_cpp_dir` (the working directory the server runs from). It
is appended last, so any flag it sets wins over YAALLB's defaults. `extra_options`
is **not** passed to llama-fit-params (it may contain server-only flags).

For example, the manual command

```sh
cd /path/to/llama-cpp && ./llama-server -m ./model.gguf -c 32768 -a qwen3 \
  --port 8081 --lora ./lora.bin -ngl 24 --cache-type-k q8_0 --api-key sk-...
```

is configured as:

```json
{
  "llama_cpp": [
    {
      "llama_cpp_dir": "/path/to/llama-cpp",
      "gguf_path": "./model.gguf",
      "host": "127.0.0.1",
      "port": 8081,
      "ctx_length": 32768,
      "alias": "qwen3",
      "options": {
        "lora": "./lora.bin",
        "ngl": 24,
        "cache_type_k": "q8_0"
      },
      "extra_options": "--api-key sk-..."
    }
  ]
}
```

#### dflash-mlx

`dflash-mlx` is spawned and terminated by YAALLB (it is a CLI/HTTP server, not
an embeddable API), so each instance needs to know how to launch the `dflash`
binary from a working directory.

| key          | default     | required                                                                       |
| ------------ | ----------- | ------------------------------------------------------------------------------ |
| `dflash_dir` | —           | yes — working directory the `dflash` server runs from                          |
| `model_ref`  | —           | yes — path to the target model directory (mlx_lm checkpoint)                   |
| `draft_ref`  | —           | no — path to the draft model directory; when absent dflash auto-resolves drafts |
| `alias`      | —           | yes — the OAI model ID this provider presents (dflash serves one per process)  |
| `host`       | `127.0.0.1` | no — dflash bind address, also the reverse-proxy target                        |
| `port`       | `8000`      | no — dflash bind port, also the reverse-proxy target                           |
| `binary`     | `dflash`    | no — program to run (resolved via PATH)                                        |
| `ctx_length` | —           | no — provider-level context length, overrides the per-model one                |
| `options`    | `{}`        | no — overrides for memory-affecting `dflash serve` flags (metal limits, draft quant, KV-cache quant, draft cache sizes) |

Example:

```json
{
  "dflash-mlx": [
    {
      "dflash_dir": "/path/to/dflash-mlx",
      "model_ref": "/path/to/qwen-gdn",
      "draft_ref": "/path/to/dflash-draft",
      "host": "127.0.0.1",
      "port": 9000,
      "alias": "qwen-gdn",
      "options": { "wired_limit": "48GB" }
    }
  ]
}
```

`options` keys are memory-affecting `dflash serve` flags with dashes turned
into underscores (emitted only when they differ from the CLI default):
`wired_limit` (`--wired-limit`, default `auto`), `cache_limit`
(`--cache-limit`), `draft_quant` (`--draft-quant`), `quantize_kv_cache`
(`--quantize-kv-cache`), `draft_sink_size` (`--draft-sink-size`, default
`64`), `draft_window_size` (`--draft-window-size`, default `1024`),
`draft_full_context_min_ctx` (`--draft-full-context-min-ctx`, default
`16384`). `--wired-limit`/`--cache-limit` accept raw bytes or suffixes like
`48GB`.

YAALLB spawns it as:

```sh
dflash serve --model {model_ref} [--draft-model {draft_ref}] --host {host} --port {port} {options}
```

**Shortcut `model_ref` and draft auto-resolution.** `model_ref` may be a
dflash shortcut name or repo-id (e.g. `mlx-community/Qwen3.8-27B-4bit`). YAALLB
mirrors dflash-mlx's registry (`providers/dflash_shortcuts.py`) to resolve the
shortcut's base -> drafter pair and to auto-pick the default drafter when
`draft_ref` is omitted. A `model_ref` that is **not** a shortcut **requires**
`draft_ref` — startup fails with a clear message if it is missing.

**Path resolution.** VRAM estimation resolves `model_ref`/`draft_ref` to a real
local directory: an existing local path, else a snapshot in the local HF Hub
cache (`huggingface_hub.scan_cache_dir`). When a model isn't downloaded
locally, YAALLB prints a helpful message with `hf` /
`snapshot_download` commands for the target **and** (for a shortcut) its
default drafter, then exits with a non-zero code — no raw traceback.

`Model.memory()` uses the **cached-VRAM-estimate** convention (above): the
target's weight bytes come from a lazily built mlx_lm graph (Approach B), the
draft's from safetensors metadata (Approach A — the dflash DFlash classes
aren't importable in-process; A == B for the draft's mlx-native quantized
checkpoint), and the ctx-scaled target KV is added at call time. Hybrid
(qwen3_5/GDN) targets nest their text config under `text_config` and split
`layer_types` into full-attention layers (ctx-scaled KV) and linear/gated-delta
layers (fixed recurrent state) — YAALLB reads the nested config and sizes the
KV accordingly.

`getOAIModels` presents a **static single-model list** keyed on `alias` (like
llama_cpp) — it never HTTP-queries the server. dflash is spawned lazily on
load (not at startup), so the default `Provider.getOAIModels()` (an HTTP GET
on `/v1/models`) would hit a non-running server and 500 `/v1/models`.
Once resident, dflash answers `/v1/models` natively, but YAALLB doesn't
contact it for the model list.

On unload YAALLB sends **SIGINT first** (dflash's only clean teardown path —
`KeyboardInterrupt` → HTTP shutdown + L2 cache flush), escalating to
SIGTERM/SIGKILL on timeout.

#### mlx-lm

`mlx-lm` spawns `mlx_lm.server` on load and terminates the process on unload.
Each instance serves one model under `alias`.
YAALLB resolves bare binaries from `UV_TOOL_BIN_DIR` and `~/.local/bin` before `PATH`, so a `uv tool install mlx-lm` binary takes precedence over `.venv/bin`.

| key              | default         | required                                                                   |
| ---------------- | --------------- | -------------------------------------------------------------------------- |
| `model_ref`      | —               | yes — local model directory or HuggingFace repo ID                         |
| `alias`          | —               | yes — OpenAI model ID that this instance publishes                         |
| `host`           | `127.0.0.1`     | no — bind address and reverse-proxy target                                 |
| `port`           | `8080`          | no — bind port and reverse-proxy target                                    |
| `binary`         | `mlx_lm.server` | no — program to run (resolved from uv tools, then PATH)                    |
| `ctx_length`     | —               | no — provider-level context length                                         |
| `options`        | `{}`            | no — `mlx_lm.server` flag overrides (for example `kv_bits`, `draft_model`) |
| `extra_options`  | —               | no — extra raw flags appended verbatim                                     |
| `env`            | `{}`            | no — extra environment variables for the child process                     |
| `ready_timeout`  | `120`           | no — seconds to wait for HTTP readiness                                    |
| `vram_overrides` | `{}`            | no — map of model ID to manual VRAM override in MiB                        |
| `vram_mib`       | —               | no — provider-level manual VRAM override in MiB                            |

YAALLB rewrites the upstream `model` field to `"default_model"` so `mlx_lm.server` uses the preloaded `--model`, `--adapter-path`, and `--draft-model`.
On unload, YAALLB sends SIGINT first so `mlx_lm.server` exits cleanly, then escalates to SIGTERM and SIGKILL on timeout.

VRAM estimation checks manual overrides first (`model_overrides.<id>.vram_mib`, then `vram_overrides.<id>`, then `vram_mib`).
Without an override, YAALLB reads `config.json` and safetensors headers directly (zero weight I/O) and adds analytical KV cache plus a 1.15x working-set factor.
`mlx-lm` does not support engram disk offloading, so every checkpoint tensor counts toward VRAM.

#### mlx-vlm

`mlx-vlm` spawns `mlx_vlm.server` on load and terminates the process on unload.
Each instance serves one model under `alias` and accepts the same config keys as `mlx-lm` (plus `api_key`, passed via `--api-key`, and `ready_timeout` defaulting to `300`).

Because `mlx_vlm.server` preloads `--model` in the background, YAALLB polls `GET /health` until `model_ready` is `true` and fails fast if `preload_failures` is non-empty.
YAALLB rewrites the upstream `model` field to the exact `--model` path so `mlx_vlm.server` reuses its cached model.
VRAM estimation uses the same override and safetensors-header path as `mlx-lm` with no engram disk offloading.
When a bundled MTP `draft_model` equals `model_ref`, YAALLB counts the checkpoint once.

#### omlx

`omlx` spawns `omlx serve` on load and terminates the process on unload.
Each instance serves one model under `alias` and passes `--headless` by default (set `options.headless` to `false` to disable).

| key              | default     | required                                                                          |
| ---------------- | ----------- | --------------------------------------------------------------------------------- |
| `model_ref`      | —           | yes — local model directory, `model_dir` entry, or HF repo ID                     |
| `alias`          | —           | yes — OpenAI model ID that this instance publishes                                |
| `model_dir`      | inferred    | no — parent directory for `--model-dir` (defaults to parent of local `model_ref`) |
| `host`           | `127.0.0.1` | no — bind address and reverse-proxy target                                        |
| `port`           | `8000`      | no — bind port and reverse-proxy target                                           |
| `binary`         | `omlx`      | no — program to run (resolved from uv tools, then PATH)                           |
| `api_key`        | —           | no — API key passed via `--api-key` and `Authorization` header                    |
| `ctx_length`     | —           | no — provider-level context length                                                |
| `options`        | `{}`        | no — `omlx serve` flag overrides (`memory_guard`, `no_cache`, `hf_cache`, ...)    |
| `extra_options`  | —           | no — extra raw flags appended verbatim                                            |
| `env`            | `{}`        | no — extra environment variables for the child process                            |
| `ready_timeout`  | `120`       | no — seconds to wait for HTTP startup                                             |
| `load_timeout`   | `300`       | no — timeout for `POST /v1/models/{id}/load`                                      |
| `load_max_wait`  | `600`       | no — polling deadline if the load call times out or returns 409                   |
| `vram_overrides` | `{}`        | no — map of model ID to manual VRAM override in MiB                               |
| `vram_mib`       | —           | no — provider-level manual VRAM override in MiB                                   |

After `omlx serve` answers `/v1/models`, YAALLB reads `/v1/models/status` to match the discovered model ID, calls `POST /v1/models/{id}/load`, and rewrites upstream requests to that ID.

**Engram table disk offloading (`omlx` only)** — `omlx` streams large Engram and PLE n-gram lookup tables from SSD instead of holding them in Metal VRAM.
YAALLB excludes those table tensors from the `omlx` VRAM total (adding a 32 MiB mmap allowance) while keeping backbone weights and small Engram projections resident:

- **Qwen4 / Qwen4-Exp / Qwen3.8-Flash-Next** (`qwen4*` model types): tensors whose names contain `.ngram_embedding.` (covers unsharded, `shard_<N>`, `shards.<N>`, and `.<N>.` layouts plus scales and biases).
- **DeepSeek V4.1 Flash** (`deepseek_v41`): keys listed in `omlx_deepseek_v41.engram_tables` (converted oMLX checkpoints) or tensors whose names contain `.engram.embed.` (original and MLX checkpoints).
- **Tencent Hy4 Flash** (`hy_v4_flash`, `hy_v4`): tensors whose names contain `.engram_layer.multi_head_embedding.` (covers `embedding.weight`, `embedding.scales`, and `embedding.biases` while keeping `lookup_table` and projections).

#### splash

`splash` spawns `splash serve` on load and terminates the process with SIGTERM on unload.
Each instance serves one model under `alias`, passes `--no-webui` and `--idle-release off` by default, and polls `GET /ready` until Splash returns 200.
YAALLB resolves bare binaries from `/opt/homebrew/bin`, `/usr/local/bin`, and `~/.local/bin` before `PATH`.

| key              | default     | required                                                                     |
| ---------------- | ----------- | ---------------------------------------------------------------------------- |
| `model_ref`      | —           | yes — Hugging Face model ID (`OWNER/REPO[:VARIANT]`, e.g. `:UD-Q4_K_M`)      |
| `alias`          | —           | yes — OpenAI model ID that this instance publishes                           |
| `host`           | `127.0.0.1` | no — bind address and reverse-proxy target                                   |
| `port`           | `8000`      | no — bind port and reverse-proxy target                                      |
| `binary`         | `splash`    | no — program to run (resolved from Homebrew, local bin, then PATH)           |
| `api_key`        | —           | no — API key passed via `SPLASH_API_KEY` env var and `Authorization` header  |
| `ctx_length`     | —           | no — provider-level context length (emits `--max-context`)                   |
| `options`        | `{}`        | no — `splash serve` engine, memory, cache, and sampling CLI flags            |
| `extra_options`  | —           | no — extra raw flags appended verbatim                                       |
| `env`            | `{}`        | no — extra environment variables for the child process                       |
| `ready_timeout`  | `180`       | no — seconds to wait for `GET /ready` to return 200                          |
| `vram_overrides` | `{}`        | no — map of model ID to manual VRAM override in MiB                          |
| `vram_mib`       | —           | no — provider-level manual VRAM override in MiB                              |

`options` supports all engine, memory, cache, reasoning, and sampling double-dash flags from Splash's `docs/api.md` and `splash serve --help`, including `max_memory`, `max_context`, `ple_memory`, `expert_memory`, `sparse_kv_memory`, `weights`, `kv_format`, `state_format`, `cached_states`, `idle_release`, `max_cache_disk`, `max_cache_disk_writes`, `cache_history_spacing`, `persistent_cache`, `cache_dir`, `sampling_default` (dict or list of `NAME=VALUE`), `reasoning_effort`, `default_reasoning_effort`, `thinking_token_budget`, `strict_thinking`, `thinking_end_text`, `chat_template_file`, `max_request_size`, `max_image_pixels`, `request_timeout`, `shutdown_timeout`, `queue_size`, `max_concurrent_requests`, `decode_share`, `disable_ane`, `recalibrate_ane`, `activations`, `loop_adapter`, `verify_rows`, `allow_idle_sleep`, `language_only`, `offline`, `model_dir`, `mmproj`, `revision`, `draft_model`, `draft_revision`, `served_model_name`, `announce_served_name`, `allowed_host`, `allowed_origin`, and `no_webui`.

**GPU and ANE memory residency** — YAALLB checks manual overrides first (`model_overrides.<id>.vram_mib`, then `vram_overrides.<id>`, then `vram_mib`).
Without an override, YAALLB parses GGUF headers or MLX safetensors headers in pure Python and computes unified memory residency across both GPU (Metal) and ANE (Apple Neural Engine):

- **GPU / Metal:** target weights (with `--weights auto` scaling 16-bit projections to Q8_0), PLE row cache (`--ple-memory auto` streams the table from SSD through a small RAM cache, while `off` keeps the full table resident), MoE routed experts (or `--expert-memory SIZE`), vision projector (`mmproj*.gguf` unless `--language-only`), DFlash2 draft model (quantized to 4-bit), paged KV cache (`int8` or `bf16`) plus 89 bytes/token lookup index, GDN recurrent lane states (`fp32` or `bf16`) plus SSD staging buffer, fixed runtime reserves and arenas, and ANE FFN Metal/IOSurface buffers (`AneFfn::plannedBytes`) on dense FFN targets.
- **ANE service (`aned`):** for dense FFN targets (such as `Qwen3.8-27B`) when `--disable-ane` is not set, YAALLB adds the compiled ANE program intermediate buffers held by `aned` outside Metal. `--max-memory` caps Metal residency while keeping `aned` residency in the total. MoE targets (such as `Qwen4-35B-A3B`) report zero ANE residency.

## Graceful shutdown

On exit (Ctrl-C/SIGTERM), YAALLB flushes queued and in-flight requests, then
unloads every resident model: LM Studio instances get the unload API route
called, and spawned instances (`ds4`, `llama_cpp`, `dflash-mlx`, `mlx-lm`,
`mlx-vlm`, `omlx`, `splash`) terminate their server process.

## Roadmap

Cloud API providers should be supported eventually.
