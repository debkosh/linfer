# Two machines, one model

What we learned serving a model too big for one machine across two Apple
Silicon Macs, measured in December 2026. linfer does not set this up for you
yet; this page is the recipe and the reasons, so the next run starts here.

The setup: two 256 GB M-series Macs joined by a Thunderbolt cable, serving
GLM-5.3 (a large mixture-of-experts model with DeepSeek-style sparse
attention; its 3-bit GGUF is 262 GB) to an agent workload of long tool-calling sessions.

## The answer

Use **llama.cpp's RPC mode** with a 3-bit GGUF (unsloth
`GLM-5.3-UD-IQ3_XXS`, 262 GB in 7 files). Machine B runs `llama-server`;
machine A runs `ggml-rpc-server` and holds the layers that do not fit on B.
Layers run in turn (pipeline), so little data crosses the cable and a plain
TCP link over Thunderbolt is enough.

We dropped exo (1.0.71): it crashed under long-context load, did not
recover on its own, prefilled long prompts far slower, and gave wrong
answers at long context with one of the two builds we tried; see below.

## Measured

One run per cell, so differences under about 10% are noise. Speed is
decode tokens per second for one stream; "first word" is the wait at 54k
tokens of prompt.

| Setup | tok/s at 2k / 20k / 54k | first word at 54k | 4 streams at once | tools | long-context recall |
|---|---|---|---|---|---|
| **llama.cpp RPC, IQ3_XXS** | 15.2 / 14.5 / 13.1 | 5 min | 29 / 27 / 24 combined | 8/9 | **9/9** |
| exo Pipeline, MLX 4-bit | 18 / 14 / out of memory | crashed | 20k × 2 timed out | — | 6/6 at 2k and 20k |
| exo Pipeline, MLX 3–6-bit | 13.2 / 12.1 / 10.8 | 10.5 min | queued one at a time | 8/9 | 2k passed |
| exo Tensor (RDMA), MLX 3–6-bit | 16.3 / 14.7 / 12.6 | 18 min | works to 20k; crashed at 54k × 2 | hung | **3/9: junk at 20k and 54k** |

Recall is the `linfer bench` context suite: a code hidden at 10%, 50% and
90% of a 2k, 20k and 54k prompt.

## Why not exo

- **Wrong answers past 2k tokens with the 3–6-bit build.** It passed recall
  at 2k and returned junk at 20k and 54k. GLM-5.3's sparse attention only
  uses its indexer past 2,048 tokens, so a broken indexer looks fine on
  short prompts. That build ships its own model code (`model_file`), which
  crashed exo's pipeline wrapper, so we disabled it and let exo's own GLM
  code load the weights; exo's pinned mlx-lm predates GLM-5.3's shared
  indexers (mlx-lm #1410, October 2026). The 4-bit build, with no bundled
  code, passed recall at 20k, so the fault is that combination, not exo
  as such. Either way: test recall at 20k or more before trusting a runtime
  with a new architecture.
- **Crashes under load.** In Tensor mode, two or more 54k streams ran one
  Mac out of GPU memory (a SIGABRT in the Metal allocator). After the
  second crash exo kept a stuck runner and answered nothing until it was
  reset by hand.
- **Surprising model handling.** It downloads the whole model on every node,
  silently re-downloads any file whose size differs from Hugging Face, and
  loads the repo's bundled `model_file` code even with
  `trust_remote_code=false`.
- **RDMA does help speed**: Tensor mode decoded 10–20% faster than Pipeline
  and a little faster than llama.cpp at short context. It does not make up
  for the above.

## Setting it up

Use the same llama.cpp release on both machines (we used b13074; its macOS
build ships `ggml-rpc-server`). Addresses below are examples: Thunderbolt
gives each Mac a link-local 169.254.x.x address, shown by `ifconfig`.

Machine A (the helper), bound to its Thunderbolt address only:

```sh
ggml-rpc-server -H 169.254.1.67 -p 50052
```

Machine B (the server), with the model files local to it:

```sh
llama-server \
  -m GLM-5.3-UD-IQ3_XXS-00001-of-00007.gguf \
  --rpc 169.254.1.67:50052 \
  -ngl 999 -fa on --jinja -c 262144 -np 4 \
  --alias glm-5.3 --host 169.254.119.227 --port 8090
```

- llama.cpp splits layers by each device's free memory. The weights cross
  the cable once at load (a few minutes); after that each token moves only
  activations.
- MLA keeps the KV cache small: 262k context across 4 slots fits beside the
  weights.
- The log line `listening on` means ready. Check with `GET /health`.
- Run both under a supervisor that restarts them, and start A before B.
- If clients reach the pair over the LAN, either bind `llama-server` to the
  LAN address or forward a LAN port to it. [tcpfwd.py](two-machines/tcpfwd.py)
  is the small forwarder we used.

## Gotchas

- **Thunderbolt addresses change on reboot.** Anything that names them
  (`--rpc`, `--host`, a forwarder) breaks after a restart. Read them at
  start-up, or give the Thunderbolt Bridge fixed addresses.
- **macOS Local Network privacy.** A Homebrew `socat` run by a background
  service got "No route to host" to the link-local peer, while Apple's
  `/usr/bin/python3` and `curl` worked. Use Apple-signed binaries for
  anything that talks to the peer, or grant the permission in a GUI session.
- **Long prompts are prefill-bound.** At 54k tokens llama.cpp waits about 5
  minutes before the first word, so agent workloads with growing context
  feel this more than decode speed.
- **Keep the machines awake.** `caffeinate -ims` under the supervisor.
- **Keep other big models off both machines.** Each side holds its share
  of the weights for good (140 GB on the helper here). When Ollama on the
  helper loaded a 136 GB model for another user, the Mac swapped to 98% and
  the split model slowed down. A second, faster model belongs on a third
  machine.
- **Stop a runtime gently** before deleting it, one machine at a time, and
  check each is still reachable before moving on.

## GLM-5.3 reasons at maximum unless told otherwise

GLM-5.3's chat template writes `Reasoning Effort: Max` into every prompt
unless the request sets `reasoning_effort` to `low` or `high`. It also keeps
every earlier turn's thinking in the prompt (`clear_thinking` defaults to
false). On agent tasks that meant single steps of about 12,000 thinking
tokens and investigations timing out at 75 minutes.

Per request, with no server change:

```json
{"reasoning_effort": "low", "chat_template_kwargs": {"clear_thinking": true}}
```

Measured on three security-investigation tickets that all timed out at the
default (minutes per ticket):

| Setting | ticket 1 | ticket 2 | ticket 3 |
|---|---|---|---|
| default (Max) | timed out | timed out | timed out |
| `high` | 23.7 | 50.0 | 23.0 |
| **`low` + `clear_thinking`** | **17.6** | **13.9** | **20.8** |
| a q8 Qwen model on one machine, for scale | 26.8 | 23.4 | 20.7 |

Quality held at `low`: the same answers as `high`, with one wrong detail
on ticket 3 in both.

There is no switch that turns thinking off, and the template treats any
value other than `low` or `high` as Max, including the `"none"` that clients
send to stop a model thinking (for example while summarising). A top-level
`reasoning_effort` also overrides one in `chat_template_kwargs`.
[glm53-none-nothink.patch](two-machines/glm53-none-nothink.patch) changes
the template so `"none"` means no thinking (an empty `<think></think>`) and
leaves everything else as it was. Save the model's template (`GET /props`,
field `chat_template`), apply the patch, and start `llama-server` with
`--chat-template-file`. Check the result with `POST /apply-template`, which
renders a prompt without running the model.

llama.cpp also has `--reasoning-budget N` for a hard cap on thinking tokens,
but it is server-wide and caps every request.

## What linfer could do

Most of this is mechanical and belongs in linfer: an `rpc` peer in the
config, finding the Thunderbolt addresses at start-up, starting the helper
first, health-checking both, sizing the split, and per-model request
defaults such as the reasoning settings above.
