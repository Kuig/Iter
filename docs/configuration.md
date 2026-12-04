# Configuration

Iter reads two JSON files from the **current working directory**, falling back to the
package root for `config.json`. Both are gitignored; the committed `.example` files are
the templates. See [ARCHITECTURE.md](../ARCHITECTURE.md) for why paths resolve this way.

### `config.json`

```json
{
  "provider": "ollama",
  "model_name": "gemma4:12b",
  "embedding_provider": "ollama",
  "embedding_model": "bge-m3",
  "temperature": null,
  "thinking": false,
  "timeout": 600,
  "context_size": null,
  "keep_alive_minutes": 20,
  "spare_gpu": false
}
```

### `secrets.json` (do not commit)

```json
{
  "google_api_key": "your-key-here",
  "anthropic_api_key": "your-key-here"
}
```

---

## Field reference (`AppConfig`)
Loaded from `config.json`. Holds the **model settings** that are not saved in presets:

| Field | Default | Meaning |
|---|---|---|
| `provider` | `"ollama"` | AI provider name |
| `model_name` | `"gemma4:12b"` | Main generation model |
| `embedding_provider` | `"ollama"` | AI provider name for embeddings |
| `embedding_model` | `"bge-m3"` | Model used for cosine similarity |
| `temperature` | `null` | Sampling temperature. `null` leaves it to the provider (for Ollama, the Modelfile) |
| `thinking` | `false` | Enable extended thinking / reasoning mode where the provider supports it |
| `timeout` | `600` | Timeout in seconds for each attempt of an AI call. Failed attempts are retried by UnifiedAiClient, so one call can take several times this long |
| `context_size` | `null` | Ollama context window (`num_ctx`). `null` leaves the model default |
| `keep_alive_minutes` | `20` | How long Ollama keeps the model loaded once idle. `-1` keeps it forever, `0` unloads it after each request |
| `spare_gpu` | `false` | Leave the local GPU to the models already on it. See [Sharing the GPU with a calling model](#sharing-the-gpu-with-a-calling-model) |

Ollama is always reached at the UnifiedAiClient default address, `http://localhost:11434`.

## Sharing the GPU with a calling model

Iter may be started by a model that runs on the same Ollama server, through the MCP tools
or by an agent running `iter run`. Loading Iter's own model on the GPU can then evict the
caller's model, which has to reload, or exhaust the VRAM. With `spare_gpu` on, every AI
call, every embedding and the warm-up check what the server holds before they are sent:

- A model already in memory, on the GPU or the CPU, is used where it is and as it is: its
  own context window wins over `context_size`, and its residency over `keep_alive_minutes`.
  Asking for the caller's own model therefore shares it instead of reloading it.
- A model that is not in memory loads on the CPU while another model holds GPU memory,
  and normally when the GPU is free. A run on the CPU is much slower; the log marks each
  such call with "on the CPU, to spare the GPU".

Cloud providers are unaffected, since nothing loads on this machine. LM Studio and llama.cpp
cannot steer where a model loads, so a run with `spare_gpu` on refuses them before sending
anything; the GUI warns when one of them is selected. The `run` command overrides the
setting for one run with `--gpu-policy spare` or `--gpu-policy normal`, and the MCP tools
with their `spare_gpu` argument.

## Saving from the GUI

The sidebar exposes every one of these fields. The provider and model fields are menus
filled from what is available now: local servers that answer and cloud providers with a key
in `secrets.json`. The embedding menus offer only the providers and models able to embed. A
saved value that is not available stays selected, with a warning. When a provider cannot
list its models, the model becomes a text field. **Refresh providers and models** reloads
the lists, for example after starting Ollama. **Save as default** writes them to
`./config.json` in the workspace folder, and reports the path it wrote. Loading falls back
to the package root, but saving never writes inside an installed package.

## When settings take effect

Provider settings are registered with UnifiedAiClient by `AppConfig.apply_to_client()`,
which each interface calls when its settings become effective: at startup for the CLI and
the MCP tools, and on each Run for the GUI, where the user can change them between runs.
The timeout is registered with both the generation and the embedding provider, and the
generation model is then warmed up, sparing the GPU when `spare_gpu` asks it to. `spare_gpu`
itself is never registered: it travels with each call, because the state of the GPU
changes from one call to the next. A failed warm-up is reported as a warning; the first AI
call reports the actual error. The call is idempotent, so an unchanged run re-registers
nothing and skips the warm-up.
