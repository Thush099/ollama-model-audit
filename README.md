# ollama-model-audit

Shows how much disk your local [Ollama](https://github.com/ollama/ollama) models really use, which one is worth removing, and how fast each one generates.

[![CI](https://github.com/Thush099/ollama-model-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/Thush099/ollama-model-audit/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Terminal output of ollama-model-audit audit on sample data: five models add up to 39.8 GB but use 25.0 GB on disk because three of them share layers, followed by cleanup suggestions](docs/demo.svg)

*Sample data from the fake server in [`examples/`](examples/fake_ollama.py), not real models.*

## Why

Ollama stores models as layers and keeps each layer once. If you build three variants of one model with different system prompts, each is listed at full size while the weights exist on disk only once. Adding up the listed sizes overstates your usage, and deleting one of the variants frees almost nothing.

This tool reads Ollama's manifests to count each layer once. In the run above the sizes add up to 39.8 GB, but the disk holds 25.0 GB.

## Quick start

You need Python 3.10 or newer, and Ollama running at its default address, `http://127.0.0.1:11434`.

```bash
git clone https://github.com/Thush099/ollama-model-audit.git
cd ollama-model-audit
python3 -m venv .venv && source .venv/bin/activate
pip install .

ollama-model-audit audit
```

No Ollama? Start the sample server with `python examples/fake_ollama.py`, then run the two lines it prints in a second terminal, with the venv activated there too (`source .venv/bin/activate`).

To install without cloning (it is not on PyPI):

```bash
pip install "ollama-model-audit @ git+https://github.com/Thush099/ollama-model-audit.git"
```

## Commands

| Command | What it does |
|---|---|
| `ollama-model-audit list` | Models by size, with parameter counts |
| `ollama-model-audit audit` | Real disk use, bytes saved by sharing, cleanup suggestions |
| `ollama-model-audit bench MODEL` | Generation speed in tokens per second |

`bench` prints one line. This one is from the sample server, which pretends to run at 40 tokens per second:

```
coder:30b: 40.0 tokens/sec (64 tokens in 1600.0 ms)
```

Change the run with `--prompt "..."` and `--num-predict 256`. Options that apply to every command go before it:

```bash
ollama-model-audit --url http://192.168.1.10:11434 audit   # another machine
ollama-model-audit --verbose audit                         # debug logging on stderr
```

Nothing is ever deleted. Suggestions print the `ollama rm` command for you to run yourself.

<details>
<summary>Errors, timeouts and missing data</summary>

- An unreachable server, a dropped connection, an unknown model or a malformed response prints one error line and exits with code `2`.
- Metadata calls time out after 30 seconds. Generation gets 10 minutes, because large models on a CPU are slow.
- If `/api/tags` leaves out model details, `list` fills them in from `/api/show`. A failed lookup is a warning and the model is still listed.
- The store is `$OLLAMA_MODELS` or `~/.ollama/models`. Both the `manifests/` and `manifests-v2/` layouts are read, including manifest lists with one entry per runner.
- If a manifest is missing or malformed, `audit` warns on stderr, uses that model's listed size and marks the total as partial. It then leaves out removal savings, because it cannot know which layers are shared.

</details>

## Python API

```python
from ollama_model_audit.audit import apply_layers, audit, suggestions
from ollama_model_audit.client import OllamaClient
from ollama_model_audit.store import layers_for_model

result = audit(OllamaClient().tags())
apply_layers(result, {m["name"]: layers_for_model(m["name"]) for m in result["models"]})

for model in result["models"]:
    print(model["name"], model["quantization"], model["reclaimable_bytes"])
print(suggestions(result))
```

`reclaimable_bytes` is what removing that one model would free.

## How it works

```mermaid
flowchart LR
    A["Ollama API: /api/tags"] --> C["Audit"]
    B["Local manifests"] --> D["Layers by digest"]
    D --> C
    C --> E["Disk total and suggestions"]
    F["Ollama API: /api/generate"] --> G["Tokens per second"]
```

- **Manifests, not only the API.** Ollama's HTTP API reports a size per model but not its layers, so sharing cannot be seen from there. The manifest files list each layer's digest and size.
- **Suggestions use reclaimable bytes.** A model is suggested for removal only if the layers that no other model uses are more than half of your total. A large model that shares its weights is not flagged, since removing it would not help.
- **Ollama's own timing.** Speed comes from `eval_count` and `eval_duration` in the response, so network time and model loading do not distort it.
- **No guessing.** When layer data is incomplete, the output says so and drops the percentages rather than estimating them.
- **No dependencies.** It uses only the Python standard library.

## Limitations

- Real disk use needs access to the manifest files. With `--url` pointing at another machine you get per-model sizes only.
- `bench` is a single short run, useful for a rough comparison. It does not repeat, warm up or measure prompt processing.
- Sizes use 1 GB = 1024³ bytes, so they look slightly smaller than figures based on 1000³.

## Development

```bash
pip install -e ".[dev]"
pytest -q
ruff check . && ruff format --check .
mypy ollama_model_audit
```

The tests use a mock Ollama API and a temporary manifest store, so Ollama does not need to be running. See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE)
