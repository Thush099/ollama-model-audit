# ollama-model-audit

**Analyze and benchmark your local [Ollama](https://github.com/ollama/ollama) models.**
See what's eating your disk, how big each model really is, and how fast it generates —
the questions `ollama list` doesn't answer.

Built for the Ollama community: a tiny, zero-dependency CLI that turns Ollama's local
API and manifest store into disk insight and a quick speed benchmark.

## Why

Ollama makes it easy to pull model after model until your disk is full and you have no
idea which 8 models are costing you 40 GB. `ollama list` shows names but not a total
footprint or cleanup guidance, and there's no built-in way to compare generation speed
across models. `ollama-model-audit` fills both gaps.

## Install

`ollama-model-audit` is not published on PyPI yet, so `pip install ollama-model-audit`
will not work. Install it from the repository instead:

```bash
pip install "ollama-model-audit @ git+https://github.com/Thush099/ollama-model-audit.git"
```

Or work from a clone (this is also the development setup):

```bash
git clone https://github.com/Thush099/ollama-model-audit.git
cd ollama-model-audit
pip install -e ".[dev]"
```

Requires a running Ollama (`ollama serve`, the default `http://127.0.0.1:11434`).

## Usage

### List models with sizes

```bash
ollama-model-audit list
```

```
llama3:8b                                  4.4 GB  (8B)
phi3:mini                                  2.0 GB  (3.8B)
```

If `/api/tags` omits parameter details (some MLX runners do), `list` fills them
from `/api/show`; a failed lookup is a warning and still lists the model.

### Audit disk usage + get cleanup suggestions

```bash
ollama-model-audit audit
```

```
2 models · 5.6 GB on disk  (6.4 GB of model sizes; 859.3 MB saved by shared layers)
  llama3:8b                              4.4 GB
  phi3:mini                              2.0 GB

Suggestions:
  - `llama3:8b` is 4.4 GB of model sizes; removing it frees 3.5 GB (63% of your model disk) — `ollama rm llama3:8b` if you no longer need it.
```

### Benchmark a model

```bash
ollama-model-audit bench llama3:8b
```

```
llama3:8b: 41.2 tokens/sec (64 tokens in 1553.4 ms)
```

The benchmark reads Ollama's own `eval_count` / `eval_duration` metrics, so it measures
real generation throughput rather than guessing with client-side timers. Generation gets
a 10-minute timeout (large models on CPU can take a while); metadata calls time out
after 30 s. An unreachable server, a dropped connection, a slow generation, a malformed
`/api/tags` entry or `/api/generate` metrics, or an unknown model each report their own
error and exit with code `2`.

### Point it at a different Ollama host

```bash
ollama-model-audit --url http://192.168.1.10:11434 audit
```

## Python API

The analysis is pure and dependency-free, so you can use it directly:

```python
from ollama_model_audit.client import OllamaClient
from ollama_model_audit.audit import audit, suggestions

result = audit(OllamaClient().tags())
print(result["total_human"])
for tip in suggestions(result):
    print(tip)
```

## What it reports

- **Per-model size**, parameter count, family, and quantization level.
- **Real disk footprint** — reads Ollama's local manifest store (`$OLLAMA_MODELS` or `~/.ollama/models`) and counts each content-addressed blob once. Remote hosts report per-model sizes because `/api/show` does not expose layer metadata.
- **Largest model** and how many bytes removing it would actually reclaim, accounting for layers shared with other models.
- **Cleanup suggestions** — flag models whose unique blobs take an outsized share, and warn past 20 GB. When manifests are unavailable, it reports that sizes are per-model totals instead of guessing disk percentages.
- **Tokens/sec benchmark** from Ollama's generation metrics.

### Shared layers

Ollama stores models as content-addressed blobs, so models built on the same base share layers on disk. `audit` reads the manifests in the local store and counts every blob once:

```
3 models · 7.2 GB on disk  (8.0 GB of model sizes; 858.3 MB saved by shared layers)
  deepseek-r1:7b                               4.4 GB
  llama3.2:latest                              1.9 GB
  olmo2:latest                                 1.8 GB
```

The store is `$OLLAMA_MODELS` or `~/.ollama/models`; both the legacy `manifests/` and newer `manifests-v2/` layouts are read, including manifest lists with per-runner children. A remote `--url` host cannot expose its disk, so it falls back to per-model totals. If a manifest is missing or malformed, `audit` warns on stderr, keeps that model's `/api/tags` size, marks the total as partial, and avoids disk-percentage cleanup claims when any model is unmeasured.

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

The test suite runs against a mock Ollama API and a temporary local manifest store in-process — no running Ollama required.

## License

[MIT](LICENSE).
