# vllm-top-nsigma

Top-nσ logits processor plugin for vLLM.

Top-nσ sampling filters tokens whose logits fall below `max(logits) - n * std(logits)`, providing a principled alternative to top-k and top-p that adapts to the logit distribution's shape.

Reference: [Top-nσ: Not All Logits Are You Need](https://arxiv.org/abs/2411.07641)

## Installation

```bash
pip install -e .
```

## Usage

### Per-request via SamplingParams

```python
from vllm import SamplingParams

params = SamplingParams(
    temperature=0.7,
    extra_sampling_params={"nsigma": 2.0},
)
```

### Server-wide default

```bash
TOP_NSIGMA_DEFAULT=2.0 vllm serve Qwen/Qwen3-8B
```

### With OpenAI-compatible API

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")
response = client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=[{"role": "user", "content": "Hello"}],
    extra_body={"extra_sampling_params": {"nsigma": 2.0}},
)
```

## How it works

For each token position, top-nσ computes:
```
threshold = max(logits) - nsigma * std(logits)
```

Tokens with logits below the threshold are masked to `-inf`. This has the effect of:
- **nsigma=1.0**: Very aggressive filtering — only tokens within 1σ of the max
- **nsigma=2.0**: Moderate filtering — standard recommendation
- **nsigma=3.0**: Permissive filtering — keeps most of the distribution
- **nsigma=0.0 or unset**: Disabled — no filtering applied
