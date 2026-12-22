# Prerequisites

Setup requirements for running Granite Switch tutorials.

## Hardware Requirements

| Tutorial Type | GPU Required |
|---------------|--------------|
| Quickstart (micro model) | Yes (CUDA) |
| HuggingFace Scripts (3B) | Yes (CUDA) |
| vLLM/Mellea (8B) | Yes (CUDA) |
| Large Models (30B) | Yes (CUDA) |

## Software Requirements

### Python Version

Python 3.11 – 3.13 is required.

### Base Installation

```bash
pip install "granite-switch"
```

### HuggingFace Backend

For direct model inference with HuggingFace Transformers:

```bash
pip install "granite-switch[hf]"
```

This includes:
- `transformers` for model loading and generation
- `torch` with CUDA support

Composing models needs the `compose` extra as well: `pip install "granite-switch[hf,compose]"`.

### vLLM Backend

For production inference with vLLM:

```bash
pip install "granite-switch[vllm]"    # vLLM 0.26.x - 0.32.x (CUDA 13+, PyTorch 2.11+)
```

This includes:
- `vllm>=0.26.0,<0.33.0` for high-performance inference
- Tensor parallelism support for multi-GPU setups

### Mellea Integration

Mellea provides high-level wrapper functions for adapter invocation:

```bash
pip install mellea
```

### Notebook Dependencies

For running Jupyter notebooks:

```bash
pip install jupyter chromadb tqdm httpx python-dotenv
```

## Model Access

### Base Models

Available on [HuggingFace Hub](https://huggingface.co/ibm-granite):

| Model | Size | Use Case |
|-------|------|----------|
| `ibm-granite/granite-4.0-micro` | 3B | Quick demos, testing |
| `ibm-granite/granite-4.1-3b` | 3B | Development, single GPU |
| `ibm-granite/granite-4.1-8b` | 8B | Production, single GPU |
| `ibm-granite/granite-4.1-30b` | 30B | Production, multi-GPU |

### Adapter Libraries

Official IBM Granite adapter libraries (r1.0):

| Library | Adapters | Purpose |
|---------|----------|---------|
| [ibm-granite/granitelib-rag-r1.0](https://huggingface.co/ibm-granite/granitelib-rag-r1.0) | 5 | RAG adapters (rewrite, answerability, citations, etc.) |
| [ibm-granite/granitelib-core-r1.0](https://huggingface.co/ibm-granite/granitelib-core-r1.0) | 3 | Core adapters (certainty, requirements, attributions) |
| [ibm-granite/granitelib-guardian-r1.0](https://huggingface.co/ibm-granite/granitelib-guardian-r1.0) | 4 | Guardian adapters (harm check, policy, factuality, etc.) |

### HuggingFace Authentication

For accessing gated models:

```bash
# Interactive login
huggingface-cli login

# Or set token directly
export HF_TOKEN=your_token_here
```

## Starting a vLLM Server

For tutorials using Mellea or the vLLM backend:

```bash
# Single GPU
python -m vllm.entrypoints.openai.api_server \
    --model <path-or-hf-repo> \
    --port 8000 \
    --host 0.0.0.0

# Multi-GPU (tensor parallelism)
python -m vllm.entrypoints.openai.api_server \
    --model <path-or-hf-repo> \
    --port 8000 \
    --host 0.0.0.0 \
    --tensor-parallel-size 2
```

Verify the server is running:

```bash
curl http://localhost:8000/v1/models
```

## External Resources

| Resource | URL | Description |
|----------|-----|-------------|
| Mellea | https://github.com/generative-computing/mellea | Framework for adapter invocation |
| Granite Models | https://huggingface.co/ibm-granite | Official IBM Granite models |
| Granite Libraries | https://huggingface.co/collections/ibm-granite/granite-libraries | Adapter libraries collection |
| vLLM Docs | https://docs.vllm.ai/ | vLLM documentation |

## Next Steps

Once prerequisites are installed, proceed to:

1. **[Hello Mellea](notebooks/hello_mellea.ipynb)** - Mellea adapters with vLLM (recommended start)
2. **[Hello Adapter](notebooks/hello_adapter.ipynb)** - Minimal HuggingFace example
3. **[Learning Paths](README.md#learning-paths)** - Choose your path based on use case
