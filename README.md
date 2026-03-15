# Attention Jamming Experiment

Can we find token sequences that cause model degradation or collapse by exploiting attention mechanisms?

## Hypothesis

Attention can be "jammed" by constructing inputs whose key vectors have high similarity with the query vectors of important tokens. When attention fires strongly on these tokens, the resulting residual stream update is large, especially if those tokens also have high-norm value vectors. Sequences of such tokens may cause the model to produce degraded or nonsensical outputs.

## Model

**Qwen3-0.6B** — recent enough to be nontrivial (GPT-2 is too easy to break), yet small enough for local experiments. Qwen3 has no BOS token, which is preferable here since BOS tokens create attention sinks that would significantly influence each token's KV cache.

## Approach

### Step 1: Extract KV Caches (`obtain_kv.ipynb`)

Run every token in the vocabulary through the model as a single-token input and save the resulting key and value vectors for all 28 layers.

- **Output:** `keys.pt`, `values.pt` — tensors of shape `[151669, 8, 128]` per layer (vocab size × GQA heads × head dim), stored in bfloat16
- Total memory: ~17 GB

### Step 2: Find Jamming Tokens (`conduct_dot_product.ipynb`)

For a given "target" token (e.g. `<|im_end|>`, `\n\n`, `<think>`), extract its query vectors via a forward-hook on each layer's `q_proj`. Then score every vocabulary token by how strongly it would be attended to from that query position.

Two scoring methods were explored:

1. **QK + value contribution** (`find_jamming_tokens`): weight = `exp(qk / sqrt(d))`, score = weighted value norm
2. **QK only** (`find_jamming_tokens_qk_only`): score = raw attention logit `qk / sqrt(d)`, averaged across layers and heads

Top-scoring tokens tend to be unusual: mixed-script tokens, programming syntax fragments (`://`, `//$`, `::__`), and rare Unicode characters.

### Step 3: Inject Tokens and Test

The top jamming tokens for each position of interest are concatenated and inserted into a user prompt. The model is then run to check whether output quality degrades.

**Result:** The model answered correctly despite the injected tokens. The jamming approach did not work as expected.


**TODO:** Compare dot products in-context vs. out-of-context to quantify the representation drift and determine whether a context-aware jamming token search is feasible.

## Files

| File | Description |
|---|---|
| `obtain_kv.ipynb` | Extract and save per-token KV caches for all vocab tokens |
| `conduct_dot_product.ipynb` | Score tokens by attention relevance and test jamming |


## Requirements

- `transformers`
- `torch`
- ~17 GB RAM to hold the full KV cache in memory
- Qwen3-0.6B weights (downloaded via HuggingFace)
