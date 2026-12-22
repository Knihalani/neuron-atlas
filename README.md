# Neuron Atlas

Client-side 3D interpretability explorer for small decoder-only language models.

Neuron Atlas loads GPT-2 and GPT-NeoX `safetensors` models in the browser, runs controlled contrast probes locally, measures final-token MLP neuron activations, clusters units by effect profile, and renders the resulting functional geometry as an interactive 3D map.

## What it does

- Upload a local model folder or load a Hugging Face model ID.
- Runs inference in a Web Worker; uses a custom WebGPU transformer engine when WebGPU is available.
- Captures every MLP hidden unit across every layer.
- Scores neurons against controlled contrast dimensions including sentiment, negation, code, numeracy, dialogue, causality, certainty, narrative, and register.
- Clusters neurons by signed effect profile and projects the effect space with PCA.
- Shows per-neuron selectivity, confidence, downstream projection influence, strongest features, and activating probes.
- Switches between semantic effect space and architecture-aligned layer layout.
- Supports GPT-2 and GPT-NeoX models around the 100M-parameter scale, subject to browser memory.

## Local development

```bash
npm install
npm run dev
```

Validation:

```bash
npm test
npm run typecheck
npm run build
```

## Model input

A model folder should contain:

- `config.json`
- `model.safetensors` or sharded safetensors files
- tokenizer files (`tokenizer.json`, or the tokenizer files the model normally uses)

Built-in presets:

- `distilgpt2` — GPT-2 architecture, about 82M parameters
- `EleutherAI/pythia-70m` — GPT-NeoX architecture, about 70M parameters

## Interpretation boundary

Neuron labels are functional hypotheses derived from controlled activation contrasts, not definitive semantic truth. The influence score combines activation strength with downstream projection norm; it is a direct-leverage estimate rather than a full causal ablation of every neuron.
