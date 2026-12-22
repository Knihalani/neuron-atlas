# Neuron Atlas

See what each neuron in a small language model responds to, entirely in the browser.

The app opens on a finished analysis of distilgpt2, so there is nothing to download before you can explore. Load the model itself to run your own sentences, or map a different GPT-2 or GPT-NeoX model.

## Reading the map

- **Each square is one MLP neuron.** Its row is the concept that changes it most. Its column is its layer.
- **Colour has one meaning.** Pink fires more, blue fires less, stronger colour is a bigger gap. Grey neurons gave mixed answers across the test sentences.
- **Open a concept** to spread its neurons out by score, layer by layer.
- **Open a neuron** to see the evidence: the matched sentence pairs, its response to every concept, the sentences that fire it most and least, and the neurons that behave like it.
- **Type a sentence** to recolour the map with the model's live response. Pick any word to see the map at that point. With a neuron or concept selected, the words are coloured by its response.

| Key | Action |
| --- | --- |
| `/` | Find a concept, or a neuron such as `3.1182` |
| Arrow keys | Move between neurons on the map |
| `Enter` | Open the selected neuron's concept |
| `Esc` | Go back a level |

Every view has its own URL, such as `#negation/L5.1406`, so Back works and views of the bundled example can be shared.

## Development

```bash
npm install
npm run dev
```

```bash
npm test
npm run build
```

`public/example.atlas` holds the bundled analysis. Rebuild it whenever `src/probes.ts` changes, from a folder containing distilgpt2's `config.json`, `tokenizer.json`, `tokenizer_config.json` and `model.safetensors`:

```bash
npm run build:example -- path/to/distilgpt2
```

## How it works

1. The model reads 64 test sentences: two matched pairs for each of 16 concepts, where a pair differs mainly in that concept. The activation of every MLP neuron is recorded at the last token.
2. Each neuron's activations are expressed in standard deviations (σ) from its own average.
3. A neuron's score for a concept is its response with the concept minus its response without it, averaged over the pairs. Its row is the concept with the largest score in either direction.
4. If either pair moves it less than 0.5σ in that direction, the neuron is marked as mixed and drawn grey.

Inference runs in a Web Worker on a custom WebGPU engine, with a CPU fallback. Weights are cached by the browser after the first download. Model files and sentences never leave the machine.

## Loading a model

Use the model menu for a preset or any Hugging Face model ID, or drop a folder anywhere on the page. A folder needs `config.json`, the tokenizer files, and `.safetensors` weights (single file or sharded). Models up to roughly 160M parameters are practical.

## How far to trust it

Labels are hypotheses. Two sentence pairs per concept is a small test, and with thousands of neurons some will match by chance. Use a label as a lead, then check it with your own sentences.
