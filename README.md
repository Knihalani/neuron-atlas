# Neuron Atlas

See what every neuron in a small language model does, in 3D, entirely in the browser: what it reacts to, which neurons act alike, which ones produce a given characteristic, and what each one makes the model say.

The app opens on a finished analysis of distilgpt2, so there is nothing to download before you can explore. Load a model to run your own sentences or map a different one.

## Reading the map

- **Each disc is a layer**, from input on the left to output on the right. **Each pillar is one MLP neuron.**
- **Neurons that react alike stand together**, at the same place on every disc, so you can follow one kind of effect through the whole model.
- **Colour has one meaning.** Pink fires more, blue fires less. Taller means stronger. Flat grey neurons gave mixed answers across the test sentences.
- **Choose a concept** to see what reacts to it, then switch to *Produces it* to see which neurons actually supply that characteristic in the model's output.
- **Choose a group or a layer** to isolate it.
- **Choose a neuron** to see its evidence, the words it makes likelier or less likely, and lines to the neurons it listens to and speaks to.
- **Type a sentence** and watch it pass through the model word by word.
- **Flat** shows the same neurons as a chart of concepts by layers.

Drag to turn, scroll or pinch to zoom, Shift-drag to move, double-click empty space to reset.

| Key | Action |
| --- | --- |
| `/` | Find a concept, a group, or a neuron such as `3.1182` |
| Left, Right | Same group, previous or next layer |
| Up, Down | Stronger or weaker neuron in the group |
| `0` | Reset the view |
| `Esc` | Go back a level |

Every place has its own URL, such as `#negation/L5.1406` or `#group-3/layer-4`, so Back works and views of the bundled example can be shared.

## Development

```bash
npm install
npm run dev
```

```bash
npm test
npm run build
```

`public/example.atlas` and `public/example.notes` hold the bundled analysis. Rebuild them whenever `src/probes.ts` changes, from a folder containing distilgpt2's `config.json`, `tokenizer.json`, `tokenizer_config.json` and `model.safetensors`:

```bash
npm run build:example -- path/to/distilgpt2
```

The CPU kernels are C compiled to WebAssembly SIMD and checked in as `src/ml/kernels.wasm.ts`. After editing `src/ml/kernels.c`, run `npm run build:kernels` (needs clang and wasm-ld). `tests/reference.json` holds PyTorch's answers for one tiny model per family; `scripts/make-reference.py` regenerates it.

## How it works

1. **Reactions.** The model reads 64 test sentences: two matched pairs for each of 16 concepts, where a pair differs mainly in that concept. Every MLP neuron is recorded at the last token, in standard deviations (σ) from its own average. Its score for a concept is its response with the concept minus its response without it. If either pair moves it less than 0.5σ in that direction, it is marked as mixed.
2. **Groups.** Neurons are clustered by the shape of their 16 scores, regardless of strength (k-means on unit vectors). Neurons that no sentence changed form a group of their own.
3. **What produces a concept.** Everything a transformer computes is added into one running vector, so the final difference between two sentences is exactly the sum of what each part added. A neuron's share is its change in activation times what it writes, measured along that difference. The shares of all neurons, attention and the word embeddings total 100%.
4. **What a neuron says and who it talks to.** Read from the weights alone: its output direction compared with every common word, and with what every later neuron looks for. This ignores the layers in between, so it is most reliable late in the model.

Speed comes from reading only the parts of a checkpoint that are needed, in parallel; running all test sentences as one packed batch; and multiplying weights in the format they were published in, without converting them. Inference runs in a Web Worker on WebGPU, or on WebAssembly SIMD where there is no GPU. Model files and sentences never leave the machine.

## Loading a model

Use the model menu for a preset or any public Hugging Face model ID, or drop a folder anywhere on the page. A folder needs `config.json`, the tokenizer (`tokenizer.json`, or `vocab.json` with `merges.txt`), and the weights.

| | Supported |
| --- | --- |
| Families | GPT-2, GPT-Neo (TinyStories), GPT-NeoX (Pythia), OPT, Llama (SmolLM), Mistral, Qwen2 |
| Weights | `.safetensors` or PyTorch `.bin`, single or sharded, float32, float16 or bfloat16 |
| Size | Built for models up to about 135M parameters. Larger ones may run out of browser memory. |

PyTorch files are read as data. Nothing inside them is ever executed.

## How far to trust it

Labels are hypotheses. Two sentence pairs per concept is a small test, and with thousands of neurons some will match by chance. Use a label as a lead, then check it with your own sentences.
