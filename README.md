# Neuron Atlas

See what the neurons of a small language model react to, and what they actually do, as a 3D scene that runs entirely in the browser.

The app opens on a finished analysis of distilgpt2, so there is nothing to download before you can explore. Load a model to run your own sentences or map a different one.

## Using it

- **Each bead is a neuron. Each cluster is a group that fires on the same thing**, such as numbers, commas or past-tense verbs. The dust around them is neurons with no clear trigger.
- **Play an example** and watch the clusters light up word by word.
- **Open a cluster.** It unfolds into the model's layers, first on the left. The panel shows real text with the words that set the group off, and what the model guesses next with the group on and off.
- **Switch it off** and the cluster goes dark while the guesses change.
- **Click a bead** to see the words that set that one neuron off, the words it pushes for, and lines to the neurons it is wired to.
- **What they produce** lists traits such as formal tone or code. Pick one to light up the neurons that push the model towards it.

Drag to turn, scroll or pinch to zoom, Shift-drag to move. Click empty space or press `Esc` to go back. Press `/` to find a group, a trait, or a neuron such as `3.1182`. Every place has its own URL, such as `#number` or `#l5-1406`.

## Development

```bash
npm install
npm run dev
```

```bash
npm test
npm run build
```

`public/example-atlas.bin` and `public/example-notes.bin` hold the bundled analysis. Rebuild them (about three minutes) whenever `src/probes.ts` or `src/corpus.ts` changes, from a folder containing distilgpt2's `config.json`, `tokenizer.json`, `tokenizer_config.json` and `model.safetensors`:

```bash
npm run build:example -- path/to/distilgpt2
```

The CPU kernels are C compiled to WebAssembly SIMD and checked in as `src/ml/kernels.wasm.ts`. After editing `src/ml/kernels.c`, run `npm run build:kernels` (needs clang and wasm-ld). `tests/reference.json` holds PyTorch's answers for one tiny model per family; `scripts/make-reference.py` regenerates it.

## How it works

1. **What sets a neuron off.** The model reads about 110 short texts, some 1,300 tokens. Each neuron's firing is compared with a list of plain yes-or-no facts about every token ("is a number", "is a past-tense verb"; see `src/corpus.ts`). A neuron joins the group whose fact it tracks best, if the correlation is at least 0.17 overall and 0.09 in each half of the text separately. Otherwise it has no clear trigger.
2. **What a group does.** The group is held at its average activation, which removes what it had to say without disturbing the rest, at the eight places it fires hardest. The change in the model's next-word guess is the group's effect. The same is done to an equal number of random neurons in the same layers, for comparison.
3. **What produces a trait.** Everything a transformer computes is added into one running vector, so the final difference between two sentences is exactly the sum of what each part added. A neuron's share is its change in activation times what it writes, measured along that difference, over two matched sentence pairs per trait. The shares of all neurons, attention and the word embeddings total 100%.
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

Group names are the best match from a fixed list, not a full account of a neuron. In distilgpt2 about half the neurons match nothing on the list, and many that do match also react to other things. The correlation on a neuron's page says how close the match is.

The on and off comparison is a real run of the model, but on a handful of places chosen because the group fires hardest there. It shows what the group can do, not what it does on average.
