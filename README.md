# Neuron Atlas

A small language model, drawn as it is and running in your browser. See every number it computes for a sentence, why it picked the next word, and what each neuron reacts to.

The app opens on finished runs of distilgpt2, so there is nothing to download before you can explore. Load a model to read your own sentences or map a different one.

## What you are looking at

The 3D view is the model itself, to scale: one cell is one number. Nothing is placed for looks.

- **Bottom to top** is the order the model works in. The current word goes in at the bottom, and the predicted word comes out at the top.
- **Left:** the layer's attention heads. Each square is a head's real pattern: rows are words doing the reading, columns are words being read.
- **Middle:** the running state, a list of numbers every layer adds to.
- **Right:** the layer's neurons, in the order they have in the weights file. Height is activation. Orange is above zero, blue below.
- **Connecting bars** show how far attention and neurons pushed the final guess, orange up and blue down.
- **The words down the right side** are what the model would have guessed if it had stopped there.

## Using it

- **Pick a word** in the sentence (or use the arrow keys) to see the model's state right after it.
- **This guess** breaks the predicted word's score into layers, neurons and attention heads. The parts add up to it exactly.
- **Click a layer, a head or a neuron** to open it. A head shades the words it reads. A neuron shows the words that set it off, the words it pushes for, and lines to the neurons it is wired to.
- **Neuron groups** collects neurons that fire on the same thing, such as numbers or past-tense verbs, and lights them up where they really sit. Switch a group off to see how the guesses change.
- **Traits** shows which neurons push the model towards, say, a formal tone or code.

Drag to turn, scroll or pinch to zoom, Shift-drag to move. Click empty space or press `Esc` to go back. Press `/` to find a group, a trait, or a neuron such as `3.1182`. Every place has its own URL, such as `#number`, `#layer-3`, `#l5-h3` or `#l5-1406`.

## Development

```bash
npm install
npm run dev
```

```bash
npm test
npm run build
```

`public/example-atlas.bin`, `example-notes.bin` and `example-traces.bin` hold the bundled analysis. Rebuild them (about three minutes) whenever `src/probes.ts` or `src/corpus.ts` changes, from a folder containing distilgpt2's `config.json`, `tokenizer.json`, `tokenizer_config.json` and `model.safetensors`:

```bash
npm run build:example -- path/to/distilgpt2
```

Add `traces` to that command to redo only the example sentences, which takes seconds.

The CPU kernels are C compiled to WebAssembly SIMD and checked in as `src/ml/kernels.wasm.ts`. After editing `src/ml/kernels.c`, run `npm run build:kernels` (needs clang and wasm-ld). `tests/reference.json` holds PyTorch's answers for one tiny model per family; `scripts/make-reference.py` regenerates it.

## How it works

1. **Why this word.** One run records every activation, attention pattern and intermediate state. The final score of a word is a dot product with the running state, and the state is a sum of what each part wrote, so each part's push is its own dot product. The last rescaling step is held at the value it had. Scores are in logits, measured against the average word. The guess part-way up is the state at that point sent straight to the output.
2. **What sets a neuron off.** The model reads about 110 short texts, some 1,300 tokens. Each neuron's firing is compared with a list of plain yes-or-no facts about every token ("is a number", "is a past-tense verb"; see `src/corpus.ts`). A neuron joins the group whose fact it tracks best, if the correlation is at least 0.17 overall and 0.09 in each half of the text separately. Otherwise it has no clear trigger.
3. **What a group does.** The group is held at its average activation, which removes what it had to say without disturbing the rest, at the eight places it fires hardest. The change in the model's next-word guess is the group's effect. The same is done to an equal number of random neurons in the same layers, for comparison.
4. **What produces a trait.** Everything a transformer computes is added into one running vector, so the final difference between two sentences is exactly the sum of what each part added. A neuron's share is its change in activation times what it writes, measured along that difference, over two matched sentence pairs per trait. The shares of all neurons, attention and the word embeddings total 100%.
5. **What a neuron says and who it talks to.** Read from the weights alone: its output direction compared with every common word, and with what every later neuron looks for. This ignores the layers in between, so it is most reliable late in the model.

Speed comes from reading only the parts of a checkpoint that are needed, in parallel; running all test sentences as one packed batch; and multiplying weights in the format they were published in, without converting them. The mapping runs in a Web Worker on WebGPU, or on WebAssembly SIMD where there is no GPU. Single sentences always use the latter. Model files and sentences never leave the machine.

## Loading a model

Use the model menu for a preset or any public Hugging Face model ID, or drop a folder anywhere on the page. A folder needs `config.json`, the tokenizer (`tokenizer.json`, or `vocab.json` with `merges.txt`), and the weights.

| | Supported |
| --- | --- |
| Families | GPT-2, GPT-Neo (TinyStories), GPT-NeoX (Pythia), OPT, Llama (SmolLM), Mistral, Qwen2 |
| Weights | `.safetensors` or PyTorch `.bin`, single or sharded, float32, float16 or bfloat16 |
| Size | Built for models up to about 135M parameters. Larger ones may run out of browser memory. |

PyTorch files are read as data. Nothing inside them is ever executed.

## How far to trust it

Pushes count only what a part wrote directly. A neuron that mattered by changing what later layers did gets no credit for that here. The guesses from early layers can look like nonsense, because the state there isn't yet in the form the output expects. The stored example runs round activations to one byte.

Group names are the best match from a fixed list, not a full account of a neuron. In distilgpt2 about half the neurons match nothing on the list, and many that do match also react to other things. The correlation on a neuron's page says how close the match is.

The on and off comparison is a real run of the model, but on a handful of places chosen because the group fires hardest there. It shows what the group can do, not what it does on average.
