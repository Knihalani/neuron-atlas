import { useMemo, useRef, useState } from 'react';
import { signed } from '../color';
import { fromInput } from '../files';
import { neuronName, parseNeuron, useAtlas } from '../store';
import type { Atlas, ModelSource } from '../types';

export function Header({ atlas }: { atlas: Atlas | null }) {
  const job = useAtlas((s) => s.job);
  const cancel = useAtlas((s) => s.cancelJob);
  const go = useAtlas((s) => s.go);
  return (
    <header className="top">
      <button className="brand" onClick={() => go({ concept: null, neuron: null })}>
        <svg viewBox="0 0 20 20" aria-hidden="true">
          <rect className="m" x="1" y="1" width="5" height="5" rx="1.2" /><rect className="m" x="1" y="7.5" width="5" height="5" rx="1.2" /><rect className="m" x="1" y="14" width="5" height="5" rx="1.2" />
          <rect className="m" x="7.5" y="1" width="5" height="5" rx="1.2" /><rect className="n" x="7.5" y="7.5" width="5" height="5" rx="1.2" /><rect className="l" x="7.5" y="14" width="5" height="5" rx="1.2" />
          <rect className="n" x="14" y="1" width="5" height="5" rx="1.2" /><rect className="l" x="14" y="7.5" width="5" height="5" rx="1.2" />
        </svg>
        Neuron Atlas
      </button>
      {atlas && <ModelMenu atlas={atlas} />}
      {job && (
        <div className="job" role="status">
          <span>{job.detail}</span>
          <progress value={job.progress} max={1} />
          <button className="quiet" onClick={cancel}>Cancel</button>
        </div>
      )}
      {atlas && <Find atlas={atlas} />}
    </header>
  );
}

const PRESETS = [
  { repoId: 'distilgpt2', note: '18,432 neurons, 353 MB' },
  { repoId: 'EleutherAI/pythia-70m', note: '12,288 neurons, 166 MB' },
];

function ModelMenu({ atlas }: { atlas: Atlas }) {
  const openModel = useAtlas((s) => s.openModel);
  const menu = useRef<HTMLDivElement>(null);
  const folder = useRef<HTMLInputElement>(null);
  const files = useRef<HTMLInputElement>(null);
  const [repo, setRepo] = useState('');
  const open = (source: ModelSource) => {
    menu.current?.hidePopover();
    openModel(source);
  };
  const pickFiles = (event: React.ChangeEvent<HTMLInputElement>) => {
    const chosen = event.target.files?.length ? fromInput(event.target.files) : null;
    event.target.value = '';
    if (chosen) open({ kind: 'files', files: chosen });
  };
  const running = { example: 'Precomputed example', webgpu: 'Running on your GPU', cpu: 'Running on your CPU' }[atlas.backend];

  return (
    <>
      <button className="model" popoverTarget="model-menu">
        {atlas.model.name}
        <svg viewBox="0 0 16 16" aria-hidden="true"><path d="m4 6 4 4 4-4" /></svg>
      </button>
      <div id="model-menu" popover="auto" ref={menu} className="menu">
        <p className="menu-now">
          <b>{atlas.model.name}</b>
          {(atlas.model.parameterCount / 1e6).toFixed(0)}M parameters, {atlas.model.layerCount} layers of {atlas.model.intermediateSize.toLocaleString('en-US')} neurons. {running}.
        </p>
        {atlas.warnings.map((warning) => <p className="menu-now" key={warning}>{warning}</p>)}
        <h2>Map another model</h2>
        {PRESETS.map((preset) => (
          <button key={preset.repoId} className="menu-item" onClick={() => open({ kind: 'repo', repoId: preset.repoId })}>
            {preset.repoId.split('/').pop()}<span>{preset.note}</span>
          </button>
        ))}
        <form onSubmit={(event) => {
          event.preventDefault();
          if (repo.trim()) open({ kind: 'repo', repoId: repo.trim() });
        }}>
          <label htmlFor="repo">Any GPT-2 or GPT-NeoX model on Hugging Face</label>
          <div className="field">
            <input id="repo" value={repo} onChange={(event) => setRepo(event.target.value)} placeholder="owner/model" autoComplete="off" spellCheck={false} />
            <button className="primary" disabled={!repo.trim()}>Map it</button>
          </div>
        </form>
        <p className="menu-files">
          Or open one from this computer: <button onClick={() => folder.current?.click()}>choose a folder</button> or <button onClick={() => files.current?.click()}>choose files</button>.
          You can also drop a folder anywhere. It needs config.json, the tokenizer files and .safetensors weights.
        </p>
        <p className="menu-now">Everything runs in this browser. Your files and sentences are never uploaded.</p>
        <input ref={folder} type="file" multiple hidden {...{ webkitdirectory: '' }} onChange={pickFiles} />
        <input ref={files} type="file" multiple hidden onChange={pickFiles} />
      </div>
    </>
  );
}

function Find({ atlas }: { atlas: Atlas }) {
  const go = useAtlas((s) => s.go);
  const [text, setText] = useState('');
  const [active, setActive] = useState(0);
  const [open, setOpen] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const results = useMemo(() => {
    const query = text.trim().toLowerCase();
    if (!query) return [];
    const neuron = parseNeuron(atlas, query);
    if (neuron !== null) {
      return [{ key: 'n', title: neuronName(atlas, neuron), note: `${atlas.concepts[atlas.concept[neuron]].label} ${signed(atlas.score[neuron])}`, place: { neuron } }];
    }
    return atlas.concepts
      .map((concept, index) => ({ key: concept.id, title: concept.label, note: concept.description, place: { concept: index, neuron: null } }))
      .filter((item) => `${item.title} ${item.note}`.toLowerCase().includes(query))
      .sort((a, b) => Number(b.title.toLowerCase().includes(query)) - Number(a.title.toLowerCase().includes(query)))
      .slice(0, 6);
  }, [atlas, text]);

  const choose = (index: number) => {
    const result = results[index];
    if (!result) return;
    go(result.place);
    setText('');
    setOpen(false);
    input.current?.blur();
  };

  return (
    <div className="find">
      <input
        ref={input}
        id="find"
        role="combobox"
        aria-expanded={open && results.length > 0}
        aria-controls="find-results"
        aria-activedescendant={open && results[active] ? `find-${results[active].key}` : undefined}
        aria-label="Find a concept or neuron"
        placeholder="Find a concept, or a neuron like 3.1182"
        value={text}
        autoComplete="off"
        spellCheck={false}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onChange={(event) => { setText(event.target.value); setActive(0); setOpen(true); }}
        onKeyDown={(event) => {
          if (event.key === 'ArrowDown') { event.preventDefault(); setActive((i) => Math.min(results.length - 1, i + 1)); }
          if (event.key === 'ArrowUp') { event.preventDefault(); setActive((i) => Math.max(0, i - 1)); }
          if (event.key === 'Enter') choose(active);
        }}
      />
      <kbd>/</kbd>
      {open && text.trim() && (
        <ul id="find-results" role="listbox">
          {results.map((result, i) => (
            <li
              key={result.key}
              id={`find-${result.key}`}
              role="option"
              aria-selected={i === active}
              onPointerMove={() => setActive(i)}
              onPointerDown={(event) => { event.preventDefault(); choose(i); }}
            >{result.title}<span>{result.note}</span></li>
          ))}
          {!results.length && <li className="none">Nothing matches. Layers run 0 to {atlas.model.layerCount - 1}, neurons 0 to {(atlas.model.intermediateSize - 1).toLocaleString('en-US')}.</li>}
        </ul>
      )}
    </div>
  );
}
