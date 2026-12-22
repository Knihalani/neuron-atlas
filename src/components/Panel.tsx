import { useEffect, useMemo, useRef } from 'react';
import { signed } from '../color';
import { useConceptReadings, useTokenResponses } from '../hooks';
import { similarNeurons } from '../ml/analyze';
import { neuronName, useAtlas } from '../store';
import type { Atlas } from '../types';

const number = (value: number) => value.toLocaleString('en-US');
const tone = (value: number) => (value >= 0 ? 'more' : 'less');

export function Panel({ atlas }: { atlas: Atlas }) {
  const concept = useAtlas((s) => s.concept);
  const neuron = useAtlas((s) => s.neuron);
  const reading = useAtlas((s) => s.reading);
  const scroller = useRef<HTMLElement>(null);
  const view = neuron !== null ? 'neuron' : concept !== null ? 'concept' : reading ? 'reading' : 'overview';
  useEffect(() => { scroller.current?.scrollTo(0, 0); }, [view, concept, neuron]);

  return (
    <aside className="panel" ref={scroller} aria-label="Details">
      {neuron !== null ? <NeuronView atlas={atlas} neuron={neuron} />
        : concept !== null ? <ConceptView atlas={atlas} concept={concept} />
          : reading ? <ReadingView atlas={atlas} />
            : <Overview atlas={atlas} />}
    </aside>
  );
}

function NeuronRow({ atlas, neuron, value, named }: { atlas: Atlas; neuron: number; value: string; named?: boolean }) {
  const go = useAtlas((s) => s.go);
  const setHover = useAtlas((s) => s.setHover);
  const lit = useAtlas((s) => s.hover.neuron === neuron);
  return (
    <li>
      <button
        className={lit ? 'row lit' : 'row'}
        onClick={() => go({ neuron })}
        onPointerMove={() => setHover({ neuron })}
        onPointerLeave={() => setHover({ neuron: null })}
      >
        <span>{named ? neuronName(atlas, neuron) : atlas.concepts[atlas.concept[neuron]].label}</span>
        <span className="row-id">{named ? '' : neuronName(atlas, neuron)}</span>
        <b className={value.includes('−') ? 'less' : value.includes('+') ? 'more' : ''}>{value}</b>
      </button>
    </li>
  );
}

function Overview({ atlas }: { atlas: Atlas }) {
  const clearest = useMemo(() => {
    const best = new Int32Array(atlas.concepts.length).fill(-1);
    for (let n = 0; n < atlas.neuronCount; n++) {
      if (!atlas.consistent[n]) continue;
      const c = atlas.concept[n];
      if (best[c] < 0 || Math.abs(atlas.score[n]) > Math.abs(atlas.score[best[c]])) best[c] = n;
    }
    return [...best].filter((n) => n >= 0).sort((a, b) => Math.abs(atlas.score[b]) - Math.abs(atlas.score[a]));
  }, [atlas]);
  const example = atlas.pairs.find((pair) => atlas.concepts[pair.concept].id === 'negation') ?? atlas.pairs[0];

  return (
    <>
      <h1>What each neuron in {atlas.model.name.split('/').pop()} responds to</h1>
      <p>
        Every square is one of its {number(atlas.neuronCount)} neurons. The row is the concept that changes
        it most. The column is its layer, from first to last. Pick a concept to open it, or a square to see its evidence.
      </p>
      <h2>How a neuron gets its row</h2>
      <p>The model reads pairs of sentences that differ in one concept, such as negation:</p>
      <PairText atlas={atlas} pair={example} />
      <p>
        A neuron that fires more on the first is <b className="more">pink</b>, and one that fires less
        is <b className="less">blue</b>. The stronger the colour, the bigger the gap.
      </p>
      <h2>Clearest neuron for each concept</h2>
      <ul className="rows">
        {clearest.map((n) => <NeuronRow key={n} atlas={atlas} neuron={n} value={signed(atlas.score[n])} />)}
      </ul>
      <details>
        <summary>How far to trust this</summary>
        <p>
          Scores are in standard deviations (σ) of each neuron’s own response across {atlas.probes.length} test
          sentences. Each concept is tested with only two pairs, and with this many neurons some will match by
          luck. Read a label as a lead to check with your own sentences, not as a fact about the neuron.
        </p>
      </details>
    </>
  );
}

function ConceptView({ atlas, concept }: { atlas: Atlas; concept: number }) {
  const spec = atlas.concepts[concept];
  const { total, agreed, more, less } = useMemo(() => {
    const members: number[] = [];
    let all = 0;
    for (let n = 0; n < atlas.neuronCount; n++) {
      if (atlas.concept[n] !== concept) continue;
      all++;
      if (atlas.consistent[n]) members.push(n);
    }
    members.sort((a, b) => atlas.score[b] - atlas.score[a]);
    return {
      total: all,
      agreed: members.length,
      more: members.filter((n) => atlas.score[n] > 0).slice(0, 6),
      less: members.filter((n) => atlas.score[n] < 0).slice(-6).reverse(),
    };
  }, [atlas, concept]);

  return (
    <>
      <h1>{spec.label}</h1>
      <p className="lead">{spec.description}</p>
      <p>
        {number(total)} neurons react to this more than to any other concept. {number(agreed)} of them clearly
        moved the same way on both sentence pairs. The rest are grey.
      </p>
      {more.length > 0 && <>
        <h2>Fire more with it</h2>
        <ul className="rows">{more.map((n) => <NeuronRow key={n} atlas={atlas} neuron={n} named value={signed(atlas.score[n])} />)}</ul>
      </>}
      {less.length > 0 && <>
        <h2>Fire less with it</h2>
        <ul className="rows">{less.map((n) => <NeuronRow key={n} atlas={atlas} neuron={n} named value={signed(atlas.score[n])} />)}</ul>
      </>}
      <h2>Sentences used to test it</h2>
      {atlas.pairs.filter((pair) => pair.concept === concept).map((pair) => <PairText key={pair.withConcept} atlas={atlas} pair={pair} />)}
    </>
  );
}

function NeuronView({ atlas, neuron }: { atlas: Atlas; neuron: number }) {
  const go = useAtlas((s) => s.go);
  const responses = useTokenResponses(atlas);
  const reading = useAtlas((s) => s.reading);
  const token = useAtlas((s) => s.token);
  const concept = atlas.concept[neuron];
  const spec = atlas.concepts[concept];
  const score = atlas.score[neuron];
  const label = spec.label.toLowerCase();
  const pairs = atlas.pairs.filter((pair) => pair.concept === concept);
  const width = atlas.probes.length;
  // One scale for all of this neuron's pairs, so their gaps can be compared.
  const reach = Math.max(3, ...pairs.flatMap((pair) => [pair.withConcept, pair.without]).map((p) => Math.abs(atlas.responses[neuron * width + p])));
  const layer = Math.floor(neuron / atlas.model.intermediateSize);

  const profile = useMemo(() => atlas.concepts
    .map((item, c) => ({ concept: c, label: item.label, value: atlas.scores[neuron * atlas.concepts.length + c] }))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value)), [atlas, neuron]);
  const ranked = useMemo(() => atlas.probes
    .map((probe, p) => ({ prompt: probe.prompt, value: atlas.responses[neuron * width + p] }))
    .sort((a, b) => b.value - a.value), [atlas, neuron, width]);
  const alike = useMemo(() => similarNeurons(atlas, neuron), [atlas, neuron]);

  return (
    <>
      <div className="panel-top">
        <span>Layer {layer}, neuron {neuron % atlas.model.intermediateSize}</span>
        <button className="icon" aria-label="Close neuron" onClick={() => go({ neuron: null })}>
          <svg viewBox="0 0 16 16"><path d="m4 4 8 8M12 4l-8 8" /></svg>
        </button>
      </div>
      <h1>
        {atlas.consistent[neuron]
          ? <>Fires <em className={tone(score)}>{score > 0 ? 'more' : 'less'}</em> with {label}</>
          : <>Mixed answers on {label}</>}
      </h1>
      <p>
        {atlas.consistent[neuron]
          ? `Both sentence pairs moved it the same way, by ${Math.abs(score).toFixed(1)}σ on average.`
          : `One sentence pair moved it and the other didn’t back that up, so ${label} may not be what it tracks.`}
        {' '}It writes to the model’s output more strongly than {Math.round(atlas.outputRank[neuron] * 100)}% of neurons.
      </p>
      {responses && reading && (
        <p className="live">
          <b className={tone(responses[neuron])}>{signed(responses[neuron])}σ</b> at “{reading.tokens[token].trim() || '↵'}” in your sentence
        </p>
      )}

      <h2>The evidence</h2>
      {pairs.map((pair) => (
        <PairText key={pair.withConcept} atlas={atlas} pair={pair} reach={reach}
          values={[atlas.responses[neuron * width + pair.withConcept], atlas.responses[neuron * width + pair.without]]} />
      ))}

      <h2>Response to every concept</h2>
      <Bars rows={profile} onPick={(c) => go({ concept: c, neuron: null })} />

      <h2>Sentences that fire it most</h2>
      <Quotes items={ranked.slice(0, 4)} />
      <h2>And least</h2>
      <Quotes items={ranked.slice(-3).reverse()} />

      <h2>Neurons that behave like it</h2>
      <p>Outlined on the map. The number is how closely their responses match.</p>
      <ul className="rows">
        {alike.map((item) => <NeuronRow key={item.neuron} atlas={atlas} neuron={item.neuron} value={`${Math.round(item.similarity * 100)}%`} />)}
      </ul>
    </>
  );
}

function ReadingView({ atlas }: { atlas: Atlas }) {
  const reading = useAtlas((s) => s.reading)!;
  const token = useAtlas((s) => s.token);
  const go = useAtlas((s) => s.go);
  const responses = useTokenResponses(atlas)!;
  const readings = useConceptReadings(atlas)!;
  const rows = useMemo(() => atlas.concepts
    .map((item, c) => ({ concept: c, label: item.label, value: readings[token][c] }))
    .sort((a, b) => b.value - a.value), [atlas, readings, token]);
  const top = useMemo(() => {
    const order: number[] = [];
    for (let n = 0; n < atlas.neuronCount; n++) if (atlas.consistent[n]) order.push(n);
    return order.sort((a, b) => responses[b] - responses[a]).slice(0, 10);
  }, [atlas, responses]);
  const word = reading.tokens[token].trim() || '↵';
  const lead = rows[0];

  return (
    <>
      <h1>{lead.value > 0.75
        ? <>Strongest at “{word}”: {lead.label.toLowerCase()}</>
        : <>Nothing stands out at “{word}”</>}</h1>
      <p>
        The model has read as far as “{word}”. Each bar shows how far that concept’s neurons have moved in their
        usual direction, compared with the test sentences.
      </p>
      {token === 0 && <p className="live">Models treat the first word of any text unusually, so expect odd readings here.</p>}
      <h2>Concepts</h2>
      <Bars rows={rows} onPick={(c) => go({ concept: c, neuron: null })} />
      <h2>Neurons furthest above their usual</h2>
      <p>“&gt;+20” means a neuron that hardly moved for the test sentences woke up for yours.</p>
      <ul className="rows">
        {top.map((n) => <NeuronRow key={n} atlas={atlas} neuron={n} value={signed(responses[n])} />)}
      </ul>
    </>
  );
}

function Bars({ rows, onPick }: { rows: Array<{ concept: number; label: string; value: number }>; onPick: (concept: number) => void }) {
  const reach = Math.max(2, ...rows.map((row) => Math.abs(row.value)));
  const setHover = useAtlas((s) => s.setHover);
  return (
    <ul className="bars">
      {rows.map((row) => (
        <li key={row.concept}>
          <button onClick={() => onPick(row.concept)} onPointerMove={() => setHover({ concept: row.concept })} onPointerLeave={() => setHover({ concept: null })}>
            <span>{row.label}</span>
            <i><u className={tone(row.value)} style={{ width: `${Math.abs(row.value) / reach * 50}%` }} /></i>
            <b>{signed(row.value)}</b>
          </button>
        </li>
      ))}
    </ul>
  );
}

function Quotes({ items }: { items: Array<{ prompt: string; value: number }> }) {
  return (
    <ul className="quotes">
      {items.map((item) => <li key={item.prompt}><q>{item.prompt}</q><b className={tone(item.value)}>{signed(item.value)}</b></li>)}
    </ul>
  );
}

/** Marks the words of `text` that are not shared, in order, with `other`. */
export function differingWords(text: string, other: string): Array<{ word: string; differs: boolean }> {
  const a = text.split(/(\s+)/);
  const b = other.split(/(\s+)/);
  const length = Array.from({ length: a.length + 1 }, () => new Uint16Array(b.length + 1));
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      length[i][j] = a[i] === b[j] ? length[i + 1][j + 1] + 1 : Math.max(length[i + 1][j], length[i][j + 1]);
    }
  }
  const out: Array<{ word: string; differs: boolean }> = [];
  let j = 0;
  for (let i = 0; i < a.length; i++) {
    while (j < b.length && a[i] !== b[j] && length[i][j + 1] >= length[i + 1][j]) j++;
    const shared = j < b.length && a[i] === b[j];
    if (shared) j++;
    out.push({ word: a[i], differs: !shared && a[i].trim() !== '' });
  }
  return out;
}

function PairText({ atlas, pair, values, reach = 4 }: { atlas: Atlas; pair: Atlas['pairs'][number]; values?: [number, number]; reach?: number }) {
  const texts = [atlas.probes[pair.withConcept].prompt, atlas.probes[pair.without].prompt];
  const place = (value: number) => 50 + Math.max(-1, Math.min(1, value / reach)) * 50;
  // When most words differ, marking them all marks nothing.
  const words = differingWords(texts[0], texts[1]).filter((part) => part.word.trim());
  const alikeEnough = words.filter((part) => part.differs).length <= words.length / 2;
  const direction = values ? tone(values[0] - values[1]) : '';
  return (
    <figure className="pair">
      {texts.map((text, i) => (
        <div className="pair-line" key={i}>
          <i className={i ? 'dot hollow' : 'dot'} aria-label={i ? 'Without the concept' : 'With the concept'} role="img" />
          <p>{differingWords(text, texts[1 - i]).map((part, k) => part.differs && alikeEnough ? <mark key={k}>{part.word}</mark> : part.word)}</p>
          {values && <b>{signed(values[i])}</b>}
        </div>
      ))}
      {values && (
        <div className={`gap ${direction}`} aria-hidden="true">
          <i className="gap-span" style={{ left: `${Math.min(place(values[0]), place(values[1]))}%`, width: `${Math.abs(place(values[0]) - place(values[1]))}%` }} />
          <i className="dot" style={{ left: `${place(values[0])}%` }} />
          <i className="dot hollow" style={{ left: `${place(values[1])}%` }} />
        </div>
      )}
    </figure>
  );
}
