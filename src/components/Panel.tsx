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
  const cluster = useAtlas((s) => s.cluster);
  const layer = useAtlas((s) => s.layer);
  const live = !!reading;
  useEffect(() => { scroller.current?.scrollTo(0, 0); }, [concept, cluster, layer, neuron, live]);

  return (
    <aside className="panel" ref={scroller} aria-label="Details">
      {neuron !== null ? <NeuronView atlas={atlas} neuron={neuron} />
        : concept !== null ? <ConceptView atlas={atlas} concept={concept} />
          : cluster !== null ? <GroupView atlas={atlas} cluster={cluster} />
            : reading ? <ReadingView atlas={atlas} />
              : layer !== null ? <LayerView atlas={atlas} layer={layer} />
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

const percent = (share: number) => `${share < 0 ? '−' : '+'}${Math.abs(share * 100).toFixed(1)}%`;

/** Indexes of the `limit` neurons with the largest `value`, among those `among` allows. */
function strongest(count: number, value: (n: number) => number, limit: number, among: (n: number) => boolean = () => true): number[] {
  const found: Array<[number, number]> = [];
  for (let n = 0; n < count; n++) {
    if (!among(n)) continue;
    const v = value(n);
    if (found.length === limit && v <= found[limit - 1][1]) continue;
    found.push([n, v]);
    found.sort((a, b) => b[1] - a[1]);
    if (found.length > limit) found.pop();
  }
  return found.map(([n]) => n);
}

function GroupRows({ atlas, groups }: { atlas: Atlas; groups: Array<{ id: number; size: number }> }) {
  const go = useAtlas((s) => s.go);
  const setHover = useAtlas((s) => s.setHover);
  return (
    <ul className="rows">
      {groups.map((group) => (
        <li key={group.id}>
          <button className="row group-row" onClick={() => go({ cluster: group.id, neuron: null })} onPointerMove={() => setHover({ cluster: group.id })} onPointerLeave={() => setHover({ cluster: null })}>
            <span>{atlas.clusters[group.id].label}</span><b>{number(group.size)}</b>
          </button>
        </li>
      ))}
    </ul>
  );
}

function Overview({ atlas }: { atlas: Atlas }) {
  const flat = useAtlas((s) => s.view === 'flat');
  const example = atlas.pairs.find((pair) => atlas.concepts[pair.concept].id === 'negation') ?? atlas.pairs[0];
  return (
    <>
      <h1>What every neuron in {atlas.model.name.split('/').pop()} does</h1>
      <p>
        {flat
          ? 'Each square is a neuron. Its row is the concept that changes it most, and its column is its layer.'
          : `Each disc is one of the model’s ${atlas.model.layerCount} layers, and each pillar is a neuron. Neurons that react to the same things stand together, in the same place on every disc.`}
      </p>
      <h2>Groups of neurons</h2>
      <GroupRows atlas={atlas} groups={atlas.clusters} />
      <h2>How this is measured</h2>
      <p>The model reads pairs of sentences that differ in one concept, such as negation:</p>
      <PairText atlas={atlas} pair={example} />
      <p>
        A neuron that fires more on the first is <b className="more">pink</b>, and one that fires less
        is <b className="less">blue</b>. {flat ? 'Stronger colour' : 'A taller pillar'} means a bigger gap.
      </p>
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

function GroupView({ atlas, cluster }: { atlas: Atlas; cluster: number }) {
  const go = useAtlas((s) => s.go);
  const group = atlas.clusters[cluster];
  const profile = useMemo(() => atlas.concepts
    .map((item, c) => ({ concept: c, label: item.label, value: group.profile[c] }))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value)), [atlas, group]);
  const top = useMemo(() => strongest(atlas.neuronCount, (n) => Math.abs(atlas.score[n]), 8, (n) => atlas.cluster[n] === cluster && atlas.consistent[n] === 1), [atlas, cluster]);
  const perLayer = useMemo(() => {
    const counts = new Array<number>(atlas.model.layerCount).fill(0);
    atlas.cluster.forEach((k, n) => { if (k === cluster) counts[Math.floor(n / atlas.model.intermediateSize)]++; });
    return counts;
  }, [atlas, cluster]);
  const most = Math.max(...perLayer);

  return (
    <>
      <h1>{group.label}</h1>
      <p>
        {group.silent
          ? `None of the test sentences changed these ${number(group.size)} neurons at all. They may be unused, or wait for something the tests don’t contain.`
          : `${number(group.size)} neurons react to the ${atlas.concepts.length} concepts in this same pattern.`}
      </p>
      <h2>Where they are</h2>
      <div className="layers">
        {perLayer.map((count, l) => (
          <button key={l} title={`Layer ${l}: ${number(count)}`} aria-label={`Layer ${l}, ${number(count)} neurons`} onClick={() => go({ layer: l })}>
            <i style={{ height: `${(count / most) * 100}%` }} />
            {(perLayer.length < 16 || l % 5 === 0) && <span>{l}</span>}
          </button>
        ))}
      </div>
      {!group.silent && <>
        <h2>Average reaction</h2>
        <Bars rows={profile} onPick={(c) => go({ concept: c, neuron: null })} />
        {top.length > 0 && <>
          <h2>Strongest members</h2>
          <ul className="rows">{top.map((n) => <NeuronRow key={n} atlas={atlas} neuron={n} value={signed(atlas.score[n])} />)}</ul>
        </>}
      </>}
    </>
  );
}

function LayerView({ atlas, layer }: { atlas: Atlas; layer: number }) {
  const size = atlas.model.intermediateSize;
  const groups = useMemo(() => {
    const counts = new Uint32Array(atlas.clusters.length);
    for (let n = layer * size; n < (layer + 1) * size; n++) counts[atlas.cluster[n]]++;
    return [...counts].map((count, id) => ({ id, size: count })).filter((item) => item.size).sort((a, b) => b.size - a.size);
  }, [atlas, layer, size]);
  const top = useMemo(() => strongest(atlas.neuronCount, (n) => Math.abs(atlas.score[n]), 8, (n) => Math.floor(n / size) === layer && atlas.consistent[n] === 1), [atlas, layer, size]);
  const last = atlas.model.layerCount - 1;
  return (
    <>
      <h1>Layer {layer}</h1>
      <p>
        {number(size)} neurons. {layer === 0 ? 'The first layer: it works most directly on the words themselves.'
          : layer === last ? 'The last layer: what it writes goes straight into choosing the next word.'
            : `It reads what layers 0 to ${layer - 1} wrote, and writes for the ${last - layer === 1 ? 'one layer' : `${last - layer} layers`} after it.`}
      </p>
      <h2>Clearest neurons</h2>
      <ul className="rows">{top.map((n) => <NeuronRow key={n} atlas={atlas} neuron={n} value={signed(atlas.score[n])} />)}</ul>
      <h2>Groups here</h2>
      <GroupRows atlas={atlas} groups={groups} />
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

  const width = atlas.concepts.length;
  const { drivers, share } = useMemo(() => {
    const at = (n: number) => atlas.contributions[n * width + concept];
    let sum = 0;
    for (let n = 0; n < atlas.neuronCount; n++) sum += at(n);
    return { drivers: strongest(atlas.neuronCount, (n) => Math.abs(at(n)), 8), share: sum };
  }, [atlas, concept, width]);

  return (
    <>
      <h1>{spec.label}</h1>
      <p className="lead">{spec.description}</p>
      <h2>Neurons that produce it</h2>
      <p>
        How much of the difference this concept makes to the model’s final state each neuron supplies. All neurons
        together supply {Math.round(share * 100)}%; the rest comes from attention and the words themselves.
      </p>
      <ul className="rows">
        {drivers.map((n) => <NeuronRow key={n} atlas={atlas} neuron={n} named value={percent(atlas.contributions[n * width + concept])} />)}
      </ul>
      <h2>Neurons that react to it</h2>
      <p>
        {number(total)} neurons react to this more than to any other concept. {number(agreed)} of them clearly
        moved the same way on both sentence pairs. The rest gave mixed answers.
      </p>
      {more.length > 0 && <>
        <h3 className="more">Fire more</h3>
        <ul className="rows">{more.map((n) => <NeuronRow key={n} atlas={atlas} neuron={n} named value={signed(atlas.score[n])} />)}</ul>
      </>}
      {less.length > 0 && <>
        <h3 className="less">Fire less</h3>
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
  const known = useAtlas((s) => (s.explanation?.neuron === neuron ? s.explanation : null));
  const running = useAtlas((s) => s.engine === 'ready' || atlas.backend === 'example');
  const produces = useMemo(() => atlas.concepts
    .map((item, c) => ({ concept: c, label: item.label.toLowerCase(), share: atlas.contributions[neuron * atlas.concepts.length + c] }))
    .filter((item) => Math.abs(item.share) >= 0.005)
    .sort((a, b) => Math.abs(b.share) - Math.abs(a.share))
    .slice(0, 3), [atlas, neuron]);
  const group = atlas.clusters[atlas.cluster[neuron]];

  return (
    <>
      <div className="panel-top">
        <span>Layer {layer}, neuron {neuron % atlas.model.intermediateSize}</span>
        <button className="icon" aria-label="Close neuron" onClick={() => go({ neuron: null })}>
          <svg viewBox="0 0 16 16"><path d="m4 4 8 8M12 4l-8 8" /></svg>
        </button>
      </div>
      <h1>
        {group.silent ? 'Never fired in the tests'
          : atlas.consistent[neuron]
            ? <>Fires <em className={tone(score)}>{score > 0 ? 'more' : 'less'}</em> with {label}</>
            : <>Mixed answers on {label}</>}
      </h1>
      {!group.silent && <p>
        {atlas.consistent[neuron]
          ? `Both sentence pairs moved it the same way, by ${Math.abs(score).toFixed(1)}σ on average.`
          : `One sentence pair moved it and the other didn’t back that up, so ${label} may not be what it tracks.`}
      </p>}
      <p>
        Group: <button className="link" onClick={() => go({ cluster: atlas.cluster[neuron], neuron: null })}>{group.label.toLowerCase()}</button>
      </p>
      {responses && reading && (
        <p className="live">
          <b className={tone(responses[neuron])}>{signed(responses[neuron])}σ</b> at “{reading.tokens[token].trim() || '↵'}” in your sentence
        </p>
      )}

      <h2>What it does to the output</h2>
      {known ? (
        <dl className="says">
          <dt className="more">Makes likelier</dt><dd>{known.promotes.map((word, i) => <q key={i}>{word.trim() || word}</q>)}</dd>
          <dt className="less">Makes less likely</dt><dd>{known.suppresses.map((word, i) => <q key={i}>{word.trim() || word}</q>)}</dd>
        </dl>
      ) : <p>{running ? 'Working it out…' : 'Run a sentence to load the model and see this.'}</p>}
      <p>
        {produces.length > 0
          ? <>Its share of the model’s sense of {produces.map((item, i) => <span key={item.concept}>{i > 0 && ', '}{item.label} <b className={tone(item.share)}>{percent(item.share)}</b></span>)}.</>
          : 'It supplies less than 0.5% of any concept tested.'}
        {' '}It writes more strongly than {Math.round(atlas.outputRank[neuron] * 100)}% of neurons.
      </p>

      <h2>Why it has this label</h2>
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

      {known && known.fedBy.length > 0 && <>
        <h2>Listens to</h2>
        <p>Earlier neurons that write what this one looks for. Negative ones quiet it.</p>
        <LinkRows atlas={atlas} links={known.fedBy} />
      </>}
      {known && known.feeds.length > 0 && <>
        <h2>Speaks to</h2>
        <p>Later neurons that look for what this one writes.</p>
        <LinkRows atlas={atlas} links={known.feeds} />
      </>}

      <h2>Neurons that behave like it</h2>
      <p>How closely their reactions to all the concepts match.</p>
      <ul className="rows">
        {alike.map((item) => <NeuronRow key={item.neuron} atlas={atlas} neuron={item.neuron} value={`${Math.round(item.similarity * 100)}%`} />)}
      </ul>
    </>
  );
}

function LinkRows({ atlas, links }: { atlas: Atlas; links: Array<{ neuron: number; weight: number }> }) {
  return <ul className="rows">{links.map((link) => <NeuronRow key={link.neuron} atlas={atlas} neuron={link.neuron} value={signed(link.weight, 2)} />)}</ul>;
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
