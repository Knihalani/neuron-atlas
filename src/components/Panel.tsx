import { useEffect, useMemo, useRef, useState } from 'react';
import { PATTERNS, type Family } from '../corpus';
import { distinct, fullScale, heatLevel, isPiece, looksAt, mark, points, pushOf, useTrait, visible } from '../hooks';
import { hottest } from '../ml/analyze';
import { MOVERS } from '../ml/trace';
import { headName, neuronName, topTokens, useAtlas } from '../store';
import type { Atlas, Effect, Group, Guess, Trace } from '../types';

const FAMILIES: Record<Family, string> = {
  symbols: 'Punctuation and code', numbers: 'Numbers and time', names: 'Names and places', grammar: 'Grammar', words: 'Word shapes', mood: 'Tone and topic', unclear: 'Unexplained',
};
const count = (value: number) => value.toLocaleString('en-US');
const percent = (value: number) => `${(value * 100).toFixed(value > 0 && value < 0.0095 ? 1 : 0)}%`;
const signOf = (value: number) => (Math.abs(value) < 0.05 ? 'none' : value < 0 ? 'down' : 'up');

export function Panel({ atlas }: { atlas: Atlas }) {
  const { group, neuron, trait, head, tab, trace, token } = useAtlas((s) => s);
  const box = useRef<HTMLElement>(null);
  useEffect(() => { box.current?.scrollTo(0, 0); }, [group, neuron, trait, head, tab]);
  return (
    <aside className="panel" ref={box} aria-label="Details">
      {neuron !== null ? <NeuronView atlas={atlas} neuron={neuron} key={neuron} />
        : head !== null ? trace && <HeadView atlas={atlas} trace={trace} token={token} head={head} />
          : group !== null ? <GroupView atlas={atlas} group={atlas.groups[group]} key={group} />
            : trait !== null ? <TraitView atlas={atlas} trait={trait} />
              : <Index atlas={atlas} />}
    </aside>
  );
}

function Back({ children }: { children: React.ReactNode }) {
  const back = useAtlas((s) => s.back);
  return <button className="back" onClick={back}><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M10 3 5 8l5 5" /></svg>{children}</button>;
}

function GroupRow({ group, children }: { group: Group; children: React.ReactNode }) {
  const go = useAtlas((s) => s.go);
  const setHover = useAtlas((s) => s.setHover);
  return (
    <li>
      <button
        className="row" onClick={() => go({ group: group.id })}
        onPointerEnter={() => setHover({ group: group.id })} onPointerLeave={() => setHover({ group: null })}
        onFocus={() => setHover({ group: group.id })} onBlur={() => setHover({ group: null })}
      >{group.label}<span>{children}</span></button>
    </li>
  );
}

/** A neuron in a list, lit up in the scene while pointed at. */
function NeuronRow({ atlas, neuron, note, children }: { atlas: Atlas; neuron: number; note: React.ReactNode; children?: React.ReactNode }) {
  const go = useAtlas((s) => s.go);
  const setHover = useAtlas((s) => s.setHover);
  return (
    <li>
      <button className="row" onClick={() => go({ neuron })} onPointerEnter={() => setHover({ neuron })} onPointerLeave={() => setHover({ neuron: null })}>
        <b>{neuronName(atlas, neuron)}</b><small>{note}</small><span>{children}</span>
      </button>
    </li>
  );
}

const TABS = [['word', 'This guess'], ['groups', 'Neuron groups'], ['traits', 'Traits']] as const;

function Index({ atlas }: { atlas: Atlas }) {
  const { tab, setTab, go, trace, token } = useAtlas((s) => s);
  const families = (Object.keys(FAMILIES) as Family[])
    .map((family) => ({ family, groups: atlas.groups.filter((group) => group.family === family) })).filter((item) => item.groups.length);
  return (
    <>
      <div className="tabs" role="tablist">
        {TABS.map(([id, label]) => <button key={id} role="tab" aria-selected={tab === id} onClick={() => setTab(id)}>{label}</button>)}
      </div>
      {tab === 'word' && (trace ? <WordView atlas={atlas} trace={trace} token={token} /> : <p className="wait">Reading a first sentence…</p>)}
      {tab === 'groups' && (
        <>
          <p className="lead">Neurons grouped by what sets them off. Point at a group to see where its neurons sit in the model.</p>
          {families.map(({ family, groups }) => (
            <section key={family}>
              <h2>{FAMILIES[family]}</h2>
              <ul>{groups.map((group) => <GroupRow key={group.id} group={group}>{count(group.size)}</GroupRow>)}</ul>
            </section>
          ))}
        </>
      )}
      {tab === 'traits' && (
        <>
          <p className="lead">Pick a trait to see which neurons push the model’s state towards it.</p>
          <ul>{atlas.concepts.map((concept, c) => <li key={concept.id}><button className="row" onClick={() => go({ trait: c })}>{concept.label}</button></li>)}</ul>
        </>
      )}
    </>
  );
}

/** Why the model guessed this word: the answer, how it formed layer by layer, and what pushed for it. */
function WordView({ atlas, trace, token }: { atlas: Atlas; trace: Trace; token: number }) {
  const { go, layer, show, setShow, setHover } = useAtlas((s) => s);
  const { layerCount: L, headCount: H } = atlas.model;
  if (token >= trace.tokens.length) return null;
  const guesses = trace.guesses[token];
  const answer = guesses[guesses.length - 1];
  const word = visible(answer[0].word);
  const heads = Array.from({ length: L * H }, (_, h) => ({ head: h, push: trace.headPush[token * L * H + h] })).sort((a, b) => Math.abs(b.push) - Math.abs(a.push)).slice(0, 5);
  const neurons = Array.from({ length: Math.min(8, MOVERS) }, (_, i) => ({ neuron: trace.movers[token * MOVERS + i], push: trace.moverPush[token * MOVERS + i] }));
  const before = trace.tokens.slice(trace.lead, token + 1).join('').trim();
  return (
    <>
      <h1>Why “{word}”?</h1>
      <p className="lead">After “{before.length > 60 ? `…${before.slice(-56)}` : before}”, the model’s best guess for the next word is “{word}”.</p>
      <table className="bars">
        <caption className="sr-only">Likeliest next words</caption>
        <tbody>{answer.slice(0, 4).map((guess, i) => (
          <tr key={i}><th scope="row">{visible(guess.word)}</th><td><i style={{ width: `${(guess.p / answer[0].p) * 100}%` }} /></td><td>{percent(guess.p)}</td></tr>
        ))}</tbody>
      </table>

      <h2>How the guess formed</h2>
      <p className="note">Every layer adds to one running state. Points show how far each part pushed “{word}” up or down.</p>
      <table className="stack">
        <thead><tr><th>Layer</th><th>Attention</th><th>Neurons</th><th>Best guess so far</th></tr></thead>
        <tbody>
          {Array.from({ length: L }, (_, i) => L - 1 - i).map((l) => {
            const stop = trace.stops.indexOf(l + 1);
            const [attention, own] = [trace.attentionPush[token * L + l], trace.neuronsPush[token * L + l]];
            return (
              <tr key={l} className={layer === l ? 'open' : undefined}>
                <th scope="row"><button onClick={() => go(layer === l ? {} : { layer: l })} aria-label={`Open layer ${l}`}>{l}</button></th>
                <td className={signOf(attention)}>{points(attention)}</td>
                <td className={signOf(own)}>{points(own)}</td>
                <td>{stop < 0 ? '' : <q>{visible(guesses[stop][0].word)}</q>}</td>
              </tr>
            );
          })}
          <tr className="in"><th scope="row">In</th><td colSpan={2} className={signOf(trace.startPush[token])}>{points(trace.startPush[token])}</td><td><q>{visible(guesses[0][0].word)}</q></td></tr>
        </tbody>
        <tfoot><tr><th scope="row">Sum</th><td colSpan={2}>{points(trace.score[token])}</td><td /></tr></tfoot>
      </table>

      <h2>Neurons that pushed hardest</h2>
      <label className="check"><input type="checkbox" checked={show === 'push'} onChange={(event) => setShow(event.target.checked ? 'push' : 'activity')} />Show pushes in the 3D view</label>
      <ul>{neurons.map(({ neuron, push }) => {
        const group = atlas.groups[atlas.group[neuron]];
        return <NeuronRow key={neuron} atlas={atlas} neuron={neuron} note={group.family === 'unclear' ? '' : group.label}><em className={signOf(push)}>{points(push)}</em></NeuronRow>;
      })}</ul>
      <h2>Attention heads that pushed hardest</h2>
      <ul>{heads.map(({ head, push }) => (
        <li key={head}>
          <button className="row" onClick={() => go({ head })} onPointerEnter={() => setHover({ head })} onPointerLeave={() => setHover({ head: null })}>
            <b>L{Math.floor(head / H)} head {head % H}</b><small>reads “{visible(trace.tokens[looksAt(trace, head, token)[0].token])}” most</small><span><em className={signOf(push)}>{points(push)}</em></span>
          </button>
        </li>
      ))}</ul>
      <p className="fine">A point is one logit, measured against the average word. The parts add up to the sum exactly, with the final rescaling held as it was.</p>
    </>
  );
}

function HeadView({ atlas, trace, token, head }: { atlas: Atlas; trace: Trace; token: number; head: number }) {
  const { layerCount: L, headCount: H } = atlas.model;
  const push = trace.headPush[token * L * H + head];
  const seen = looksAt(trace, head, token).filter((item) => item.share >= 0.005).slice(0, 8);
  const guess = visible(trace.guesses[token].at(-1)![0].word);
  return (
    <>
      <Back>Back</Back>
      <h1>{headName(atlas, head)}</h1>
      <p className="lead">An attention head copies information from earlier words to the current one. At “{visible(trace.tokens[token])}”, this one reads:</p>
      <table className="bars">
        <caption className="sr-only">Share of attention on each word</caption>
        <tbody>{seen.map((item) => (
          <tr key={item.token}><th scope="row">{visible(trace.tokens[item.token])}</th><td><i style={{ width: `${(item.share / seen[0].share) * 100}%` }} /></td><td>{percent(item.share)}</td></tr>
        ))}</tbody>
      </table>
      <p>What it brought back pushed “{guess}” <b className={signOf(push)}>{push < 0 ? 'down' : 'up'} by {Math.abs(push).toFixed(2)} points</b>.</p>
      <h2>Reading the tile</h2>
      <p>Each row of its square is a word doing the reading, and each column a word being read, first to last. The bright row is “{visible(trace.tokens[token])}”. Words can’t read ahead, so the upper right is always empty.</p>
      <p>Pick another word below to see what the head reads there. Many heads park on the first word when they have nothing to do.</p>
    </>
  );
}

/** A test sentence with each word lit by how strongly it sets something off. */
function Lit({ atlas, sentence, level, only }: { atlas: Atlas; sentence: number; level?: (token: number) => number; only?: number }) {
  const tokens = atlas.tokens.map((token, t) => ({ ...token, t })).filter((token) => token.sentence === sentence);
  return (
    <p className="lit">
      {tokens.map(({ text, t }, i) => {
        const strength = only !== undefined ? Number(t === only) : i ? mark(level!(t)) : 0;
        const [, space, word] = /^(\s*)([^]*)$/.exec(text)!;
        return <span key={t}>{space}{strength > 0.08 ? <mark style={{ '--heat': strength } as React.CSSProperties}>{word}</mark> : word}</span>;
      })}
    </p>
  );
}

function GroupView({ atlas, group }: { atlas: Atlas; group: Group }) {
  const examples = useMemo(() => hottest(atlas, group.heat, 3).map((t) => atlas.tokens[t].sentence), [atlas.group, group.id]);
  const strongest = useMemo(() => {
    const mine: number[] = [];
    atlas.group.forEach((g, n) => { if (g === group.id) mine.push(n); });
    return mine.sort((a, b) => atlas.match[b] - atlas.match[a]).slice(0, 6);
  }, [atlas.group, group.id]);
  const share = `${count(group.size)} neurons, ${percent(group.size / atlas.neuronCount)} of the model`;

  if (group.family === 'unclear') {
    return (
      <div>
        <Back>All groups</Back>
        <h1>{group.label}</h1>
        <p className="lead">{share}</p>
        <p>These neurons did not clearly follow any of the {PATTERNS.length} triggers this app tests for. They still do something. Many react to a mix of things, or to something not on the list.</p>
        <p>Click any green cell to see the exact words that set that neuron off.</p>
      </div>
    );
  }
  return (
    <div>
      <Back>All groups</Back>
      <h1>{group.label}</h1>
      <p className="lead">{share}. They are the green cells, spread through the layers.</p>
      <h2>What sets them off</h2>
      {examples.map((sentence) => <Lit key={sentence} atlas={atlas} sentence={sentence} level={(t) => heatLevel(atlas, group.id, t)} />)}
      <h2>What they do</h2>
      {group.effect ? <Experiment atlas={atlas} effect={group.effect} size={group.size} /> : <EffectPending />}
      <h2>Closest followers</h2>
      <ul>{strongest.map((n) => <NeuronRow key={n} atlas={atlas} neuron={n} note={topTokens(atlas, n).slice(0, 3).map((t) => visible(atlas.tokens[t].text)).join(', ')} />)}</ul>
    </div>
  );
}

function EffectPending() {
  const engine = useAtlas((s) => s.engine);
  return <p className="wait">{engine === 'ready' ? 'Switching these neurons off to see what changes…' : 'Load this model again to run the experiment.'}</p>;
}

/** Guesses before and after, on one scale. Words in either list appear in both. */
function pairUp(before: Guess[], after: Guess[]) {
  const rows = new Map<string, { word: string; before: number; after: number }>();
  // “ml” with and without a space before it are two guesses to the model, but one word to a reader.
  ([['before', before], ['after', after]] as const).forEach(([side, list]) => list.forEach(({ word, p }) => {
    const row = rows.get(visible(word)) ?? { word: visible(word), before: 0, after: 0 };
    row[side] += p;
    rows.set(row.word, row);
  }));
  return [...rows.values()].sort((a, b) => Math.max(b.before, b.after) - Math.max(a.before, a.after)).slice(0, 6).sort((a, b) => b.before - a.before || b.after - a.after);
}

function Experiment({ atlas, effect, size }: { atlas: Atlas; effect: Effect; size: number }) {
  const off = useAtlas((s) => s.off);
  const setOff = useAtlas((s) => s.setOff);
  const [at, setAt] = useState(0);
  const example = effect.cases[at % Math.max(1, effect.cases.length)];
  if (!example) return <p>These neurons never fired in the test text, so there was nothing to switch off.</p>;
  const them = size === 1 ? 'it' : 'them';
  const first = atlas.tokens.findIndex((token) => token.sentence === atlas.tokens[example.at].sentence);
  const said = atlas.tokens.slice(first, example.at + 1).map((token) => token.text).join('');
  const rows = pairUp(example.before, example.after);
  const most = Math.max(...rows.flatMap((row) => [row.before, row.after]));
  const [was, now] = [example.before[0], example.after[0]];
  const chance = rows.find((row) => row.word === visible(was.word));
  const strong = effect.shift > effect.control * 2;
  return (
    <div className={off ? 'experiment off' : 'experiment'}>
      <p className="said">{said.length > 90 ? `…${said.slice(-86)}` : said}{isPiece((off ? now : was).word) ? '' : ' '}<span className="gap">{visible(off ? now.word : was.word)}</span></p>
      <div className="switch">
        <span id="switch-label">{size === 1 ? 'This neuron is' : 'These neurons are'}</span>
        <button role="switch" aria-checked={!off} aria-labelledby="switch-label" onClick={() => setOff(!off)}><b>On</b><b>Off</b></button>
      </div>
      <table className="bars">
        <caption className="sr-only">Chance of each next word with the neurons on and off</caption>
        <thead className="sr-only"><tr><th>Next word</th><th>On</th><th>Off</th></tr></thead>
        <tbody>{rows.map((row) => (
          <tr key={row.word}>
            <th scope="row">{row.word}</th>
            <td><i className="was" style={{ width: `${(row.before / most) * 100}%` }} /><i className="is" style={{ width: `${((off ? row.after : row.before) / most) * 100}%` }} /></td>
            <td>{off ? (row.after ? percent(row.after) : 'under 1%') : (row.before ? percent(row.before) : 'under 1%')}</td>
          </tr>
        ))}</tbody>
      </table>
      <p>
        {visible(was.word) === visible(now.word)
          ? <>Without {them}, “{visible(was.word)}” is still the best guess, at {percent(chance?.after ?? now.p)} instead of {percent(chance?.before ?? was.p)}.</>
          : <>Without {them}, the best guess changes from <b>“{visible(was.word)}”</b> to <b>“{visible(now.word)}”</b>.</>}
        {effect.cases.length > 1 && <> <button className="link" onClick={() => setAt((at + 1) % effect.cases.length)}>Try another sentence</button></>}
      </p>
      {effect.helps.length > 0 && <Words title={size === 1 ? 'Makes these likelier' : 'They make these likelier'} words={effect.helps} />}
      {effect.holds.length > 0 && <Words title="And hold these back" words={effect.holds} />}
      {off && size > 1 && <Rerun atlas={atlas} />}
      <p className="fine">
        Where {size === 1 ? 'it fires' : 'they fire'} hardest, switching {them} off changes {percent(effect.shift)} of the guess on average. {size === 1 ? 'A random neuron' : `${count(size)} random neurons`} in the same layer{size === 1 ? '' : 's'} change{size === 1 ? 's' : ''} {percent(effect.control)}.
        {!strong && ' That is too close to call it a real effect.'}
      </p>
    </div>
  );
}

/** Whether the 3D view is showing a run without the group, which only a loaded model can do. */
function Rerun({ atlas }: { atlas: Atlas }) {
  const { engine, busy, trace, read } = useAtlas((s) => s);
  if (engine === 'ready') return <p className="wait">{busy ? 'Running your sentence without them…' : 'The 3D view now shows your sentence run without them.'}</p>;
  return <p className="wait">The 3D view still shows the normal run. <button className="link" onClick={() => trace && read(trace.text)}>Download {atlas.model.name}</button> to run the whole sentence without them.</p>;
}

function Words({ title, words }: { title: string; words: string[] }) {
  return <div className="words"><span>{title}</span>{distinct(words).map((word, i) => <b key={i}>{visible(word)}</b>)}</div>;
}

function NeuronView({ atlas, neuron }: { atlas: Atlas; neuron: number }) {
  const explanation = useAtlas((s) => (s.explanation?.neuron === neuron ? s.explanation : null));
  const tested = useAtlas((s) => (s.neuronEffect?.neuron === neuron ? s.neuronEffect : null));
  const test = useAtlas((s) => s.testNeuron);
  const engine = useAtlas((s) => s.engine);
  const job = useAtlas((s) => s.job);
  const group = atlas.groups[atlas.group[neuron]];
  const tops = topTokens(atlas, neuron);
  const layer = Math.floor(neuron / atlas.model.intermediateSize);
  const { trace, token } = useAtlas((s) => s);
  const push = trace && pushOf(trace, token, neuron);
  return (
    <div>
      <Back>Back</Back>
      <h1>Neuron {neuronName(atlas, neuron)}</h1>
      <p className="lead">
        {group.family === 'unclear' ? `Layer ${layer}. No clear trigger, so judge it by the words below.`
          : `Layer ${layer}. Fires on ${group.label.toLowerCase()}, tracked ${atlas.match[neuron] > 0.45 ? 'closely' : atlas.match[neuron] > 0.28 ? 'fairly well' : 'loosely'} (correlation ${atlas.match[neuron].toFixed(2)}).`}
      </p>
      {trace && (
        <>
          <h2>At “{visible(trace.tokens[token])}”</h2>
          <p>
            Its activation is <b>{trace.activations[token * atlas.neuronCount + neuron].toFixed(2)}</b>. Cells in the 3D view stop growing at {fullScale(trace).toFixed(1)}.
            {push !== null ? <> It pushed “{visible(trace.guesses[token].at(-1)![0].word)}” <b className={signOf(push)}>{push < 0 ? 'down' : 'up'} by {Math.abs(push).toFixed(2)} points</b>.</> : ' It barely moved the guess.'}
          </p>
        </>
      )}
      <h2>The words that set it off most</h2>
      {tops.length ? tops.map((t) => <Lit key={t} atlas={atlas} sentence={atlas.tokens[t].sentence} only={t} />) : <p>It never fired in the test text.</p>}
      <h2>What it says when it fires</h2>
      {explanation ? (
        <>
          {explanation.promotes.length > 0 && <Words title="Next word is likelier to be" words={explanation.promotes.map((word) => ` ${word.trim()}`)} />}
          {explanation.suppresses.length > 0 && <Words title="And less likely to be" words={explanation.suppresses.map((word) => ` ${word.trim()}`)} />}
          <p className="fine">Read from its weights alone.{layer < atlas.model.layerCount / 2 ? ' This early in the model, later layers often change the message, so treat it as a hint.' : ''}</p>
        </>
      ) : <p className="wait">{engine === 'off' && atlas.backend !== 'example' ? 'Load this model again to see this.' : 'Working it out…'}</p>}
      <h2>Switch it off</h2>
      {tested?.effect ? <Experiment atlas={atlas} effect={tested.effect} size={1} />
        : tested ? <p className="wait">{job ? `${job.detail}…` : 'Running the model without it…'}</p>
          : <button className="action" onClick={() => test(neuron)}>{engine === 'ready' ? 'Run the experiment' : `Download ${atlas.model.name} and run it`}</button>}
      {explanation && explanation.fedBy.length > 0 && <Wires atlas={atlas} title="Listens to" links={explanation.fedBy} />}
      {explanation && explanation.feeds.length > 0 && <Wires atlas={atlas} title="Speaks to" links={explanation.feeds} />}
    </div>
  );
}

function Wires({ atlas, title, links }: { atlas: Atlas; title: string; links: Array<{ neuron: number; weight: number }> }) {
  return (
    <>
      <h2>{title}</h2>
      <ul>{links.map(({ neuron, weight }) => {
        const group = atlas.groups[atlas.group[neuron]];
        return <NeuronRow key={neuron} atlas={atlas} neuron={neuron} note={group.family === 'unclear' ? '' : group.label}><em className={signOf(weight)}>{weight < 0 ? 'quiets' : 'excites'}</em></NeuronRow>;
      })}</ul>
    </>
  );
}

function TraitView({ atlas, trait }: { atlas: Atlas; trait: number }) {
  const view = useTrait(atlas, trait)!;
  const concept = atlas.concepts[trait];
  const helping = view.groups.filter(({ group, share }) => share > 0.002 && group.family !== 'unclear');
  const rest = view.groups.find(({ group }) => group.family === 'unclear')!;
  const total = view.groups.reduce((sum, item) => sum + item.share, 0);
  return (
    <>
      <Back>All traits</Back>
      <h1>{concept.label}</h1>
      <p className="lead">{concept.description}. Orange cells push the model’s state this way, blue ones push against it.</p>
      <h2>Groups that push towards it</h2>
      <ul>{helping.slice(0, 10).map(({ group, share }) => <GroupRow key={group.id} group={group}>{percent(share)}</GroupRow>)}</ul>
      <h2>Strongest single neurons</h2>
      <ul>{view.neurons.map(({ neuron, share }) => {
        const group = atlas.groups[atlas.group[neuron]];
        return <NeuronRow key={neuron} atlas={atlas} neuron={neuron} note={group.family === 'unclear' ? '' : group.label}>{percent(share)}</NeuronRow>;
      })}</ul>
      <p className="fine">
        Measured on two pairs of sentences that differ in this trait. All neurons together supply {percent(total)} of the difference the model ends up with, {percent(rest.share)} of it from neurons with no clear trigger. Attention and the words themselves supply the rest.
      </p>
    </>
  );
}
