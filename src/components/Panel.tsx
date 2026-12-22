import { useEffect, useMemo, useRef, useState } from 'react';
import { FAMILIES } from '../colors';
import { PATTERNS, type Family } from '../corpus';
import { distinct, glow, heatLevel, isPiece, useTrait, visible } from '../hooks';
import { hottest } from '../ml/analyze';
import { neuronName, topTokens, useAtlas } from '../store';
import type { Atlas, Effect, Group, Guess } from '../types';

const count = (value: number) => value.toLocaleString('en-US');
const percent = (value: number) => `${(value * 100).toFixed(value > 0 && value < 0.0095 ? 1 : 0)}%`;
const hue = (family: Family) => ({ '--hue': FAMILIES[family].hex }) as React.CSSProperties;

export function Panel({ atlas }: { atlas: Atlas }) {
  const { group, neuron, trait } = useAtlas((s) => s.atlas && s) ?? {};
  const box = useRef<HTMLElement>(null);
  useEffect(() => { box.current?.scrollTo(0, 0); }, [group, neuron, trait]);
  return (
    <aside className="panel" ref={box} aria-label="Details">
      {neuron != null ? <NeuronView atlas={atlas} neuron={neuron} key={neuron} />
        : group != null ? <GroupView atlas={atlas} group={atlas.groups[group]} key={group} />
          : trait != null ? <TraitView atlas={atlas} trait={trait} />
            : <Index atlas={atlas} />}
    </aside>
  );
}

function Back({ children }: { children: React.ReactNode }) {
  const back = useAtlas((s) => s.back);
  return <button className="back" onClick={back}><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M10 3 5 8l5 5" /></svg>{children}</button>;
}

function GroupRow({ group, children, bar }: { group: Group; children: React.ReactNode; bar?: number }) {
  const go = useAtlas((s) => s.go);
  const setHover = useAtlas((s) => s.setHover);
  const hovered = useAtlas((s) => s.hover.group === group.id);
  return (
    <li>
      <button
        className={hovered ? 'row hot' : 'row'} style={hue(group.family)}
        onClick={() => go({ group: group.id })}
        onPointerEnter={() => setHover({ group: group.id })} onPointerLeave={() => setHover({ group: null })}
        onFocus={() => setHover({ group: group.id })} onBlur={() => setHover({ group: null })}
      >
        <i />{group.label}<span>{children}</span>
        {bar !== undefined && <em style={{ width: `${Math.max(0, bar) * 100}%` }} />}
      </button>
    </li>
  );
}

function Index({ atlas }: { atlas: Atlas }) {
  const go = useAtlas((s) => s.go);
  const [tab, setTab] = useState<'triggers' | 'traits'>('triggers');
  const unclear = atlas.groups[atlas.groups.length - 1];
  const families = (Object.keys(FAMILIES) as Family[]).filter((family) => family !== 'unclear')
    .map((family) => ({ family, groups: atlas.groups.filter((group) => group.family === family) })).filter((item) => item.groups.length);
  return (
    <>
      <h1>What {count(atlas.neuronCount)} neurons react to</h1>
      <p className="lead">Each bead is a neuron. Beads that fire on the same thing form a cluster. Open one to see what it does.</p>
      <div className="tabs" role="tablist">
        <button role="tab" aria-selected={tab === 'triggers'} onClick={() => setTab('triggers')}>What sets them off</button>
        <button role="tab" aria-selected={tab === 'traits'} onClick={() => setTab('traits')}>What they produce</button>
      </div>
      {tab === 'triggers' ? (
        <>
          {families.map(({ family, groups }) => (
            <section key={family}>
              <h2>{FAMILIES[family].name}</h2>
              <ul>{groups.map((group) => <GroupRow key={group.id} group={group}>{count(group.size)}</GroupRow>)}</ul>
            </section>
          ))}
          <section>
            <h2>Everything else</h2>
            <ul><GroupRow group={unclear}>{count(unclear.size)}</GroupRow></ul>
          </section>
        </>
      ) : (
        <section>
          <p className="lead">Pick a trait to light up the neurons that push the model towards it.</p>
          <ul>{atlas.concepts.map((concept, c) => (
            <li key={concept.id}><button className="row plain" onClick={() => go({ trait: c })}>{concept.label}</button></li>
          ))}</ul>
        </section>
      )}
    </>
  );
}

/** A test sentence with each word lit by how strongly it sets something off. */
function Lit({ atlas, sentence, level, only }: { atlas: Atlas; sentence: number; level?: (token: number) => number; only?: number }) {
  const tokens = atlas.tokens.map((token, t) => ({ ...token, t })).filter((token) => token.sentence === sentence);
  return (
    <p className="lit">
      {tokens.map(({ text, t }, i) => {
        const strength = only !== undefined ? Number(t === only) : i ? glow(level!(t)) : 0;
        const [, space, word] = /^(\s*)([^]*)$/.exec(text)!;
        return <span key={t}>{space}{strength > 0.08 ? <mark style={{ '--heat': strength } as React.CSSProperties}>{word}</mark> : word}</span>;
      })}
    </p>
  );
}

function GroupView({ atlas, group }: { atlas: Atlas; group: Group }) {
  const go = useAtlas((s) => s.go);
  const readExample = useAtlas((s) => s.readExample);
  const examples = useMemo(() => hottest(atlas, group.heat, 3).map((t) => atlas.tokens[t].sentence), [atlas.group, group.id]);
  const strongest = useMemo(() => {
    const mine: number[] = [];
    atlas.group.forEach((g, n) => { if (g === group.id) mine.push(n); });
    return mine.sort((a, b) => atlas.match[b] - atlas.match[a]).slice(0, 6);
  }, [atlas.group, group.id]);
  const share = `${count(group.size)} neurons, ${percent(group.size / atlas.neuronCount)} of the model`;

  if (group.family === 'unclear') {
    return (
      <div style={hue(group.family)}>
        <Back>All groups</Back>
        <h1>{group.label}</h1>
        <p className="lead">{share}</p>
        <p>These neurons did not clearly follow any of the {PATTERNS.length} triggers this app tests for. They still do something. Many react to a mix of things, or to something not on the list.</p>
        <p>Click any bead to see the exact words that set that neuron off.</p>
      </div>
    );
  }
  return (
    <div style={hue(group.family)}>
      <Back>All groups</Back>
      <h1>{group.label}</h1>
      <p className="lead">{share}</p>
      <h2>What sets them off</h2>
      {examples.map((sentence) => (
        <button className="example" key={sentence} onClick={() => readExample(sentence)} title="Play this sentence">
          <Lit atlas={atlas} sentence={sentence} level={(t) => heatLevel(atlas, group.id, t)} />
        </button>
      ))}
      <h2>What they do</h2>
      {group.effect ? <Experiment atlas={atlas} effect={group.effect} size={group.size} /> : <EffectPending />}
      <h2>Closest followers</h2>
      <ul className="neurons">{strongest.map((n) => (
        <li key={n}><button onClick={() => go({ neuron: n })}><b>{neuronName(atlas, n)}</b>{topTokens(atlas, n).slice(0, 3).map((t) => visible(atlas.tokens[t].text)).join(', ')}</button></li>
      ))}</ul>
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
      <table>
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
      <p className="fine">
        Where {size === 1 ? 'it fires' : 'they fire'} hardest, switching {them} off changes {percent(effect.shift)} of the guess on average. {size === 1 ? 'A random neuron' : `${count(size)} random neurons`} in the same layer{size === 1 ? '' : 's'} change{size === 1 ? 's' : ''} {percent(effect.control)}.
        {!strong && ' That is too close to call it a real effect.'}
      </p>
    </div>
  );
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
  return (
    <div style={hue(group.family)}>
      <Back>{group.label}</Back>
      <h1>Neuron {neuronName(atlas, neuron)}</h1>
      <p className="lead">
        {group.family === 'unclear' ? `Layer ${layer}. No clear trigger, so judge it by the words below.`
          : `Layer ${layer}. Follows its group’s trigger ${atlas.match[neuron] > 0.45 ? 'closely' : atlas.match[neuron] > 0.28 ? 'fairly well' : 'loosely'} (correlation ${atlas.match[neuron].toFixed(2)}).`}
      </p>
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
  const go = useAtlas((s) => s.go);
  return (
    <>
      <h2>{title}</h2>
      <ul className="neurons">{links.map(({ neuron, weight }) => {
        const group = atlas.groups[atlas.group[neuron]];
        return (
          <li key={neuron} style={hue(group.family)}><button onClick={() => go({ neuron })}>
            <b>{neuronName(atlas, neuron)}</b><i />{group.label}<span>{weight < 0 ? 'quiets' : 'excites'}</span>
          </button></li>
        );
      })}</ul>
    </>
  );
}

function TraitView({ atlas, trait }: { atlas: Atlas; trait: number }) {
  const go = useAtlas((s) => s.go);
  const view = useTrait(atlas, trait)!;
  const concept = atlas.concepts[trait];
  const helping = view.groups.filter(({ group, share }) => share > 0.002 && group.family !== 'unclear');
  const rest = view.groups.find(({ group }) => group.family === 'unclear')!;
  const total = view.groups.reduce((sum, item) => sum + item.share, 0);
  return (
    <>
      <Back>All traits</Back>
      <h1>{concept.label}</h1>
      <p className="lead">{concept.description}. The brighter the bead, the more it pushes the model’s state this way.</p>
      <h2>Groups that push towards it</h2>
      <ul>{helping.slice(0, 10).map(({ group, share }) => <GroupRow key={group.id} group={group} bar={share / helping[0].share}>{percent(share)}</GroupRow>)}</ul>
      <h2>Strongest single neurons</h2>
      <ul className="neurons">{view.neurons.map(({ neuron, share }) => {
        const group = atlas.groups[atlas.group[neuron]];
        return <li key={neuron} style={hue(group.family)}><button onClick={() => go({ neuron })}><b>{neuronName(atlas, neuron)}</b><i />{group.label}<span>{percent(share)}</span></button></li>;
      })}</ul>
      <p className="fine">
        Measured on two pairs of sentences that differ in this trait. All neurons together supply {percent(total)} of the difference the model ends up with, {percent(rest.share)} of it from neurons with no clear trigger. Attention and the words themselves supply the rest.
      </p>
    </>
  );
}
