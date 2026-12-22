import { useEffect, useRef, useState } from 'react';
import { FAMILIES } from '../colors';
import { glow, useStill, visible } from '../hooks';
import { useAtlas } from '../store';
import type { Atlas, Group } from '../types';

const BEAT = 480;

/** The sentence passing through the model, and the place to type another. */
export function Dock({ atlas }: { atlas: Atlas }) {
  const { reading, token, playing, readingBusy, engine, job, group, off } = useAtlas((s) => s);
  const { read, readExample, setToken, setPlaying, clearReading } = useAtlas.getState();
  const [text, setText] = useState('');
  const still = useStill();
  const words = useRef<HTMLDivElement>(null);

  // Show what this is for: read one sentence unasked, once.
  useEffect(() => {
    if (still || atlas.backend !== 'example' || useAtlas.getState().group !== null || useAtlas.getState().trait !== null) return;
    const timer = setTimeout(() => {
      const now = useAtlas.getState();
      if (!now.reading && now.group === null && now.trait === null) now.readExample();
    }, 2600);
    return () => clearTimeout(timer);
  }, [atlas.group]);

  useEffect(() => {
    if (!playing || !reading) return;
    const timer = setTimeout(() => {
      const now = useAtlas.getState();
      if (now.token === null || now.token >= reading.tokens.length - 1) setPlaying(false);
      else setToken(now.token + 1);
    }, BEAT);
    return () => clearTimeout(timer);
  }, [playing, token, reading]);

  useEffect(() => {
    words.current?.querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest', inline: 'center', behavior: still ? 'auto' : 'smooth' });
  }, [token]);

  // Early words always count as an opening, which is rarely the interesting thing about them.
  const pull = (item: Group, i: number) => reading!.levels[item.id][i] * (item.pattern === 'opening' ? 0.4 : 1);
  const lit = reading && token !== null
    ? atlas.groups.filter((item) => item.family !== 'unclear' && glow(reading.levels[item.id][token]) > 0.35)
      .sort((a, b) => pull(b, token) - pull(a, token)).slice(0, 3) : [];
  const guess = reading && token !== null ? reading.guesses[token]?.[0] : undefined;
  const other = reading?.without && token !== null && reading.without.group === group ? reading.without.guesses[token][0] : undefined;

  return (
    <div className="dock">
      {reading && (
        <div className="reading">
          <button className="round" aria-label={playing ? 'Pause' : 'Play'} onClick={() => setPlaying(!playing)}>
            <svg viewBox="0 0 16 16" aria-hidden="true">{playing ? <path d="M5.5 3.5v9M10.5 3.5v9" /> : <path d="M5 3.2v9.6L12.5 8z" fill="currentColor" />}</svg>
          </button>
          <div className="tape" ref={words}>
            {reading.tokens.map((word, i) => {
              const best = atlas.groups.reduce((a, b) => (b.family !== 'unclear' && pull(b, i) > (a ? pull(a, i) : 0.3) ? b : a), null as Group | null);
              return (
                <button
                  key={i} aria-current={i === token || undefined} className={/^\s/.test(word) ? 'word' : 'word joined'}
                  style={{ '--hue': best ? FAMILIES[best.family].hex : 'var(--faint)' } as React.CSSProperties}
                  onClick={() => { setPlaying(false); setToken(i === token ? null : i); }}
                >{word.trim() ? word.trim() : '↵'}</button>
              );
            })}
          </div>
          <button className="round" aria-label="Close this sentence" onClick={clearReading}><svg viewBox="0 0 16 16" aria-hidden="true"><path d="m4 4 8 8m0-8-8 8" /></svg></button>
        </div>
      )}
      {reading && (
        <p className="now" aria-live={playing ? 'off' : 'polite'}>
          {token === null ? 'Pick a word to see what it sets off.' : (
            <>
              <span>{lit.length ? <>Sets off {lit.map((item, i) => <b key={item.id} style={{ color: FAMILIES[item.family].hex }}>{i ? ', ' : ''}{item.label}</b>)}</> : 'No group reacts strongly here'}</span>
              {guess && <span>Next word guess: <b>“{visible(guess.word)}”</b> {Math.round(guess.p * 100)}%{other && <>, or <b>“{visible(other.word)}”</b> {Math.round(other.p * 100)}% with this group off</>}</span>}
            </>
          )}
        </p>
      )}
      <form onSubmit={(event) => { event.preventDefault(); read(text); }}>
        <input value={text} onChange={(event) => setText(event.target.value)} placeholder="Type any sentence for the model to read" aria-label="Sentence" autoComplete="off" spellCheck={false} />
        {text.trim()
          ? <button className="action" disabled={readingBusy}>{readingBusy ? (job ? 'Loading the model…' : 'Reading…') : engine === 'ready' ? 'Read it' : `Download ${atlas.model.name} and read it`}</button>
          : <button type="button" className="action soft" onClick={() => readExample()}>{reading ? 'Another example' : 'Play an example'}</button>}
      </form>
      {off && group !== null && <p className="sr-only" role="status">{atlas.groups[group].label} is switched off</p>}
    </div>
  );
}
