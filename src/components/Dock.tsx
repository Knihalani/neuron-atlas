import { useEffect, useRef, useState } from 'react';
import { looksAt, visible } from '../hooks';
import { useAtlas } from '../store';
import type { Atlas } from '../types';

/** The sentence being read. Pick a word to see the model's state right after it. */
export function Dock({ atlas }: { atlas: Atlas }) {
  const { trace, token, busy, engine, job, examples } = useAtlas((s) => s);
  const head = useAtlas((s) => s.hover.head ?? s.head);
  const { read, openTrace, setToken } = useAtlas.getState();
  const [text, setText] = useState('');
  const words = useRef<HTMLDivElement>(null);
  useEffect(() => {
    words.current?.querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }, [token, trace]);

  const shares = trace && head !== null && token < trace.tokens.length ? new Map(looksAt(trace, head, token).map((item) => [item.token, item.share])) : null;
  const best = trace?.guesses[token]?.at(-1)?.[0];
  const button = busy ? (job ? 'Loading the model…' : 'Reading…') : engine === 'ready' ? 'Read it' : `Download ${atlas.model.name} and read it`;
  return (
    <div className="dock">
      {trace && (
        <div
          className="tape" ref={words}
          onKeyDown={(event) => {
            const step = event.key === 'ArrowLeft' ? -1 : event.key === 'ArrowRight' ? 1 : 0;
            if (!step) return;
            event.preventDefault();
            const next = Math.max(0, Math.min(trace.tokens.length - 1, token + step));
            setToken(next);
            (words.current?.children[next] as HTMLElement | undefined)?.focus();
          }}
        >
          {trace.tokens.map((word, i) => (
            <button
              key={i} aria-current={i === token || undefined} tabIndex={i === token ? 0 : -1}
              className={(/^\s/.test(word) ? 'word' : 'word joined') + (i > token ? ' later' : '')}
              style={shares ? { '--share': shares.get(i) ?? 0 } as React.CSSProperties : undefined}
              onClick={() => setToken(i)}
            >{visible(word)}{shares && (shares.get(i) ?? 0) >= 0.05 && <small>{Math.round(shares.get(i)! * 100)}%</small>}</button>
          ))}
          {best && token === trace.tokens.length - 1 && <span className="next">{visible(best.word)}</span>}
        </div>
      )}
      <form onSubmit={(event) => { event.preventDefault(); read(text); }}>
        {examples.length > 0 && !text.trim() && (
          <select aria-label="Example sentence" value={examples.findIndex((item) => item === trace)} onChange={(event) => openTrace(examples[Number(event.target.value)])}>
            {!examples.includes(trace!) && <option value={-1}>Your sentence</option>}
            {examples.map((item, i) => <option key={i} value={i}>{item.text}</option>)}
          </select>
        )}
        <input value={text} onChange={(event) => setText(event.target.value)} placeholder="Or type your own" aria-label="Your own sentence" autoComplete="off" spellCheck={false} />
        {(text.trim() || busy) && <button className="action" disabled={busy}>{button}</button>}
      </form>
    </div>
  );
}
