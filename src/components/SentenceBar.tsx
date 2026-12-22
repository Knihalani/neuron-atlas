import { useEffect, useRef, useState } from 'react';
import { css, mix, palette, signed } from '../color';
import { useConceptReadings, useDark } from '../hooks';
import { neuronName, useAtlas } from '../store';
import type { Atlas } from '../types';

const IDEAS = [
  'Where did you leave the keys?',
  'if (x > 0) { return x * 2; }',
  'Perhaps we should not go after all',
];

export function SentenceBar({ atlas }: { atlas: Atlas }) {
  const engine = useAtlas((s) => s.engine);
  const reading = useAtlas((s) => s.reading);
  const token = useAtlas((s) => s.token);
  const busy = useAtlas((s) => s.readingBusy);
  const job = useAtlas((s) => s.job);
  const concept = useAtlas((s) => s.concept);
  const neuron = useAtlas((s) => s.neuron);
  const read = useAtlas((s) => s.read);
  const clear = useAtlas((s) => s.clearReading);
  const setToken = useAtlas((s) => s.setToken);
  const playing = useAtlas((s) => s.playing);
  const setPlaying = useAtlas((s) => s.setPlaying);
  const readings = useConceptReadings(atlas);
  const dark = useDark();
  const [text, setText] = useState('');
  const input = useRef<HTMLInputElement>(null);
  const needsModel = engine === 'off';
  const isExample = atlas.backend === 'example';

  useEffect(() => {
    if (!playing || !reading) return;
    const timer = setTimeout(() => {
      if (token < reading.tokens.length - 1) setToken(token + 1);
      else setPlaying(false);
    }, 520);
    return () => clearTimeout(timer);
  }, [playing, reading, token, setToken, setPlaying]);

  // Words take the colour of whatever is selected, so you can see where in the sentence it responds.
  const valueAt = (t: number): number | null => {
    if (!reading) return null;
    if (neuron !== null) return reading.responses[t * atlas.neuronCount + neuron];
    if (concept !== null && readings) return readings[t][concept];
    return null;
  };
  const subject = neuron !== null ? neuronName(atlas, neuron) : concept !== null ? atlas.concepts[concept].label.toLowerCase() : null;

  return (
    <section className="sentence" aria-label="Try your own sentence">
      <form onSubmit={(event) => {
        event.preventDefault();
        read(text);
      }}>
        <input
          ref={input}
          id="sentence"
          value={text}
          onChange={(event) => setText(event.target.value)}
          placeholder="Type a sentence to see what responds"
          aria-label="Your sentence"
          autoComplete="off"
          spellCheck={false}
        />
        <button className="primary" disabled={!text.trim() || busy || !!job}>
          {busy && !job ? 'Reading…' : needsModel ? 'Download model and run' : 'Run'}
        </button>
      </form>

      {reading ? (
        <div className="words">
          <button className="icon" aria-label={playing ? 'Pause' : 'Play the sentence word by word'} onClick={() => setPlaying(!playing)}>
            <svg viewBox="0 0 16 16" aria-hidden="true">{playing ? <path d="M5.5 3.5v9M10.5 3.5v9" /> : <path d="M5 3.5v9l7.5-4.5z" fill="currentColor" />}</svg>
          </button>
          <div className="words-line" role="group" aria-label="Words in your sentence">
            {reading.tokens.map((word, t) => {
              const value = valueAt(t);
              return (
                <button
                  key={t}
                  aria-pressed={t === token}
                  title={value === null ? undefined : `${signed(value)}σ`}
                  style={value === null ? undefined : { backgroundColor: css(mix(value, palette(dark)), Math.min(0.55, Math.abs(value) * 0.14)) }}
                  onClick={() => { setPlaying(false); setToken(t); }}
                >
                  {word.replace(/\n/g, '↵') || '·'}
                </button>
              );
            })}
          </div>
          <span className="words-note">{subject ? `Coloured by ${subject}` : 'Pick a word to stop there'}</span>
          <button className="quiet" onClick={() => { clear(); setText(''); }}>Clear</button>
        </div>
      ) : (
        <div className={needsModel ? 'ideas long' : 'ideas'}>
          <span>{needsModel && isExample ? 'Running needs the model itself, a one-time 328 MB download. Try' : 'Try'}</span>
          {IDEAS.map((idea) => (
            <button key={idea} onClick={() => {
              setText(idea);
              // Never start a large download from a suggestion; that takes the labelled button.
              if (engine === 'ready') read(idea);
              else input.current?.focus();
            }}>{idea}</button>
          ))}
        </div>
      )}
    </section>
  );
}
