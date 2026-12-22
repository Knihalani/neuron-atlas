import { useMemo } from 'react';
import { signed } from '../color';
import { useConceptReadings } from '../hooks';
import { conceptOrder } from '../map/layout';
import { neuronName, useAtlas } from '../store';
import type { Atlas } from '../types';
import { FlatMap } from './FlatMap';
import { Space } from './Space';

export function Stage({ atlas }: { atlas: Atlas }) {
  const { concept, cluster, layer, neuron, view, lens, reading, go, setView, setLens } = useAtlas();
  const where = [
    concept !== null && atlas.concepts[concept].label,
    cluster !== null && atlas.clusters[cluster].label,
    layer !== null && `Layer ${layer}`,
  ].filter(Boolean).join(', ');
  const drives = view === 'space' && concept !== null && lens === 'contribution' && !reading;

  return (
    <section className="stage" aria-label="Map of neurons">
      <div className="tools">
        {where
          ? <button className="up" onClick={() => go({ concept: null, cluster: null, layer: null, neuron: null })}>
            <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M10 3 5 8l5 5" /></svg>All neurons
          </button>
          : <span className="where">All {atlas.neuronCount.toLocaleString('en-US')} neurons</span>}
        {where && <span className="where">{where}</span>}
        {concept !== null && view === 'space' && !reading && (
          <Choice label="What to show" value={lens} onChange={setLens} options={[['response', 'Reacts to it'], ['contribution', 'Produces it']]} />
        )}
        <Choice label="View" value={view} onChange={setView} options={[['space', '3D'], ['flat', 'Flat']]} end />
      </div>

      {view === 'flat' ? <FlatMap atlas={atlas} /> : (
        <div className="scene">
          <ConceptRail atlas={atlas} />
          <Space key={atlas.model.name} atlas={atlas} />
        </div>
      )}

      <footer className="legend">
        <span>{drives ? 'Works against it' : reading ? 'Below its usual' : 'Fires less'}</span>
        <i className="ramp" />
        <span>{drives ? 'Produces it' : reading ? 'Above its usual' : 'Fires more'}</span>
        {view === 'space' && <span className="legend-note">Each disc is a layer, first on the left. Taller means stronger.</span>}
        <span className="legend-keys">{view === 'space' ? 'Drag to turn, scroll to zoom' : <><kbd>←</kbd><kbd>→</kbd> move <kbd>Esc</kbd> back</>}</span>
      </footer>
      <p className="sr-only" aria-live="polite">
        {neuron !== null && `${neuronName(atlas, neuron)}, ${atlas.concepts[atlas.concept[neuron]].label}, ${signed(atlas.score[neuron])}`}
      </p>
    </section>
  );
}

function Choice<T extends string>({ label, value, options, onChange, end }: { label: string; value: T; options: Array<[T, string]>; onChange: (value: T) => void; end?: boolean }) {
  return (
    <div className={end ? 'choice end' : 'choice'} role="group" aria-label={label}>
      {options.map(([id, text]) => <button key={id} aria-pressed={id === value} onClick={() => onChange(id)}>{text}</button>)}
    </div>
  );
}

function ConceptRail({ atlas }: { atlas: Atlas }) {
  const { concept, neuron, token, go, setHover } = useAtlas();
  const readings = useConceptReadings(atlas);
  const order = useMemo(() => conceptOrder(atlas), [atlas]);
  const now = readings?.[token];
  return (
    <nav className="concepts" aria-label="Concepts">
      {order.map((c) => {
        const value = now?.[c] ?? 0;
        return (
          <button
            key={c}
            aria-pressed={concept === c}
            className={neuron !== null && atlas.concept[neuron] === c ? 'holds' : ''}
            onClick={() => go({ concept: concept === c ? null : c, neuron: null })}
            onPointerMove={(event) => { if (event.pointerType !== 'touch') setHover({ concept: c }); }}
            onPointerLeave={() => setHover({ concept: null })}
          >
            <span>{atlas.concepts[c].label}</span>
            {now && <b className={value > 0.75 ? 'more' : value < -0.75 ? 'less' : ''}>{signed(value)}</b>}
          </button>
        );
      })}
    </nav>
  );
}
