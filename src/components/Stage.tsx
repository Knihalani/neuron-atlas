import { useEffect, useMemo, useRef, useState } from 'react';
import { mix, palette, signed } from '../color';
import { useConceptReadings, useDark, useSize, useStill, useTokenResponses } from '../hooks';
import { conceptLayout, conceptOrder, overviewLayout, pick, step, type MapLayout } from '../map/layout';
import { MapRenderer } from '../map/renderer';
import { similarNeurons } from '../ml/analyze';
import { neuronName, useAtlas } from '../store';
import type { Atlas } from '../types';

const MOVE = 750;
const TINT = 160;

export function Stage({ atlas }: { atlas: Atlas }) {
  const concept = useAtlas((s) => s.concept);
  const neuron = useAtlas((s) => s.neuron);
  const hover = useAtlas((s) => s.hover);
  const reading = useAtlas((s) => s.reading);
  const token = useAtlas((s) => s.token);
  const go = useAtlas((s) => s.go);
  const setHover = useAtlas((s) => s.setHover);
  const responses = useTokenResponses(atlas);
  const readings = useConceptReadings(atlas);
  const dark = useDark();
  const still = useStill();

  const [setBox, box] = useSize<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const renderer = useRef<MapRenderer | null>(null);
  const [failure, setFailure] = useState<string | null>(null);

  const narrow = box.width < 620;
  const rail = narrow ? 122 : 186;
  const order = useMemo(() => conceptOrder(atlas), [atlas]);
  const counts = useMemo(() => {
    const out = new Uint32Array(atlas.concepts.length);
    for (const c of atlas.concept) out[c]++;
    return out;
  }, [atlas]);

  // Pairs that disagree say nothing reliable, so those squares stay grey and sit between the two colours.
  const values = useMemo(
    () => responses ?? atlas.score.map((score, n) => (atlas.consistent[n] ? score : score * 1e-3)),
    [responses, atlas],
  );

  const overview = useMemo(() => {
    if (box.width < 50 || box.height < 50) return null;
    return overviewLayout(atlas, order, values, { left: rail, width: box.width - rail, height: box.height, minRow: 20 });
  }, [atlas, order, values, box, rail]);
  const layout = useMemo<MapLayout | null>(() => {
    if (!overview || concept === null) return overview;
    return conceptLayout(atlas, order, concept, overview, { left: rail, width: box.width - rail, height: box.height });
  }, [atlas, order, overview, concept, box, rail]);

  const colors = useMemo(() => {
    const shades = palette(dark);
    const out = new Float32Array(atlas.neuronCount * 4);
    for (let n = 0; n < atlas.neuronCount; n++) {
      out.set(mix(values[n], shades), n * 4);
      out[n * 4 + 3] = concept === null && hover.concept !== null && atlas.concept[n] !== hover.concept ? 0.22 : 1;
    }
    return out;
  }, [atlas, values, dark, concept, hover.concept]);

  const byLayer = useMemo(() => {
    const { layerCount, intermediateSize } = atlas.model;
    return Float32Array.from({ length: atlas.neuronCount }, (_, n) => Math.floor(n / intermediateSize) / Math.max(1, layerCount - 1));
  }, [atlas]);

  const drawn = useRef<{ layout: MapLayout; width: number; height: number } | null>(null);
  useEffect(() => {
    drawn.current = null;
    try {
      renderer.current = new MapRenderer(canvas.current!);
    } catch (error) {
      setFailure(error instanceof Error ? error.message : String(error));
    }
    return () => {
      renderer.current?.dispose();
      renderer.current = null;
    };
  }, []);

  const height = Math.max(box.height, layout?.height ?? 0);
  useEffect(() => {
    if (!layout || !renderer.current) return;
    const resized = drawn.current?.width !== box.width || drawn.current.height !== height;
    if (resized) renderer.current.resize(box.width, height);
    const moved = drawn.current?.layout !== layout;
    renderer.current.show(layout, colors, still || resized ? 0 : moved ? MOVE : TINT, moved ? byLayer : undefined);
    drawn.current = { layout, width: box.width, height };
  }, [layout, colors, box.width, height, still, byLayer]);

  const alike = useMemo(() => (neuron === null ? [] : similarNeurons(atlas, neuron)), [atlas, neuron]);

  const at = (event: React.PointerEvent | React.MouseEvent) => {
    if (!layout) return null;
    const rect = canvas.current!.getBoundingClientRect();
    return pick(layout, event.clientX - rect.left, event.clientY - rect.top, Math.max(9, layout.size));
  };

  const onKeyDown = (event: React.KeyboardEvent) => {
    const move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (!layout || (!move && event.key !== 'Enter')) return;
    event.preventDefault();
    if (event.key === 'Enter') {
      if (neuron !== null) go({ concept: atlas.concept[neuron] });
      return;
    }
    if (neuron === null) {
      const first = order[0];
      const start = atlas.concept.findIndex((c, n) => c === (concept ?? first) && layout.shown[n] === 1);
      if (start >= 0) go({ neuron: start });
      return;
    }
    go({ neuron: step(layout, neuron, move![0], move![1]) });
  };

  const ring = (n: number, kind: string) => {
    if (!layout || !layout.shown[n]) return null;
    const side = layout.size + (kind === 'alike' ? 4 : 7);
    return <span key={`${kind}${n}`} className={`ring ${kind}`} style={{ width: side, height: side, transform: `translate(${layout.x[n] - side / 2}px, ${layout.y[n] - side / 2}px)` }} />;
  };

  const now = readings?.[token];
  const strongest = useMemo(() => {
    if (concept === null || narrow) return [];
    const members: number[] = [];
    for (let n = 0; n < atlas.neuronCount; n++) if (atlas.concept[n] === concept && atlas.consistent[n]) members.push(n);
    return members.sort((a, b) => Math.abs(atlas.score[b]) - Math.abs(atlas.score[a])).slice(0, 12);
  }, [atlas, concept, narrow]);
  // Label the extremes, skipping any that would print over a label already placed.
  const tagged: number[] = [];
  if (layout && neuron === null) {
    for (const n of strongest) {
      if (tagged.length === 4 || !layout.shown[n]) continue;
      if (tagged.every((m) => Math.abs(layout.y[m] - layout.y[n]) > 17 || Math.abs(layout.x[m] - layout.x[n]) > 80)) tagged.push(n);
    }
  }

  return (
    <section className="stage" aria-label="Map of neurons">
      <div className={concept === null ? 'columns' : 'columns centred'}>
        <span className="columns-lead">{concept !== null ? '' : narrow ? 'Layer' : 'Concept'}</span>
        {layout?.columns.map((column, layer) => (
          <span key={layer} style={{ left: column.x, width: column.width }}>
            {column.width > 64 ? `Layer ${layer}` : layer}
          </span>
        ))}
        {concept !== null && (
          <button className="up" onClick={() => go({ concept: null, neuron: null })}>
            <svg viewBox="0 0 16 16"><path d="M10 3 5 8l5 5" /></svg>All concepts
          </button>
        )}
      </div>

      <div className="map" ref={setBox}>
        {failure && <p className="map-failure">{failure} You can still browse every neuron from the lists on the right.</p>}
        <div className="map-inner" style={{ height }}>
          {concept === null
            ? layout?.rows.slice(1).map((row) => <i key={row.concept} className="rule" style={{ top: row.y }} />)
            : layout?.ticks.map((tick) => (
              <i key={tick.value} className={tick.value ? 'rule tick' : 'rule tick zero'} style={{ top: tick.y, left: rail }}>
                <span>{tick.value ? signed(tick.value, 0) : '0'}</span>
              </i>
            ))}
          {concept !== null && layout && <>
            <span className="pole more" style={{ left: rail + 34, top: 0 }}>Fires more with it</span>
            <span className="pole less" style={{ left: rail + 34, bottom: height - box.height }}>Fires less with it</span>
          </>}

          <canvas
            ref={canvas}
            tabIndex={0}
            role="application"
            aria-label="Neuron map. Use the arrow keys to move between neurons, Enter to open the concept, Escape to go back."
            style={{ width: box.width, height }}
            className={hover.neuron === null ? '' : 'over'}
            onPointerMove={(event) => setHover({ neuron: at(event) })}
            onPointerLeave={() => setHover({ neuron: null })}
            onClick={(event) => go({ neuron: at(event) })}
            onDoubleClick={(event) => {
              const n = at(event);
              if (n !== null) go({ neuron: n, concept: atlas.concept[n] });
            }}
            onKeyDown={onKeyDown}
          />

          <nav className={`rail${concept === null ? '' : ' compact'}${narrow ? ' narrow' : ''}`} aria-label="Concepts" style={{ width: rail }}>
            {layout?.rows.map((row) => {
              const value = now?.[row.concept] ?? 0;
              return (
                <button
                  key={row.concept}
                  style={{ transform: `translateY(${row.y}px)`, height: row.height }}
                  aria-current={concept === row.concept || undefined}
                  className={neuron !== null && atlas.concept[neuron] === row.concept ? 'holds' : ''}
                  onClick={() => go({ concept: concept === row.concept ? null : row.concept, neuron: null })}
                  onPointerMove={() => setHover({ concept: row.concept })}
                  onPointerLeave={() => setHover({ concept: null })}
                >
                  <span>{atlas.concepts[row.concept].label}</span>
                  {now
                    ? <b className={value > 0.75 ? 'more' : value < -0.75 ? 'less' : ''}>{signed(value)}</b>
                    : <b>{counts[row.concept].toLocaleString('en-US')}</b>}
                </button>
              );
            })}
          </nav>

          <div className="marks" aria-hidden="true">
            {layout && tagged.map((n) => (
              <span key={n} className="tag" style={{ transform: `translate(${besideRow(layout, n)}px, ${layout.y[n] - 8}px)` }}>{neuronName(atlas, n)}</span>
            ))}
            {alike.map((item) => ring(item.neuron, 'alike'))}
            {neuron !== null && ring(neuron, 'chosen')}
            {hover.neuron !== null && hover.neuron !== neuron && ring(hover.neuron, 'hovered')}
          </div>
          {hover.neuron !== null && layout?.shown[hover.neuron] === 1 && (
            <Tip atlas={atlas} n={hover.neuron} layout={layout} width={box.width}
              live={reading && responses ? { word: reading.tokens[token], value: responses[hover.neuron] } : null} />
          )}
        </div>
      </div>

      <footer className="legend">
        <span>{reading ? 'Below its usual' : 'Fires less'}</span>
        <i className="ramp" />
        <span>{reading ? 'Above its usual' : 'Fires more'}</span>
        <span className="legend-note">
          {reading ? 'Colour shows the response at the word you picked.' : 'Grey neurons gave mixed answers.'}
        </span>
        <span className="legend-keys"><kbd>←</kbd><kbd>→</kbd> move <kbd>Esc</kbd> back</span>
      </footer>
      <p className="sr-only" aria-live="polite">
        {neuron !== null && `${neuronName(atlas, neuron)}, ${atlas.concepts[atlas.concept[neuron]].label}, ${signed(atlas.score[neuron])}`}
      </p>
    </section>
  );
}

/** Just past the last square in line with this one, so a label never covers a neighbour. */
function besideRow(layout: MapLayout, n: number): number {
  const column = layout.columns.find((item) => layout.x[n] <= item.x + item.width + layout.size) ?? layout.columns[0];
  let edge = layout.x[n];
  for (let m = 0; m < layout.x.length; m++) {
    if (layout.shown[m] && Math.abs(layout.y[m] - layout.y[n]) < 9 && layout.x[m] >= column.x && layout.x[m] <= column.x + column.width) edge = Math.max(edge, layout.x[m]);
  }
  return edge + layout.size;
}

function Tip({ atlas, n, layout, width, live }: { atlas: Atlas; n: number; layout: MapLayout; width: number; live: { word: string; value: number } | null }) {
  const label = atlas.concepts[atlas.concept[n]].label.toLowerCase();
  const right = layout.x[n] > width - 240;
  const below = layout.y[n] < 80;
  return (
    <div className="tip" style={{
      left: layout.x[n] + (right ? -12 : 12),
      top: layout.y[n] + (below ? 12 : -12),
      transform: `translate(${right ? '-100%' : '0'}, ${below ? '0' : '-100%'})`,
    }}>
      <b>{neuronName(atlas, n)}</b>
      {live && <span>{signed(live.value)}σ at “{live.word.trim() || '↵'}”</span>}
      <span>{atlas.consistent[n] ? `Fires ${atlas.score[n] > 0 ? 'more' : 'less'} with ${label}, ${signed(atlas.score[n])}σ` : `Mixed answers on ${label}`}</span>
    </div>
  );
}
