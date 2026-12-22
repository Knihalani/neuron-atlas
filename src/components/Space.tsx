import { useEffect, useMemo, useRef, useState } from 'react';
import { palette, signed } from '../color';
import { useDark, useNeuronValues, useSize, useStill } from '../hooks';
import { similarNeurons } from '../ml/analyze';
import { fit, type Pose, type Vec3 } from '../space/camera';
import { DISC, partSlides, spaceLayout } from '../space/layout';
import { SpaceRenderer, type Link, type Look } from '../space/renderer';
import { neuronName, useAtlas } from '../store';
import type { Atlas } from '../types';

const FLY = 1100;

const GROUND = { light: [0.953, 0.961, 0.973], dark: [0.071, 0.078, 0.106] } as const;
const INK = { light: [0.102, 0.125, 0.2], dark: [0.914, 0.922, 0.949] } as const;

const lookFor = (dark: boolean): Look => ({
  palette: palette(dark),
  dark,
  ground: [...GROUND[dark ? 'dark' : 'light']],
  ink: [...INK[dark ? 'dark' : 'light']],
  glass: dark ? [0.5, 0.58, 0.8] : [0.99, 0.995, 1],
  glassAlpha: dark ? 0.05 : 0.3,
  rim: dark ? [0.46, 0.51, 0.65] : [0.62, 0.67, 0.76],
  rimAlpha: dark ? 0.7 : 0.9,
});

function circle(x: number, y: number, z: number, radius: number): Vec3[] {
  return Array.from({ length: 16 }, (_, i) => [x, y + radius * Math.sin(i * Math.PI / 8), z + radius * Math.cos(i * Math.PI / 8)]);
}

export function Space({ atlas }: { atlas: Atlas }) {
  const { concept, neuron, cluster, layer, hover, reading, token, explanation, go, setHover } = useAtlas();
  const dark = useDark();
  const still = useStill();
  const values = useNeuronValues(atlas);
  const layout = useMemo(() => spaceLayout(atlas), [atlas]);
  const slides = useMemo(() => partSlides(layout, layer), [layout, layer]);
  const alike = useMemo(() => (neuron === null ? [] : similarNeurons(atlas, neuron)), [atlas, neuron]);

  const [setBox, box] = useSize<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const marks = useRef<HTMLDivElement>(null);
  const space = useRef<SpaceRenderer | null>(null);
  const [failure, setFailure] = useState<string | null>(null);
  const [away, setAway] = useState(false);

  const narrow = box.width < 620;
  const margin = narrow ? { x: 14, y: 40 } : { x: 44, y: 46 };

  const home = useMemo<Pose | null>(() => {
    if (box.width < 50 || box.height < 50) return null;
    const best = (points: Vec3[], yaws: number[], pitch: number) => yaws
      .map((yaw) => fit(yaw, pitch, points, box.width, box.height, margin))
      .sort((a, b) => a.distance - b.distance)[0];
    if (layer !== null) return fit(-0.16, 0.07, circle(slides[layer], 0, 0, DISC), box.width, box.height, margin);
    if (cluster !== null) {
      const { y, z, radius } = layout.islands[cluster];
      return best([...slides, slides[slides.length - 1] + layout.tall].flatMap((x) => circle(x, y, z, Math.max(1.6, radius * 1.6))), [-0.8, -0.95, -1.05], 0.3);
    }
    const ends = [slides[0], slides[slides.length - 1] + layout.tall];
    return best(ends.flatMap((x) => circle(x, 0, 0, DISC)), narrow ? [-0.5, -0.65, -0.8] : [-0.72, -0.84, -0.96], 0.3);
  }, [box, layout, slides, layer, cluster, narrow]);

  // One renderer per model.
  const opened = useRef(false);
  useEffect(() => {
    opened.current = false;
    try {
      space.current = new SpaceRenderer(canvas.current!, layout);
      setFailure(null);
    } catch (error) {
      setFailure(error instanceof Error ? error.message : String(error));
    }
    return () => {
      space.current?.dispose();
      space.current = null;
    };
  }, [layout]);

  useEffect(() => { space.current?.setLook(lookFor(dark), still); }, [dark, still, layout]);
  useEffect(() => { if (box.width) space.current?.resize(box.width, box.height); }, [box, layout]);

  const links = useMemo<Link[]>(() => {
    if (neuron === null || explanation?.neuron !== neuron) return [];
    return [
      ...explanation.fedBy.map((item) => ({ from: item.neuron, to: neuron, weight: item.weight })),
      ...explanation.feeds.map((item) => ({ from: neuron, to: item.neuron, weight: item.weight })),
    ];
  }, [neuron, explanation]);

  const shownCluster = hover.cluster ?? cluster;
  const weights = useMemo(() => {
    const out = new Float32Array(atlas.neuronCount).fill(1);
    const size = atlas.model.intermediateSize;
    for (let n = 0; n < out.length; n++) {
      if (layer !== null && Math.floor(n / size) !== layer) out[n] = 0;
      else if (shownCluster !== null && atlas.cluster[n] !== shownCluster) out[n] = 0;
      else if (hover.concept !== null && hover.concept !== concept && atlas.concept[n] !== hover.concept) out[n] = 0;
      else if (neuron !== null) out[n] = 0.5;
    }
    if (neuron !== null) {
      for (const n of [neuron, ...alike.map((item) => item.neuron), ...links.flatMap((link) => [link.from, link.to])]) out[n] = 1;
    }
    return out;
  }, [atlas, layer, shownCluster, hover.concept, concept, neuron, alike, links]);

  const last = useRef<Float32Array | null>(null);
  useEffect(() => {
    const scene = space.current;
    if (!scene || !home) return;
    if (!opened.current) {
      // The rack fans open while the pillars rise from the first slide to the last.
      opened.current = true;
      const packed = layout.slides.map((x) => x * 0.12);
      if (!still) scene.camera.flyTo({ ...home, yaw: home.yaw + 0.55, pitch: home.pitch + 0.12, distance: home.distance * 1.15 }, 0);
      scene.camera.home = home;
      scene.camera.flyTo(home, still ? 0 : 2200);
      scene.moveSlides(slides, layer, packed);
      scene.show(values, weights, 2000);
    } else {
      const changed = last.current !== values;
      scene.show(values, weights, changed ? (reading ? 420 : 900) : 260);
    }
    last.current = values;
  }, [values, weights, layout, still, home, slides, layer, reading]);

  const framed = useRef(home);
  useEffect(() => {
    const scene = space.current;
    if (!scene || !home || framed.current === home) return;
    const first = !framed.current;
    framed.current = home;
    scene.camera.home = home;
    if (first) return;
    scene.moveSlides(slides, layer);
    scene.camera.flyTo(home, still ? 0 : FLY);
    setAway(false);
  }, [home, slides, layer, still]);

  useEffect(() => {
    space.current?.setMarks(neuron, shownCluster === null ? [] : [{ cluster: shownCluster, strong: hover.cluster === null }]);
  }, [neuron, shownCluster, hover.cluster, layout]);
  useEffect(() => { space.current?.setLinks(links, palette(dark), slides); }, [links, dark, slides, layout]);

  // A neuron chosen from a list may be out of view; one clicked in the scene never is.
  useEffect(() => {
    const scene = space.current;
    if (!scene || neuron === null) return;
    const at = scene.screen(scene.position(neuron));
    if (at && at[0] > 40 && at[0] < box.width - 40 && at[1] > 40 && at[1] < box.height - 40) return;
    scene.camera.flyTo({ ...scene.camera.pose, target: scene.position(neuron) }, still ? 0 : FLY);
    scene.wake();
    setAway(true);
  }, [neuron]);

  // Labels follow the scene without going through React.
  const place = useRef(() => {});
  place.current = () => {
    const scene = space.current;
    const root = marks.current;
    if (!scene || !root) return;
    const put = (node: HTMLElement, at: Vec3 | null, shift = '-50%, 0') => {
      const visible = !!at && at[0] > -40 && at[0] < scene.width + 40 && at[1] > -20 && at[1] < scene.height + 20;
      node.style.visibility = visible ? 'visible' : 'hidden';
      if (visible) node.style.transform = `translate(${at[0].toFixed(1)}px, ${at[1].toFixed(1)}px) translate(${shift})`;
    };
    // The lowest point of each disc as seen from here, whatever the angle.
    const points = [...scene.slides].map((x) => circle(x, 0, 0, DISC + 0.2)
      .map((p) => scene.screen(p)).reduce((low, p) => (p && (!low || p[1] > low[1]) ? p : low), null));
    const facing = Math.abs(Math.cos(scene.camera.pose.yaw)) > 0.93;
    const names = root.querySelectorAll<HTMLElement>('[data-layer]');
    const step = points[1] && points[0] ? Math.abs(points[1][0] - points[0][0]) : Infinity;
    // Even steps, counted back from the last layer so the output is always named.
    const every = Math.max(1, Math.ceil(24 / Math.max(step, 1)));
    names.forEach((node, l) => {
      const at = points[l];
      const roomy = step > 62 || l === layer;
      node.classList.toggle('short', !roomy);
      const hide = !at || (layer !== null ? l !== layer : (points.length - 1 - l) % (facing ? points.length : every) !== 0);
      put(node, hide ? null : at);
    });
    const taken: Array<[number, number, number]> = [];
    root.querySelectorAll<HTMLElement>('[data-island]').forEach((node) => {
      const k = Number(node.dataset.island);
      const island = layout.islands[k];
      const x = scene.slides[layer ?? scene.slides.length - 1];
      const top = scene.screen([x, island.y + island.radius, island.z]);
      const low = scene.screen([x, island.y - island.radius, island.z]);
      // Largest groups come first in the list, so they win when two labels would touch.
      const half = node.offsetWidth / 2 + 3;
      const clear = top && low && low[1] - top[1] > 40 && taken.every(([x0, y0, h]) => Math.abs(top[1] - y0) > 19 || Math.abs(top[0] - x0) > half + h);
      const wanted = k === shownCluster || (layer !== null && shownCluster === null && clear);
      if (wanted && top) taken.push([top[0], top[1], half]);
      put(node, wanted ? top : null, '-50%, -100%');
    });
    root.querySelectorAll<HTMLElement>('[data-neuron]').forEach((node) => {
      put(node, scene.screen(scene.position(Number(node.dataset.neuron))), node.dataset.shift);
    });
  };
  useEffect(() => {
    if (space.current) space.current.onFrame = () => place.current();
    place.current();
  });

  // ---- Pointer ----
  const pointers = useRef(new Map<number, { x: number; y: number }>());
  const dragged = useRef(false);
  const local = (event: { clientX: number; clientY: number }) => {
    const rect = canvas.current!.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  };
  const onPointerMove = (event: React.PointerEvent) => {
    const scene = space.current;
    if (!scene) return;
    const now = local(event);
    const before = pointers.current.get(event.pointerId);
    if (!before) {
      if (event.pointerType !== 'touch') setHover({ neuron: scene.pick(now.x, now.y) });
      return;
    }
    const dx = now.x - before.x;
    const dy = now.y - before.y;
    if (!dragged.current && Math.hypot(dx, dy) < 4) return;
    if (!dragged.current) {
      dragged.current = true;
      setHover({ neuron: null });
      setAway(true);
    }
    if (pointers.current.size === 2) {
      const other = [...pointers.current].find(([id]) => id !== event.pointerId)![1];
      const spread = (p: { x: number; y: number }) => Math.max(20, Math.hypot(p.x - other.x, p.y - other.y));
      scene.camera.zoom(spread(before) / spread(now), (now.x + other.x - scene.width) / 2, (now.y + other.y - scene.height) / 2, scene.height);
      scene.camera.pan(dx / 2, dy / 2, scene.height);
    } else if (event.shiftKey || event.buttons & 6) scene.camera.pan(dx, dy, scene.height);
    else scene.camera.orbit(dx, dy);
    pointers.current.set(event.pointerId, now);
    scene.wake();
  };
  const release = (event: React.PointerEvent) => {
    if (!pointers.current.delete(event.pointerId) || pointers.current.size) return;
    const scene = space.current;
    if (!scene) return;
    scene.camera.held = false;
    if (still) scene.camera.stopSpin();
    scene.wake();
    if (dragged.current || event.type === 'pointercancel') return;
    const at = local(event);
    const found = scene.pick(at.x, at.y);
    // On a phone there is no hover to aim with, so an empty tap should not throw the selection away.
    if (found !== null || event.pointerType !== 'touch') go({ neuron: found });
  };

  useEffect(() => {
    const node = canvas.current!;
    // React listens passively, which cannot stop the page from scrolling.
    const onWheel = (event: WheelEvent) => {
      const scene = space.current;
      if (!scene) return;
      event.preventDefault();
      const at = local(event);
      const amount = event.deltaY * (event.deltaMode === 1 ? 24 : 1) * (event.ctrlKey ? 0.01 : 0.0014);
      scene.camera.zoom(Math.exp(Math.max(-0.5, Math.min(0.5, amount))), at.x - scene.width / 2, at.y - scene.height / 2, scene.height);
      scene.wake();
      setAway(true);
    };
    node.addEventListener('wheel', onWheel, { passive: false });
    return () => node.removeEventListener('wheel', onWheel);
  }, []);

  const reset = () => {
    const scene = space.current;
    if (!scene) return;
    scene.camera.flyTo(scene.camera.home, still ? 0 : FLY);
    scene.wake();
    setAway(false);
  };

  /** Left and right change layer; up and down go to stronger and weaker neurons in the same group. */
  const onKeyDown = (event: React.KeyboardEvent) => {
    if (event.key === '0') return reset();
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (!step) return;
    event.preventDefault();
    const size = atlas.model.intermediateSize;
    const start = neuron ?? 0;
    const group = neuron === null ? cluster ?? 0 : atlas.cluster[neuron];
    const from = neuron === null ? layer ?? 0 : Math.floor(start / size);
    const ranked = (l: number) => Array.from({ length: size }, (_, i) => l * size + i)
      .filter((n) => atlas.cluster[n] === group)
      .sort((a, b) => Math.abs(atlas.score[b]) - Math.abs(atlas.score[a]) || a - b);
    const rank = neuron === null ? 0 : ranked(from).indexOf(neuron);
    let to = neuron === null ? from : from + step[0];
    let row = ranked(to);
    while (!row.length && to >= 0 && to < atlas.model.layerCount) row = ranked(to += step[0] || 1);
    if (to < 0 || to >= atlas.model.layerCount || !row.length) return;
    go({ neuron: row[Math.max(0, Math.min(row.length - 1, rank + (neuron === null ? 0 : step[1])))], layer: layer === null ? null : to });
  };

  const tip = hover.neuron;
  return (
    <div className="space" ref={setBox}>
      {failure && <p className="map-failure">{failure} The flat map and the lists still work.</p>}
      <canvas
        ref={canvas}
        tabIndex={0}
        role="application"
        aria-label="The model in 3D. Left and right arrows change layer, up and down move to stronger or weaker neurons in the group, 0 resets the view."
        className={tip === null ? '' : 'over'}
        onPointerDown={(event) => {
          event.currentTarget.setPointerCapture(event.pointerId);
          pointers.current.set(event.pointerId, local(event));
          if (pointers.current.size === 1) dragged.current = false;
          if (space.current) {
            space.current.camera.held = true;
            space.current.camera.stopSpin();
          }
        }}
        onPointerMove={onPointerMove}
        onPointerUp={release}
        onPointerCancel={release}
        onPointerLeave={() => setHover({ neuron: null })}
        onContextMenu={(event) => event.preventDefault()}
        onDoubleClick={() => { if (tip === null) reset(); else go({ neuron: tip, layer: Math.floor(tip / atlas.model.intermediateSize) }); }}
        onKeyDown={onKeyDown}
      />
      <div className="space-marks" ref={marks}>
        {Array.from({ length: atlas.model.layerCount }, (_, l) => (
          <button key={l} data-layer={l} aria-pressed={layer === l} title={layer === l ? 'Back to all layers' : `Look at layer ${l}`} onClick={() => go({ layer: layer === l ? null : l })}>
            <span>Layer </span>{l}
          </button>
        ))}
        {atlas.clusters.map((item) => <span key={item.id} data-island={item.id} className={item.id === shownCluster ? 'island on' : 'island'}>{item.label}</span>)}
        {neuron !== null && <span key={`c${neuron}`} data-neuron={neuron} data-shift="-50%, -190%" className="island on">{neuronName(atlas, neuron)}</span>}
        {tip !== null && tip !== neuron && <span key="ring" data-neuron={tip} data-shift="-50%, -50%" className="space-ring" />}
        {tip !== null && (
          <div key="tip" data-neuron={tip} data-shift="14px, -110%" className="tip">
            <b>{neuronName(atlas, tip)}</b>
            {reading
              ? <span>{signed(reading.responses[token * atlas.neuronCount + tip])}σ at “{reading.tokens[token].trim() || '↵'}”</span>
              : <span>{atlas.consistent[tip] ? `Fires ${atlas.score[tip] > 0 ? 'more' : 'less'} with ${atlas.concepts[atlas.concept[tip]].label.toLowerCase()}` : `Mixed answers on ${atlas.concepts[atlas.concept[tip]].label.toLowerCase()}`}</span>}
            <span>Group: {atlas.clusters[atlas.cluster[tip]].label.toLowerCase()}</span>
          </div>
        )}
      </div>
      {away && <button className="reset" onClick={reset}>Reset view</button>}
    </div>
  );
}
