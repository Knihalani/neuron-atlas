import { useEffect, useMemo, useRef, useState } from 'react';
import { DOWN, GROUP, rgb, UP } from '../colors';
import { fullScale, looksAt, points, pushOf, scaled, useNarrow, useStill, useTrait, visible } from '../hooks';
import { MOVERS } from '../ml/trace';
import { axes, FOCAL, frame, project, projectionMatrix, Spring, viewMatrix, type Insets, type Pose, type Vec3 } from '../space/camera';
import { cell, layOut, tile, under } from '../space/layout';
import { createRenderer, MAX_LAYERS, type Line } from '../space/renderer';
import { headName, neuronName, useAtlas } from '../store';
import type { Atlas } from '../types';

const FLY = 0.34;
const FOLLOW = 0.05;
const [WARM, COOL, GREEN] = [UP, DOWN, GROUP].map(rgb);

/** The layer someone is looking into, whether they opened it or something inside it. */
const layerOf = (atlas: Atlas, place: { layer: number | null; neuron: number | null; head: number | null }) => (
  place.neuron !== null ? Math.floor(place.neuron / atlas.model.intermediateSize)
    : place.head !== null ? Math.floor(place.head / atlas.model.headCount) : place.layer
);

/** The model itself, layer on layer, showing one sentence's numbers. Owns the camera and all pointer input over the scene. */
export function Space({ atlas }: { atlas: Atlas }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const labels = useRef<HTMLDivElement>(null);
  const tip = useRef<HTMLDivElement>(null);
  const [broken, setBroken] = useState(false);
  const still = useStill();
  const narrow = useNarrow();
  const trace = useAtlas((s) => s.trace);
  const token = useAtlas((s) => s.token);
  const show = useAtlas((s) => s.show);
  const trait = useAtlas((s) => s.trait);
  const group = useAtlas((s) => s.group ?? s.hover.group);
  const traitView = useTrait(atlas, trait);
  const layout = useMemo(() => layOut(atlas.model), [atlas.model]);
  const api = useRef<{ wake: () => void; values: (next: Float32Array) => void; renderer: ReturnType<typeof createRenderer> } | null>(null);

  // What every cell shows, in −1 to 1.
  const values = useMemo(() => {
    const N = atlas.neuronCount;
    const S = (layout.layers + 1) * layout.dim;
    const next = new Float32Array(N + S);
    if (!trace || token >= trace.tokens.length) return next;
    if (traitView) next.set(traitView.values);
    else if (show === 'push') {
      const pushes = scaled(trace.moverPush.slice(token * MOVERS, (token + 1) * MOVERS));
      pushes.forEach((value, i) => { next[trace.movers[token * MOVERS + i]] = value; });
    } else {
      const most = fullScale(trace);
      for (let n = 0; n < N; n++) next[n] = Math.max(-1, Math.min(1, trace.activations[token * N + n] / most));
    }
    const T = trace.tokens.length;
    for (let s = 0; s <= layout.layers; s++) {
      const row = trace.stream.subarray((s * T + token) * layout.dim, (s * T + token + 1) * layout.dim);
      // A few of the stream's numbers are always huge, so each plate is drawn against its own typical size.
      const usual = Math.sqrt([...row].sort((a, b) => a * a - b * b).slice(0, Math.floor(layout.dim * 0.98)).reduce((sum, x) => sum + x * x, 0) / layout.dim) * 4 || 1;
      for (let d = 0; d < layout.dim; d++) next[N + s * layout.dim + d] = Math.max(-1, Math.min(1, row[d] / usual)) * 0.6;
    }
    return next;
  }, [atlas.group, layout, trace, token, show, traitView]);

  useEffect(() => {
    const node = canvas.current!;
    let renderer: ReturnType<typeof createRenderer> = null;
    try {
      renderer = createRenderer(node, layout);
    } catch (error) {
      console.error(error);
    }
    if (!renderer) return setBroken(true);
    const draw = renderer;
    const L = layout.layers;
    const state = () => useAtlas.getState();
    const cam = { yaw: new Spring(-0.4), pitch: new Spring(0.5), distance: new Spring(500), x: new Spring(0), y: new Spring(0), z: new Spring(0) };
    const heights = Array.from({ length: L + 1 }, (_, s) => new Spring(s * layout.gap));
    const presence = Array.from({ length: L + 1 }, () => new Spring(1));
    const blend = new Spring(1);
    const grouping = new Spring(0);
    const muted = new Spring(0);
    let shown: Float32Array = new Float32Array(draw.count);
    let heading: Float32Array = shown;
    const slots = new Float32Array((MAX_LAYERS + 1) * 2);
    let settle = FLY;
    let home = 100;
    let queued = 0;
    let last = 0;
    let width = 0;
    let height = 0;
    let insets: Insets = { left: 0, right: 0, top: 0, bottom: 0 };
    let view: Float32Array = new Float32Array(16);
    let projection: Float32Array = new Float32Array(16);

    const make = (kind: string, className: string) => {
      const label = document.createElement(kind);
      label.className = className;
      labels.current!.append(label);
      return label;
    };
    const names = Array.from({ length: L }, (_, l) => {
      const label = make('button', 'layer') as HTMLButtonElement;
      label.tabIndex = -1;
      label.textContent = narrow ? `L${l}` : `Layer ${l}`;
      label.onclick = () => state().go(state().layer === l ? {} : { layer: l });
      return label;
    });
    const guesses = Array.from({ length: L + 1 }, () => make('span', 'guess'));
    const titles = (narrow ? ['Attention', 'State', 'Neurons'] : [`${layout.heads} attention heads`, `${layout.dim.toLocaleString('en-US')} running numbers`, `${layout.inter.toLocaleString('en-US')} neurons`]).map((text) => {
      const label = make('span', 'title');
      label.textContent = text;
      return label;
    });
    const entry = make('span', 'title');

    const measure = () => {
      const box = node.getBoundingClientRect();
      width = box.width;
      height = box.height;
      const panel = document.querySelector('.panel')?.getBoundingClientRect();
      const dock = document.querySelector('.dock')?.getBoundingClientRect();
      insets = { left: narrow ? 34 : 104, right: narrow ? 74 : 150, top: narrow ? 122 : 122, bottom: (dock ? box.bottom - dock.top : 20) + (narrow ? 12 : 44) };
      if (panel && panel.width < box.width * 0.7) insets.right += box.right - panel.left;
    };

    const compose = (jump = false) => {
      measure();
      const focus = layerOf(atlas, state());
      heights.forEach((spring, s) => {
        // Opening a layer lifts everything above it out of the way.
        spring.goal = s * layout.gap + (focus !== null && s > focus + 1 ? layout.depth * 1.5 : 0);
        presence[s].goal = focus === null || s === focus + 1 ? 1 : s > focus + 1 ? 0 : 0.28;
        if (jump) spring.jump(spring.goal), presence[s].jump(presence[s].goal);
      });
      const chosen = focus === null ? [0, L] : [focus + 1];
      const balls = chosen.flatMap((s) => [layout.left, layout.right].flatMap((x) => [-0.5, 0.5].map((z) => ({ at: [s || focus !== null ? x : x * 0.2, s * layout.gap, z * layout.depth] as Vec3, radius: 0.5 }))));
      const pose = frame(focus === null ? -0.36 : -0.22, focus === null ? layout.pitch : 0.78, balls, width, height, insets);
      const turn = Math.PI * 2;
      const goals = [pose.yaw + Math.round((cam.yaw.value - pose.yaw) / turn) * turn, pose.pitch, pose.distance, ...pose.target];
      Object.values(cam).forEach((spring, i) => { if (jump) spring.jump(goals[i]); else spring.goal = goals[i]; });
      home = pose.distance;
      settle = FLY;
      wake();
    };

    const spot = (n: number): Vec3 => {
      const l = Math.floor(n / layout.inter);
      const [x, z] = cell(layout, layout.neurons, n % layout.inter);
      return [x, heights[l + 1].value + 1, z];
    };

    /** The model's wiring at this word: what goes up the middle, and what each layer adds to it. */
    const wiring = (): Line[] => {
      const { trace: now, token: at, neuron, explanation } = state();
      if (!now || at >= now.tokens.length) return [];
      const middle = layout.stream.x + layout.stream.columns / 2;
      const out: Line[] = [];
      const calm = 1 - grouping.value * 0.6;
      const strong = (value: number): Pick<Line, 'color' | 'width'> => ({
        color: [...(value < 0 ? COOL : WARM), Math.min(1, 0.2 + Math.abs(value) / 3) * calm] as Line['color'], width: Math.min(9, 1 + Math.abs(value) * 1.6) * (narrow ? 0.45 : 1),
      });
      for (let s = 0; s <= L; s++) {
        const seen = presence[s].value;
        const y = heights[s].value + 0.4;
        if (s < L) out.push({ from: [middle, y, 0], to: [middle, heights[s + 1].value, 0], color: [0.62, 0.65, 0.7, 0.75 * Math.min(seen, presence[s + 1].value)], width: 2 });
        if (!s || seen < 0.6) continue;
        const attention = now.attentionPush[at * L + s - 1];
        const neurons = now.neuronsPush[at * L + s - 1];
        out.push({ from: [layout.left + layout.attention.width + 1, y, 0], to: [layout.stream.x - 1, y, 0], ...strong(attention) });
        out.push({ from: [layout.neurons.x - 1, y, 0], to: [layout.stream.x + layout.stream.columns + 1, y, 0], ...strong(neurons) });
      }
      if (neuron !== null && explanation?.neuron === neuron) {
        for (const link of [...explanation.fedBy, ...explanation.feeds]) {
          // Layers above the open one are out of sight, so a line to them would end in nothing. The panel lists those.
          if (presence[Math.floor(link.neuron / layout.inter) + 1].value > 0.1) out.push({ from: spot(neuron), to: spot(link.neuron), color: [...(link.weight < 0 ? COOL : WARM), 0.55], width: 0.6 + Math.abs(link.weight) * 2.5, over: true });
        }
      }
      return out;
    };

    const place2d = (at: Vec3) => project(view, projection, at, width, height);

    const drawLabels = () => {
      const now = state();
      const { trace: read, token: at, hover } = now;
      const focus = layerOf(atlas, now);
      const taken: number[] = [];
      const spots = new Map<HTMLElement, [number, number, number]>();
      const overlaps = (label: HTMLElement, left: number, right: number, y: number) => {
        const at = spots.get(label);
        return !!at && at[0] < right && at[1] > left && Math.abs(at[2] - y) < 20;
      };
      const put = (label: HTMLElement, x: number, y: number, align: number, visibleNow: boolean) => {
        label.classList.toggle('shown', visibleNow);
        const from = x - label.offsetWidth * align;
        spots.set(label, [from, from + label.offsetWidth, y]);
        if (visibleNow) label.style.transform = `translate(${from.toFixed(1)}px, ${(y - label.offsetHeight / 2).toFixed(1)}px)`;
      };
      const end = (x: number, s: number, z = 0): Vec3 => place2d([x, heights[s].value, z]);
      // Labels stay outside the plates from every side, also when the model is seen from behind.
      const turned = end(layout.left, 0)[0] > end(layout.right, 0)[0];
      const beside = (x: number, s: number, right: boolean): [number, number] => {
        const [front, back] = [end(x, s, layout.depth / 2), end(x, s, -layout.depth / 2)];
        return [Math[right ? 'max' : 'min'](front[0], back[0]), (front[1] + back[1]) / 2];
      };
      // Opened, first, last, then the rest from the top, as far as there is room.
      const order = Array.from({ length: L }, (_, i) => L - 1 - i).sort((a, b) => Number(b === focus) - Number(a === focus) || Number(b === 0) - Number(a === 0));
      const roomy = new Set<number>();
      for (const l of order) {
        const [, y] = end(layout.left, l + 1);
        if (presence[l + 1].value < 0.2 || taken.some((other) => Math.abs(other - y) < 22) || y < 64 || y > height - insets.bottom + 40) continue;
        taken.push(y);
        roomy.add(l);
      }
      names.forEach((label, l) => {
        const [x, y] = beside(layout.left, l + 1, turned);
        put(label, turned ? x + 12 : Math.max(x - (narrow ? 4 : 12), label.offsetWidth + 6), y, turned ? 0 : 1, roomy.has(l));
        label.classList.toggle('dimmed', focus !== null && focus !== l);
      });
      guesses.forEach((label, s) => {
        const stop = read ? read.stops.indexOf(s) : -1;
        const best = read && stop >= 0 ? read.guesses[at]?.[stop]?.[0] : undefined;
        const [x, y] = beside(s ? layout.right : layout.stream.x + layout.stream.columns, s, !turned);
        const text = !best ? '' : narrow ? visible(best.word) : `${visible(best.word)} ${Math.round(best.p * 100)}%`;
        if (label.textContent !== text) label.textContent = text;
        put(label, turned ? x - 14 : x + (narrow ? 8 : 14), y, turned ? 1 : 0, !!best && (s ? roomy.has(s - 1) : focus === null));
        label.classList.toggle('final', s === L);
        label.classList.toggle('dimmed', focus !== null && focus !== s - 1);
      });
      const top = focus === null ? L : focus + 1;
      const headed: Array<[number, number, number]> = [];
      [[layout.left, layout.attention.width], [layout.stream.x, layout.stream.columns], [layout.neurons.x, layout.neurons.columns]].forEach(([start, wide], i) => {
        // Above whichever long edge is farther away.
        const [px, py] = [-0.5, 0.5].map((z) => place2d([start + wide / 2, heights[top].value, z * layout.depth])).sort((a, b) => a[1] - b[1])[0];
        const [x, y] = [px, py - (narrow ? 12 : 20 + (i === 1 ? 20 : 0))];
        // From some angles the three run together. Better none than a tangle.
        const half = titles[i].offsetWidth / 2;
        const clear = headed.every((other) => Math.abs(other[0] - x) > other[2] + half + 6 || Math.abs(other[1] - y) > 17)
          && [...names, ...guesses].every((label) => !label.classList.contains('shown') || !overlaps(label, x - half, x + half, y));
        if (clear) headed.push([x, y, half]);
        put(titles[i], x, y, 0.5, clear);
      });
      const word = read ? `“${visible(read.tokens[at] ?? '')}” goes in` : '';
      if (entry.textContent !== word) entry.textContent = word;
      const [ex, ey] = beside(layout.stream.x, 0, turned);
      put(entry, turned ? ex + 12 : ex - 12, ey, turned ? 0 : 1, focus === null && !!read && !narrow && ey - end(layout.left, 1)[1] > 10);

      const box = tip.current!;
      const pin = hover.neuron ?? (hover.head !== null ? hover.head : null);
      box.classList.toggle('shown', pin !== null);
      if (pin === null) return;
      let where: Vec3;
      if (hover.neuron !== null) where = spot(hover.neuron);
      else {
        const [x, z] = tile(layout, hover.head! % layout.heads);
        where = [x + layout.attention.tile, heights[Math.floor(hover.head! / layout.heads) + 1].value, z + layout.attention.tile];
      }
      const [x, y] = place2d(where);
      box.style.transform = `translate(${Math.max(8, Math.min(x + 14, width - box.offsetWidth - 8)).toFixed(1)}px, ${(y + 14).toFixed(1)}px)`;
    };

    const tick = (time: number) => {
      queued = 0;
      const dt = Math.min(0.05, last ? (time - last) / 1000 : 0.016);
      last = time;
      const now = state();
      let moving = false;
      const run = (spring: Spring, seconds: number) => {
        if (still) spring.jump(spring.goal);
        else moving = spring.step(dt, seconds) || moving;
      };
      grouping.goal = (now.group ?? now.hover.group) === null ? 0 : 1;
      muted.goal = now.off ? 1 : 0;
      run(blend, 0.1);
      run(grouping, 0.1);
      run(muted, 0.14);
      heights.forEach((spring, s) => {
        run(spring, FLY);
        run(presence[s], 0.16);
        slots.set([spring.value, presence[s].value], s * 2);
      });
      Object.values(cam).forEach((spring) => run(spring, settle));
      const pose: Pose = { yaw: cam.yaw.value, pitch: cam.pitch.value, distance: cam.distance.value, target: [cam.x.value, cam.y.value, cam.z.value] };
      view = viewMatrix(pose);
      projection = projectionMatrix(width, height, insets, pose.distance);
      draw.draw({
        view, projection, width, height, ratio: Math.min(2, devicePixelRatio), slots, blend: blend.value, grouping: grouping.value, muted: muted.value,
        neuron: now.neuron ?? -1, hoverNeuron: now.hover.neuron ?? -1, head: now.head ?? -1, hoverHead: now.hover.head ?? -1, token: now.token, lines: wiring(),
      });
      drawLabels();
      if (moving) wake();
      else last = 0;
    };
    const wake = () => { queued ||= requestAnimationFrame(tick); };
    api.current = {
      wake, renderer: draw,
      values(next) {
        const t = blend.value;
        shown = shown.map((value, i) => value + (heading[i] - value) * t);
        heading = next;
        draw.setValues(shown, heading);
        blend.jump(0);
        blend.goal = 1;
        wake();
      },
    };

    const hit = (px: number, py: number) => {
      const { right, up, back } = axes({ yaw: cam.yaw.value, pitch: cam.pitch.value });
      const eye = [cam.x, cam.y, cam.z].map((spring, a) => spring.value + back[a] * cam.distance.value);
      const nx = ((px / width) * 2 - 1 + projection[8]) / projection[0];
      const ny = (1 - (py / height) * 2 + projection[9]) / projection[5];
      const ray = [0, 1, 2].map((a) => -back[a] + right[a] * nx + up[a] * ny);
      let best: ReturnType<typeof under> = null;
      let near = Infinity;
      for (let s = 0; s <= L; s++) {
        if (presence[s].value < 0.1) continue;
        const t = (heights[s].value + 0.4 - eye[1]) / ray[1];
        if (!(t > 0) || t >= near) continue;
        const found = under(layout, s, eye[0] + ray[0] * t, eye[2] + ray[2] * t);
        if (found) [best, near] = [found, t];
      }
      return best;
    };

    const fingers = new Map<number, [number, number]>();
    let travelled = 0;
    const local = (event: PointerEvent): [number, number] => {
      const box = node.getBoundingClientRect();
      return [event.clientX - box.left, event.clientY - box.top];
    };
    const zoom = (factor: number) => { cam.distance.goal = Math.max(layout.depth * 0.8, Math.min(home * 2.5, cam.distance.goal * factor)); };
    const slide = (dx: number, dy: number) => {
      const { right, up } = axes({ yaw: cam.yaw.value, pitch: cam.pitch.value });
      const unit = (2 * cam.distance.value) / (FOCAL * height);
      [cam.x, cam.y, cam.z].forEach((spring, a) => { spring.goal -= (right[a] * dx - up[a] * dy) * unit; });
    };
    const down = (event: PointerEvent) => {
      node.setPointerCapture(event.pointerId);
      if (!fingers.size) travelled = 0;
      fingers.set(event.pointerId, [event.clientX, event.clientY]);
    };
    const move = (event: PointerEvent) => {
      const old = fingers.get(event.pointerId);
      if (!old) {
        if (event.pointerType !== 'mouse') return;
        const found = hit(...local(event));
        state().setHover({ neuron: found && 'neuron' in found ? found.neuron : null, head: found && 'head' in found ? found.head : null });
        node.style.cursor = found && !('stream' in found) ? 'pointer' : 'grab';
        return;
      }
      const [dx, dy] = [event.clientX - old[0], event.clientY - old[1]];
      travelled += Math.hypot(dx, dy);
      if (travelled < 5) return;
      settle = FOLLOW;
      const spread = () => {
        const [a, b] = [...fingers.values()];
        return Math.hypot(a[0] - b[0], a[1] - b[1]);
      };
      const wide = fingers.size > 1 ? spread() : 0;
      fingers.set(event.pointerId, [event.clientX, event.clientY]);
      if (wide) {
        zoom(wide / Math.max(1, spread()));
        slide(dx / 2, dy / 2);
      } else if (event.shiftKey || event.buttons & 6) slide(dx, dy);
      else {
        cam.yaw.goal -= dx * 0.006;
        // From below, nothing could be read.
        cam.pitch.goal = Math.max(0.06, Math.min(1.5, cam.pitch.goal + dy * 0.006));
      }
      node.style.cursor = 'grabbing';
      wake();
    };
    const up = (event: PointerEvent) => {
      if (!fingers.delete(event.pointerId) || fingers.size) return;
      node.style.cursor = 'grab';
      if (travelled >= 5) return;
      const found = hit(...local(event));
      const { go, back, group: g, trait: t, layer, neuron, head } = state();
      if (found && 'neuron' in found) go({ neuron: found.neuron });
      else if (found && 'head' in found) go({ head: found.head });
      else if (!found && [g, t, layer, neuron, head].some((item) => item !== null)) back();
    };
    const lose = (event: PointerEvent) => { fingers.delete(event.pointerId); };
    const leave = () => state().setHover({ neuron: null, head: null });
    const wheel = (event: WheelEvent) => {
      event.preventDefault();
      settle = 0.09;
      zoom(Math.exp(Math.max(-60, Math.min(60, event.deltaY * (event.deltaMode ? 18 : 1))) * (event.ctrlKey ? 0.012 : 0.0028)));
      wake();
    };
    const menu = (event: Event) => event.preventDefault();
    const recentre = () => compose();
    const on: Array<[string, (event: never) => void]> = [['pointerdown', down], ['pointermove', move], ['pointerup', up], ['pointercancel', lose], ['pointerleave', leave], ['contextmenu', menu], ['dblclick', recentre]];
    on.forEach(([name, handler]) => node.addEventListener(name, handler as EventListener));
    node.addEventListener('wheel', wheel, { passive: false });
    window.addEventListener('atlas:recentre', recentre);
    const stop = useAtlas.subscribe((now, before) => {
      if (layerOf(atlas, now) !== layerOf(atlas, before)) compose();
      wake();
    });
    compose(true);
    let first = true;
    const watcher = new ResizeObserver(() => { compose(first || still); first = false; });
    watcher.observe(node);
    return () => {
      stop();
      watcher.disconnect();
      cancelAnimationFrame(queued);
      api.current = null;
      on.forEach(([name, handler]) => node.removeEventListener(name, handler as EventListener));
      node.removeEventListener('wheel', wheel);
      window.removeEventListener('atlas:recentre', recentre);
      labels.current?.replaceChildren();
    };
  }, [layout, still, narrow]);

  // These come after the scene, so they also run when it has just been rebuilt.
  useEffect(() => { api.current?.values(values); }, [values, layout, still, narrow]);
  useEffect(() => {
    if (!trace || !api.current?.renderer) return;
    api.current.renderer.setPatterns(trace.attention, trace.tokens.length);
    api.current.wake();
  }, [trace, layout, still, narrow]);
  useEffect(() => {
    if (!api.current?.renderer || group === null) return;
    const flags = new Uint8Array(api.current.renderer.count);
    atlas.group.forEach((g, n) => { flags[n] = Number(g === group); });
    api.current.renderer.setMembers(flags);
    api.current.wake();
  }, [atlas.group, group, layout, still, narrow]);

  return (
    <div className="space">
      <canvas ref={canvas} role="img" aria-label="The model’s layers in 3D. The panel lists the same numbers." />
      <div className="labels" ref={labels} />
      <div className="tip" ref={tip} aria-hidden="true"><Tip atlas={atlas} /></div>
      {broken && <p className="broken">The 3D view needs WebGL 2 and a model of at most {MAX_LAYERS} layers. The panel still shows everything.</p>}
    </div>
  );
}

function Tip({ atlas }: { atlas: Atlas }) {
  const { neuron, head } = useAtlas((s) => s.hover);
  const trace = useAtlas((s) => s.trace);
  const token = useAtlas((s) => s.token);
  if (!trace) return null;
  const guess = trace.guesses[token]?.at(-1)?.[0].word ?? '';
  if (neuron !== null) {
    const group = atlas.groups[atlas.group[neuron]];
    const push = pushOf(trace, token, neuron);
    return (
      <>
        <b>Neuron {neuronName(atlas, neuron)}</b>, activation {trace.activations[token * atlas.neuronCount + neuron].toFixed(2)}
        {push !== null && Math.abs(push) >= 0.05 && <><br />Pushes “{visible(guess)}” by {points(push)}</>}
        {group.family !== 'unclear' && <><br />Usually fires on: {group.label.toLowerCase()}</>}
      </>
    );
  }
  if (head !== null) {
    return <><b>{headName(atlas, head)}</b><br />At “{visible(trace.tokens[token])}” it reads {looksAt(trace, head, token).slice(0, 3).filter((item) => item.share > 0.03).map((item) => `“${visible(trace.tokens[item.token])}” ${Math.round(item.share * 100)}%`).join(', ')}</>;
  }
  return null;
}
