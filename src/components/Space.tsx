import { useEffect, useMemo, useRef, useState } from 'react';
import { FAMILIES, rgb } from '../colors';
import { SHORT } from '../corpus';
import { glow, useNarrow, useStill, useTrait, visible } from '../hooks';
import { axes, frame, project, projectionMatrix, Spring, viewMatrix, FOCAL, type Insets, type Pose, type Vec3 } from '../space/camera';
import { layOut } from '../space/layout';
import { createRenderer, MAX_GROUPS, type Link } from '../space/renderer';
import { neuronName, topTokens, useAtlas } from '../store';
import type { Atlas } from '../types';

const FLY = 0.42;
const FOLLOW = 0.07;

/** The model as a cloud of bead clusters. Owns the camera, the animation loop and all pointer input over the scene. */
export function Space({ atlas }: { atlas: Atlas }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const labels = useRef<HTMLDivElement>(null);
  const tip = useRef<HTMLDivElement>(null);
  const [broken, setBroken] = useState(false);
  const still = useStill();
  const narrow = useNarrow();
  const trait = useAtlas((s) => s.trait);
  const traitView = useTrait(atlas, trait);
  const hovered = useAtlas((s) => s.hover.neuron);
  const layout = useMemo(() => layOut(atlas), [atlas.group]);
  const colors = useMemo(() => atlas.groups.map((group) => rgb(FAMILIES[group.family].hex)), [atlas.group]);
  const wake = useRef(() => {});
  const levels = useRef<{ values: Float32Array | null; shares: Float32Array | null }>({ values: null, shares: null });

  // Per-neuron brightness, when there is something to say about single neurons.
  const reading = useAtlas((s) => s.reading);
  const token = useAtlas((s) => s.token);
  useEffect(() => {
    let values: Float32Array | null = null;
    let shares: Float32Array | null = null;
    if (reading?.responses && token !== null) {
      values = reading.responses.slice(token * atlas.neuronCount, (token + 1) * atlas.neuronCount).map((z) => Math.max(0, Math.min(1, (z - 1) / 4)));
    } else if (traitView && token === null) {
      values = traitView.levels;
      const most = Math.max(...traitView.groups.filter(({ group }) => group.family !== 'unclear').map((item) => item.share), 1e-6);
      shares = new Float32Array(atlas.groups.length);
      for (const { group, share } of traitView.groups) shares[group.id] = Math.max(0, share / most);
    }
    levels.current = { values, shares };
    wake.current();
  }, [atlas.group, reading, token, traitView]);

  useEffect(() => {
    const node = canvas.current!;
    let renderer: ReturnType<typeof createRenderer> = null;
    try {
      renderer = createRenderer(node, layout, atlas.group, colors);
    } catch (error) {
      console.error(error);
    }
    if (!renderer) {
      setBroken(true);
      return;
    }
    const groups = atlas.groups;
    const dust = groups.length - 1;
    const G = groups.length;
    const center = (g: number): Vec3 => [layout.centers[g * 3], layout.centers[g * 3 + 1], layout.centers[g * 3 + 2]];

    const state = () => useAtlas.getState();
    const springs = () => Array.from({ length: G }, () => new Spring(0));
    const open = springs();
    const glows = springs();
    const presence = springs();
    const offs = springs();
    const leveled = new Spring(0);
    const push = Array.from({ length: G }, () => [new Spring(0), new Spring(0), new Spring(0)]);
    const place = new Float32Array(MAX_GROUPS * 4);
    const light = new Float32Array(MAX_GROUPS * 4);
    const backdrop = [new Spring(0), new Spring(0), new Spring(0)];
    const cam = { yaw: new Spring(0.5), pitch: new Spring(0.5), distance: new Spring(60), x: new Spring(0), y: new Spring(0), z: new Spring(0) };
    let settle = FLY;
    let touched = still;
    let home = { distance: 20 };
    let shown: Float32Array | null = null;
    let queued = 0;
    let last = 0;
    let width = 0;
    let height = 0;
    let insets: Insets = { left: 0, right: 0, top: 0, bottom: 0 };
    let view: Float32Array = new Float32Array(16);
    let projection: Float32Array = new Float32Array(16);

    const names = groups.map((group) => {
      const label = document.createElement('button');
      label.className = 'name';
      label.tabIndex = -1;
      label.textContent = SHORT[group.pattern] ?? group.label;
      label.style.setProperty('--hue', FAMILIES[group.family].hex);
      label.onclick = () => state().go({ group: group.id });
      label.onpointerenter = () => state().setHover({ group: group.id });
      label.onpointerleave = () => state().setHover({ group: null });
      labels.current!.append(label);
      return label;
    });
    const layers = Array.from({ length: atlas.model.layerCount }, (_, l) => {
      const label = document.createElement('span');
      label.className = 'layer';
      label.textContent = l === 0 ? 'Layer 0, reads first' : l === atlas.model.layerCount - 1 ? `Layer ${l}, speaks last` : `Layer ${l}`;
      labels.current!.append(label);
      return label;
    });

    /** Where a neuron is once everything has come to rest. */
    const spot = (n: number): Vec3 => {
      const g = atlas.group[n];
      const source = state().group === g ? layout.disc : layout.ball;
      return [0, 1, 2].map((a) => layout.centers[g * 3 + a] + push[g][a].value + source[n * 3 + a]) as Vec3;
    };

    const measure = () => {
      const box = node.getBoundingClientRect();
      width = box.width;
      height = box.height;
      const panel = document.querySelector('.panel')?.getBoundingClientRect();
      const dock = document.querySelector('.dock')?.getBoundingClientRect();
      insets = { left: 20, right: 20, top: 74, bottom: dock ? box.bottom - dock.top + 14 : 20 };
      if (panel && panel.width < box.width * 0.7) insets.right = box.right - panel.left + 14;
      else if (panel) insets.bottom = Math.max(insets.bottom, box.bottom - panel.top + 10);
    };

    const aim = (pose: Pose, jump = false) => {
      // The short way round.
      const turn = Math.PI * 2;
      const yaw = pose.yaw + Math.round((cam.yaw.value - pose.yaw) / turn) * turn;
      const goals = [yaw, pose.pitch, pose.distance, ...pose.target];
      Object.values(cam).forEach((spring, i) => { if (jump) spring.jump(goals[i]); else spring.goal = goals[i]; });
      home = { distance: pose.distance };
      settle = FLY;
    };

    /** Sends every other cluster to a row behind the open one, along the top of the view, where links can reach them. */
    const shelve = (pose: Pose, group: number) => {
      const { right, up, back } = axes(pose);
      const depth = Math.max(pose.distance * 1.7, narrow ? 120 : 52);
      const others = groups.filter(({ id }) => id !== group && id !== dust);
      const free = [width - insets.left - insets.right, height - insets.top - insets.bottom];
      others.forEach(({ id }, i) => {
        const px = free[0] * ((i + 0.5) / others.length - 0.5);
        const py = -free[1] / 2 + (narrow ? 4 : 18) + (i % 2) * (narrow ? 14 : 44);
        const unit = (2 * depth) / (FOCAL * height);
        [0, 1, 2].forEach((a) => {
          push[id][a].goal = pose.target[a] + back[a] * (pose.distance - depth) + right[a] * px * unit - up[a] * py * unit - layout.centers[id * 3 + a];
        });
      });
    };

    const compose = (jump = false) => {
      const { group } = state();
      measure();
      if (group === null) {
        aim(frame(0, 0.1, groups.filter((item) => item.id !== dust).map(({ id }) => ({ at: center(id), radius: layout.radius[id] + 0.35 })), width, height, insets), jump);
      } else {
        const [x, y, z] = center(group);
        const balls = Array.from(layout.layerX[group], (offset, l) => ({ at: [x + offset, y, z] as Vec3, radius: Math.max(0.3, layout.layerWide[group][l] * 0.9) }));
        // The strip along the top is where the other clusters wait.
        const pose = frame(narrow ? -0.75 : -0.62, 0.3, balls, width, height, { ...insets, top: insets.top + (narrow ? 34 : 104) });
        aim(pose, jump);
        shelve(pose, group);
      }
      groups.forEach(({ id }) => {
        open[id].goal = id === group ? 1 : 0;
        if (group === null || id === group || id === dust) push[id].forEach((spring) => { spring.goal = 0; });
      });
      if (jump) [...open, ...push.flat()].forEach((spring) => spring.jump(spring.goal));
      wake.current();
    };

    const links = (): Link[] => {
      const { neuron, explanation } = state();
      if (neuron === null || explanation?.neuron !== neuron || open[atlas.group[neuron]].value < 0.9) return [];
      const here = spot(neuron);
      // Dust is scattered all round, so lines to it would lead out of sight. The panel lists those.
      const reachable = (link: { neuron: number }) => atlas.group[link.neuron] !== dust || state().group === dust;
      return [
        ...explanation.fedBy.filter(reachable).map((link) => ({ from: spot(link.neuron), to: here, color: colors[atlas.group[link.neuron]], strength: Math.abs(link.weight) })),
        ...explanation.feeds.filter(reachable).map((link) => ({ from: here, to: spot(link.neuron), color: colors[atlas.group[link.neuron]], strength: Math.abs(link.weight) })),
      ];
    };

    const place2d = (at: Vec3) => project(view, projection, at, width, height);

    const drawLabels = () => {
      const { group, hover, reading: read, token: word } = state();
      const taken: Array<[number, number, number, number]> = [];
      const put = (label: HTMLElement, x: number, y: number, force: boolean) => {
        const w = label.offsetWidth;
        const h = label.offsetHeight;
        const box: [number, number, number, number] = [x - w / 2 - 4, y - h, x + w / 2 + 4, y];
        const inside = box[0] > 4 && box[2] < width - insets.right + 12 && box[1] > 62 && box[3] < height - insets.bottom + 16;
        const clash = taken.some((other) => box[0] < other[2] && box[2] > other[0] && box[1] < other[3] && box[3] > other[1]);
        const show = inside && (force || !clash);
        label.classList.toggle('shown', show);
        if (!show) return;
        taken.push(box);
        label.style.transform = `translate(${(x - w / 2).toFixed(1)}px, ${(y - h).toFixed(1)}px)`;
      };
      const rank = (id: number) => (hover.group === id ? 1e6 : 0) + (read && word !== null ? glow(read.levels[id][word]) * 1e5 : 0) + groups[id].size;
      const order = groups.map((item) => item.id).sort((a, b) => rank(b) - rank(a));
      for (const id of order) {
        const label = names[id];
        const lit = read && word !== null ? glow(read.levels[id][word]) : 0;
        label.classList.toggle('lit', lit > 0.35 || hover.group === id);
        label.classList.toggle('dimmed', read !== null && word !== null && lit <= 0.35 && hover.group !== id);
        if (id === dust || (group !== null && hover.group !== id) || group === id) {
          label.classList.remove('shown');
          continue;
        }
        const [x, y, depth] = place2d(center(id).map((value, a) => value + push[id][a].value) as Vec3);
        const radius = (layout.radius[id] * projection[5] * height) / 2 / depth;
        // On its cluster, so there is no doubt whose name it is. The shelved ones are too small for that.
        put(label, x, group === null ? y + label.offsetHeight / 2 : y + radius + 24, hover.group === id);
      }
      layers.forEach((label, l) => {
        const spread = group === null ? 0 : open[group].value;
        if (group === null || spread < 0.85 || !groups[group].layers[l]) return label.classList.remove('shown');
        const [cx, cy, cz] = center(group);
        const [x, y] = place2d([cx + layout.layerX[group][l], cy - layout.layerWide[group][l] - 0.15, cz]);
        put(label, x, y + 24, false);
      });
      const n = hover.neuron;
      const box = tip.current;
      if (box) {
        box.classList.toggle('shown', n !== null);
        if (n !== null) {
          const [x, y] = place2d(spot(n));
          box.style.transform = `translate(${Math.min(x + 14, width - insets.right - 210).toFixed(1)}px, ${(y + 12).toFixed(1)}px)`;
        }
      }
    };

    const tick = (time: number) => {
      queued = 0;
      const dt = Math.min(0.05, last ? (time - last) / 1000 : 0.016);
      last = time;
      const now = state();
      const word = now.token;
      const { values, shares } = levels.current;
      let moving = false;
      const run = (spring: Spring, seconds: number) => {
        if (still) spring.jump(spring.goal);
        else moving = spring.step(dt, seconds) || moving;
      };
      if (values !== shown) {
        if (values) renderer.setLevels(values);
        shown = values;
      }
      leveled.goal = values ? 1 : 0;
      run(leveled, 0.14);
      groups.forEach(({ id }) => {
        const lit = now.reading && word !== null ? glow(now.reading.levels[id][word]) : shares && now.group === null ? shares[id] * 0.35 : 0;
        const hot = now.hover.group === id && now.group !== id ? 0.5 : 0;
        const silent = now.off && now.group === id;
        glows[id].goal = silent ? 0 : Math.max(lit, hot);
        presence[id].goal = now.group !== null
          ? (now.group === id ? 1 : Math.max(0.62, lit, hot))
          : now.reading && word !== null ? Math.max(0.2, Math.min(1, 0.2 + lit), hot)
            : shares ? Math.max(0.16, Math.min(1, 0.16 + shares[id]), hot) : 1;
        if (id === dust && now.group !== id) presence[id].goal = now.group === null && !shares && word === null ? 0.42 : 0.2;
        offs[id].goal = silent ? 1 : 0;
        run(glows[id], 0.11);
        run(presence[id], 0.2);
        run(offs[id], 0.22);
        run(open[id], 0.5);
        push[id].forEach((spring) => run(spring, 0.5));
        const at = center(id);
        place.set([at[0] + push[id][0].value, at[1] + push[id][1].value, at[2] + push[id][2].value, open[id].value], id * 4);
        light.set([glows[id].value, presence[id].value, offs[id].value, layout.radius[id]], id * 4);
      });
      const tint = now.group === null || now.off ? [0.25, 0.12, 0.3] : colors[now.group];
      backdrop.forEach((spring, i) => { spring.goal = tint[i]; run(spring, 0.4); });
      Object.values(cam).forEach((spring) => run(spring, settle));

      const pose: Pose = { yaw: cam.yaw.value, pitch: cam.pitch.value, distance: cam.distance.value, target: [cam.x.value, cam.y.value, cam.z.value] };
      // Until someone takes hold of it, the scene sways a little, which shows its depth.
      if (!touched && now.group === null && !document.hidden) {
        pose.yaw += 0.14 * Math.sin(time / 3400);
        pose.pitch += 0.04 * Math.sin(time / 4700);
        moving = true;
      }
      view = viewMatrix(pose);
      projection = projectionMatrix(width, height, insets, pose.distance);
      renderer.draw({
        view, projection, distance: pose.distance, width, height, ratio: Math.min(2, devicePixelRatio),
        middle: [insets.left + (width - insets.left - insets.right) / 2, insets.top + (height - insets.top - insets.bottom) / 2],
        glow: backdrop.map((spring) => spring.value) as Vec3, place, light, leveled: leveled.value,
        selected: now.neuron ?? -1, hovered: now.hover.neuron ?? -1, links: links(),
      });
      drawLabels();
      if (moving) wake.current();
      else last = 0;
    };
    wake.current = () => { queued ||= requestAnimationFrame(tick); };

    /** What is under a point: a bead of the open group first, else a whole cluster. */
    const hit = (x: number, y: number): { neuron: number | null; group: number | null } => {
      const { group } = state();
      const scale = (projection[5] * height) / 2;
      if (group !== null && open[group].value > 0.8) {
        let best = null;
        let near = Infinity;
        for (const n of layout.members[group]) {
          const [px, py, depth] = place2d(spot(n));
          const reach = Math.max(7, (layout.bead * scale) / depth);
          const off = Math.hypot(px - x, py - y);
          // Of the beads under the pointer, the front one.
          if (off < reach && depth + off * 0.02 < near) [best, near] = [n, depth + off * 0.02];
        }
        if (best !== null) return { neuron: best, group: null };
      }
      let found = null;
      let front = Infinity;
      for (const { id } of groups) {
        if (id === group || id === dust) continue;
        const [px, py, depth] = place2d(center(id).map((value, a) => value + push[id][a].value) as Vec3);
        if (depth < front && depth > 0.1 && Math.hypot(px - x, py - y) < Math.max(14, (layout.radius[id] * scale) / depth)) [found, front] = [id, depth];
      }
      return { neuron: null, group: found };
    };

    const fingers = new Map<number, [number, number]>();
    let travelled = 0;
    let swing = [0, 0, 0];
    const local = (event: { clientX: number; clientY: number }): [number, number] => {
      const box = node.getBoundingClientRect();
      return [event.clientX - box.left, event.clientY - box.top];
    };
    const zoom = (factor: number) => {
      cam.distance.goal = Math.max(home.distance * 0.18, Math.min(home.distance * 2.2, cam.distance.goal * factor));
    };
    const slide = (dx: number, dy: number) => {
      const { right, up } = axes({ yaw: cam.yaw.value, pitch: cam.pitch.value });
      const unit = (2 * cam.distance.value) / (projection[5] * height);
      [cam.x, cam.y, cam.z].forEach((spring, a) => { spring.goal -= (right[a] * dx - up[a] * dy) * unit; });
    };
    const down = (event: PointerEvent) => {
      node.setPointerCapture(event.pointerId);
      if (!fingers.size) travelled = 0;
      if (!touched) {
        // Take over from the sway without a jump.
        touched = true;
      }
      fingers.set(event.pointerId, [event.clientX, event.clientY]);
      swing = [0, 0, event.timeStamp];
    };
    const move = (event: PointerEvent) => {
      const before = fingers.get(event.pointerId);
      if (!before) {
        if (event.pointerType !== 'mouse') return;
        const found = hit(...local(event));
        state().setHover(found);
        node.style.cursor = found.neuron !== null || found.group !== null ? 'pointer' : 'grab';
        return;
      }
      const dx = event.clientX - before[0];
      const dy = event.clientY - before[1];
      travelled += Math.hypot(dx, dy);
      if (travelled < 5) return;
      settle = FOLLOW;
      const spread = () => {
        const [a, b] = [...fingers.values()];
        return Math.hypot(a[0] - b[0], a[1] - b[1]);
      };
      if (fingers.size > 1) {
        const old = spread();
        fingers.set(event.pointerId, [event.clientX, event.clientY]);
        zoom(old / Math.max(1, spread()));
        slide(dx / 2, dy / 2);
      } else {
        fingers.set(event.pointerId, [event.clientX, event.clientY]);
        if (event.shiftKey || event.buttons & 6) slide(dx, dy);
        else {
          const speed = 5.2 / Math.min(width, height);
          cam.yaw.goal -= dx * speed;
          cam.pitch.goal = Math.max(-1.45, Math.min(1.45, cam.pitch.goal + dy * speed));
          const gap = Math.max(1, event.timeStamp - swing[2]);
          swing = [(-dx * speed) / gap, (dy * speed) / gap, event.timeStamp];
        }
      }
      node.style.cursor = 'grabbing';
      wake.current();
    };
    const up = (event: PointerEvent) => {
      if (!fingers.delete(event.pointerId) || fingers.size) return;
      node.style.cursor = 'grab';
      if (travelled < 5) {
        const found = hit(...local(event));
        const { go, back, group, trait: topic } = state();
        if (found.neuron !== null) go({ neuron: found.neuron });
        else if (found.group !== null) go({ group: found.group });
        else if (group !== null || topic !== null) back();
      } else if (event.timeStamp - swing[2] < 60 && !still) {
        // Let go mid-swing and it coasts.
        settle = 0.32;
        cam.yaw.goal += swing[0] * 260;
        cam.pitch.goal = Math.max(-1.45, Math.min(1.45, cam.pitch.goal + swing[1] * 200));
      }
      wake.current();
    };
    const lose = (event: PointerEvent) => { fingers.delete(event.pointerId); };
    const leave = () => state().setHover({ neuron: null, group: null });
    const wheel = (event: WheelEvent) => {
      event.preventDefault();
      touched = true;
      settle = 0.12;
      zoom(Math.exp(Math.max(-60, Math.min(60, event.deltaY * (event.deltaMode ? 18 : 1))) * (event.ctrlKey ? 0.012 : 0.0028)));
      wake.current();
    };
    const recentre = () => compose();
    const menu = (event: Event) => event.preventDefault();
    const on: Array<[string, (event: never) => void]> = [['pointerdown', down], ['pointermove', move], ['pointerup', up], ['pointercancel', lose], ['pointerleave', leave], ['contextmenu', menu]];
    on.forEach(([name, handler]) => node.addEventListener(name, handler as EventListener));
    node.addEventListener('wheel', wheel, { passive: false });
    window.addEventListener('atlas:recentre', recentre);
    document.addEventListener('visibilitychange', wake.current);
    const stop = useAtlas.subscribe((now, before) => {
      if (now.group !== before.group) compose();
      wake.current();
    });
    compose(true);
    // Arrive from further out.
    if (!still && state().group === null) cam.distance.jump(home.distance * 1.7), cam.distance.goal = home.distance;
    const watcher = new ResizeObserver(() => compose(still));
    watcher.observe(node);
    const panel = document.querySelector('.panel');
    if (panel && narrow) watcher.observe(panel);
    const dock = document.querySelector('.dock');
    if (dock) watcher.observe(dock);
    return () => {
      stop();
      watcher.disconnect();
      cancelAnimationFrame(queued);
      wake.current = () => {};
      on.forEach(([name, handler]) => node.removeEventListener(name, handler as EventListener));
      node.removeEventListener('wheel', wheel);
      window.removeEventListener('atlas:recentre', recentre);
      labels.current?.replaceChildren();
    };
  }, [layout, colors, still]);

  return (
    <div className="space">
      <canvas ref={canvas} role="img" aria-label="Clusters of neurons in 3D. The same groups and neurons are listed in the panel." />
      <div className="labels" ref={labels} />
      <div className="tip" ref={tip} aria-hidden="true">
        {hovered !== null && <><b>{neuronName(atlas, hovered)}</b> fires on {topTokens(atlas, hovered).slice(0, 3).map((t) => `“${visible(atlas.tokens[t].text)}”`).join(', ') || 'nothing in the test text'}</>}
      </div>
      {broken && <p className="broken">The 3D view needs WebGL 2, which this browser has turned off. Everything is still listed in the panel.</p>}
    </div>
  );
}
