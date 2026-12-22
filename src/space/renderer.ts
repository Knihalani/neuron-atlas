import type { Palette, Rgb } from '../color';
import { Camera, forward, project, viewProjection, type Mat4, type Vec3 } from './camera';
import { DISC, pillarHeight, TALL, type SpaceLayout } from './layout';

const MAX_LAYERS = 96;
/** Share of an animation spent travelling from the first slide to the last. */
const WAVE = 0.55;

const CLOCK = `
uniform float clock;
uniform float layers;
float progress(float layer) {
  float t = clamp((clock * ${(1 / (1 - WAVE)).toFixed(4)} - layer / layers * ${(WAVE / (1 - WAVE)).toFixed(4)}), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}`;

const PILLAR_VERTEX = `#version 300 es
in vec3 corner;
in vec3 normal;
in vec2 place;
in float layer;
in vec2 value;
in vec2 weight;
uniform mat4 view;
uniform vec2 slides[${MAX_LAYERS}]; // position, and 1 if its pillars are shown
uniform float radius;
uniform float tall;
uniform float chosen;
uniform vec3 more; uniform vec3 less; uniform vec3 none; uniform vec3 ground;
uniform vec3 eye;
uniform float dark;
out vec3 tint;
${CLOCK}
void main() {
  float t = progress(layer);
  float v = mix(value.x, value.y, t);
  float w = mix(weight.x, weight.y, t);
  float strength = min(1.0, abs(v) / ${TALL.toFixed(1)});
  float height = tall * (0.03 + 0.97 * pow(strength, 0.9)) * mix(0.25, 1.0, w);
  vec2 slide = slides[int(layer)];
  float wide = slide.y * radius * mix(0.6, 1.0, w) * (float(gl_InstanceID) == chosen ? 1.5 : 1.0);
  vec3 p = vec3(slide.x + corner.x * height * slide.y, place + corner.yz * wide);
  gl_Position = view * vec4(p, 1.0);
  vec3 stain = mix(none, v < 0.0 ? less : more, pow(min(1.0, abs(v) / 4.0), 0.85));
  // Lit from above and the viewer's left; feet are darker, where neighbours would block the light.
  float light = 0.8 + 0.2 * dot(normal, normalize(vec3(0.75, 0.6, 0.35)));
  light *= mix(mix(0.72, 0.5, dark), 1.0, max(corner.x, 0.35));
  light += 0.07 * normal.x + dark * 0.12 * strength * corner.x;
  tint = mix(ground, stain * light, mix(0.13, 1.0, w));
}`;
const PILLAR_FRAGMENT = `#version 300 es
precision mediump float;
in vec3 tint;
out vec4 color;
void main() { color = vec4(tint, 1.0); }`;

const DISC_VERTEX = `#version 300 es
in vec2 corner;
uniform mat4 view;
uniform vec4 disc; // x, y, z, radius
out vec2 at;
void main() {
  at = corner * 1.04;
  gl_Position = view * vec4(disc.x, disc.yz + at * disc.w, 1.0);
}`;
// A slide is barely-there glass with a bright rim. The same shader rings an island.
const DISC_FRAGMENT = `#version 300 es
precision highp float;
in vec2 at;
uniform vec4 fill;
uniform vec4 rim;
uniform float thick; // in pixels
out vec4 color;
void main() {
  float d = length(at);
  float px = fwidth(d);
  float inside = clamp((1.0 - d) / px + 0.5, 0.0, 1.0);
  float edge = inside * clamp((d - 1.0) / px + thick + 0.5, 0.0, 1.0);
  float glass = fill.a * inside * (0.72 + 0.9 * pow(min(d, 1.0), 7.0));
  float a = max(glass, edge * rim.a);
  color = vec4(mix(fill.rgb, rim.rgb, edge) * a, a);
}`;

const LINK_VERTEX = `#version 300 es
in vec3 position;
in vec3 next;
in vec2 side; // -1 or 1, and distance along 0..1
in vec4 stain;
uniform mat4 view;
uniform vec2 pixels;
out vec4 tint;
out float across;
out float along;
void main() {
  vec4 a = view * vec4(position, 1.0);
  vec4 b = view * vec4(next, 1.0);
  vec2 d = normalize((b.xy / b.w - a.xy / a.w) * pixels + 1e-6);
  a.xy += vec2(-d.y, d.x) * side.x * (stain.a * 3.0 + 1.5) / pixels * a.w * 2.0;
  gl_Position = a;
  tint = stain;
  across = side.x;
  along = side.y;
}`;
const LINK_FRAGMENT = `#version 300 es
precision mediump float;
in vec4 tint;
in float across;
in float along;
uniform float grown;
out vec4 color;
void main() {
  if (along > grown) discard;
  float a = smoothstep(1.0, 0.45, abs(across)) * (0.35 + 0.65 * tint.a);
  color = vec4(tint.rgb * a, a);
}`;

export interface Link { from: number; to: number; weight: number }

export interface Look {
  palette: Palette;
  ground: Rgb;
  glass: Rgb;
  glassAlpha: number;
  rim: Rgb;
  rimAlpha: number;
  ink: Rgb;
  dark: boolean;
}

const SIDES = 6;

/** Six-sided pillar standing on the slide, pointing towards the output. Its hidden foot is left out. */
function pillar(): { points: Float32Array<ArrayBuffer>; indices: Uint16Array } {
  const points: number[] = [];
  const indices: number[] = [];
  for (let i = 0; i < SIDES; i++) {
    const angle = (i / SIDES) * Math.PI * 2;
    const [c, s] = [Math.cos(angle), Math.sin(angle)];
    points.push(0, c, s, 0, c, s, 1, c, s, 0, c, s, 1, c, s, 1, 0, 0);
    const [a, b] = [i * 3, ((i + 1) % SIDES) * 3];
    indices.push(a, b, a + 1, a + 1, b, b + 1);
    if (i > 0 && i < SIDES - 1) indices.push(2, a + 2, b + 2);
  }
  return { points: new Float32Array(points), indices: new Uint16Array(indices) };
}

/** Draws the rack of slides. Asks for frames only while something is moving. */
export class SpaceRenderer {
  readonly camera = new Camera({ yaw: 1, pitch: 0.3, distance: 40, target: [0, 0, 0] });
  /** Called after each frame, so labels can follow. */
  onFrame: () => void = () => {};
  matrix: Mat4 = new Float32Array(16);
  width = 1;
  height = 1;
  slides: Float32Array;

  private gl: WebGL2RenderingContext;
  private programs: Record<'pillar' | 'disc' | 'link', { program: WebGLProgram; at: (name: string) => WebGLUniformLocation | null }>;
  private vaos: Record<'pillar' | 'disc' | 'link', WebGLVertexArrayObject>;
  private values: WebGLBuffer;
  private weights: WebGLBuffer;
  private linkBuffer: WebGLBuffer;
  private linkVertices = 0;
  private linkBegan = 0;
  private count: number;
  private from: { value: Float32Array; weight: Float32Array };
  private to: { value: Float32Array; weight: Float32Array };
  private began = -1e9;
  private time = 1;
  private slideFrom: Float32Array;
  private slideTo: Float32Array;
  private slideBegan = -1e9;
  private open: number | null = null;
  /** How far the other slides have faded, from 0 to 1. */
  private openness = 0;
  private openFrom = 0;
  private opening = 0;
  private frame = 0;
  private chosen = -1;
  private islands: Array<{ cluster: number; strong: boolean }> = [];
  private look!: Look;
  private still = false;

  constructor(private canvas: HTMLCanvasElement, private layout: SpaceLayout) {
    const gl = canvas.getContext('webgl2', { alpha: true, antialias: true, premultipliedAlpha: true, powerPreference: 'high-performance' });
    if (!gl) throw new Error('This browser cannot draw in 3D because WebGL 2 is turned off.');
    this.gl = gl;
    this.count = layout.y.length;
    this.slides = layout.slides.slice();
    this.slideFrom = this.slides;
    this.slideTo = this.slides;
    this.from = { value: new Float32Array(this.count), weight: new Float32Array(this.count).fill(1) };
    this.to = { value: this.from.value.slice(), weight: this.from.weight.slice() };
    this.programs = {
      pillar: this.build(PILLAR_VERTEX, PILLAR_FRAGMENT),
      disc: this.build(DISC_VERTEX, DISC_FRAGMENT),
      link: this.build(LINK_VERTEX, LINK_FRAGMENT),
    };

    const buffer = (data: BufferSource | null) => {
      const made = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, made);
      if (data) gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      return made;
    };
    const attribute = (program: WebGLProgram, name: string, size: number, stride: number, offset: number, each = 0) => {
      const at = gl.getAttribLocation(program, name);
      if (at < 0) return;
      gl.enableVertexAttribArray(at);
      gl.vertexAttribPointer(at, size, gl.FLOAT, false, stride * 4, offset * 4);
      gl.vertexAttribDivisor(at, each);
    };

    const shape = pillar();
    const pillars = gl.createVertexArray();
    gl.bindVertexArray(pillars);
    buffer(shape.points);
    attribute(this.programs.pillar.program, 'corner', 3, 6, 0);
    attribute(this.programs.pillar.program, 'normal', 3, 6, 3);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, shape.indices, gl.STATIC_DRAW);
    const fixed = new Float32Array(this.count * 3);
    for (let n = 0; n < this.count; n++) fixed.set([layout.y[n], layout.z[n], layout.layer[n]], n * 3);
    buffer(fixed);
    attribute(this.programs.pillar.program, 'place', 2, 3, 0, 1);
    attribute(this.programs.pillar.program, 'layer', 1, 3, 2, 1);
    this.values = buffer(null);
    attribute(this.programs.pillar.program, 'value', 2, 2, 0, 1);
    this.weights = buffer(null);
    attribute(this.programs.pillar.program, 'weight', 2, 2, 0, 1);

    const discs = gl.createVertexArray();
    gl.bindVertexArray(discs);
    buffer(new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]));
    attribute(this.programs.disc.program, 'corner', 2, 2, 0);

    const links = gl.createVertexArray();
    gl.bindVertexArray(links);
    this.linkBuffer = buffer(null);
    [['position', 3, 0], ['next', 3, 3], ['side', 2, 6], ['stain', 4, 8]].forEach(([name, size, offset]) => {
      attribute(this.programs.link.program, name as string, size as number, 12, offset as number);
    });
    gl.bindVertexArray(null);
    this.vaos = { pillar: pillars, disc: discs, link: links };
    this.upload();
  }

  private build(vertex: string, fragment: string) {
    const { gl } = this;
    const program = gl.createProgram();
    for (const [type, code] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]] as const) {
      const shader = gl.createShader(type)!;
      gl.shaderSource(shader, code);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader) ?? 'Shader error');
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    const known = new Map<string, WebGLUniformLocation | null>();
    return {
      program,
      at: (name: string) => {
        if (!known.has(name)) known.set(name, gl.getUniformLocation(program, name));
        return known.get(name)!;
      },
    };
  }

  resize(width: number, height: number) {
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    this.width = width;
    this.height = height;
    this.canvas.width = Math.max(1, Math.round(width * ratio));
    this.canvas.height = Math.max(1, Math.round(height * ratio));
    this.draw(performance.now());
  }

  setLook(look: Look, still: boolean) {
    this.look = look;
    this.still = still;
    this.wake();
  }

  private clock(now: number) {
    return Math.max(0, Math.min(1, (now - this.began) / this.time));
  }

  /** Where a layer is in the running animation. Mirrors the shader. */
  private progress(clock: number, layer: number) {
    const t = Math.max(0, Math.min(1, clock / (1 - WAVE) - (layer / Math.max(1, this.slides.length)) * (WAVE / (1 - WAVE))));
    return t * t * (3 - 2 * t);
  }

  private upload() {
    const { gl } = this;
    for (const [buffer, a, b] of [[this.values, this.from.value, this.to.value], [this.weights, this.from.weight, this.to.weight]] as const) {
      const pairs = new Float32Array(this.count * 2);
      for (let n = 0; n < this.count; n++) {
        pairs[n * 2] = a[n];
        pairs[n * 2 + 1] = b[n];
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, pairs, gl.DYNAMIC_DRAW);
    }
  }

  /** Grows every pillar to a new value, starting at the input slide and sweeping to the output. */
  show(value: Float32Array, weight: Float32Array, time: number) {
    const clock = this.clock(performance.now());
    const now = { value: new Float32Array(this.count), weight: new Float32Array(this.count) };
    for (let n = 0; n < this.count; n++) {
      const t = this.progress(clock, this.layout.layer[n]);
      now.value[n] = this.from.value[n] + (this.to.value[n] - this.from.value[n]) * t;
      now.weight[n] = this.from.weight[n] + (this.to.weight[n] - this.from.weight[n]) * t;
    }
    this.from = now;
    this.to = { value: value.slice(), weight: weight.slice() };
    this.began = performance.now();
    this.time = this.still ? 1 : time;
    this.upload();
    this.wake();
  }

  /** Slides glide to new resting places; `from` sets where they start, for the opening. */
  moveSlides(to: Float32Array, open: number | null, from?: Float32Array) {
    if (open !== null) this.open = open;
    this.opening = open !== null ? 1 : 0;
    this.openFrom = this.openness;
    this.slideFrom = (from ?? this.slides).slice();
    this.slideTo = to;
    this.slideBegan = this.still ? -1e9 : performance.now();
    this.wake();
  }

  setMarks(chosen: number | null, islands: Array<{ cluster: number; strong: boolean }>) {
    this.chosen = chosen ?? -1;
    this.islands = islands;
    this.wake();
  }

  /** Curves between neurons on different slides, drawn on from the earlier end. */
  setLinks(links: Link[], colors: Palette, slides: Float32Array) {
    const steps = 40;
    const data: number[] = [];
    const { y, z, layer } = this.layout;
    const strongest = Math.max(...links.map((link) => Math.abs(link.weight)), 1e-6);
    for (const { from, to, weight } of links) {
      const a: Vec3 = [slides[layer[from]] + this.tip(from), y[from], z[from]];
      const b: Vec3 = [slides[layer[to]], y[to], z[to]];
      const reach = (b[0] - a[0]) * 0.5;
      const point = (t: number): Vec3 => {
        const u = 1 - t;
        const [p, q, r, s] = [u * u * u, 3 * u * u * t, 3 * u * t * t, t * t * t];
        return [p * a[0] + q * (a[0] + reach) + r * (b[0] - reach) + s * b[0], (p + q) * a[1] + (r + s) * b[1], (p + q) * a[2] + (r + s) * b[2]];
      };
      const stain = [...(weight >= 0 ? colors.more : colors.less), Math.abs(weight) / strongest];
      for (let i = 0; i < steps; i++) {
        const here = [...point(i / steps), ...point((i + 1) / steps)];
        const there = [...point((i + 1) / steps), ...point((i + 2) / steps)];
        const at = (ends: number[], side: number, t: number) => data.push(...ends, side, t, ...stain);
        at(here, -1, i / steps); at(here, 1, i / steps); at(there, -1, (i + 1) / steps);
        at(there, -1, (i + 1) / steps); at(here, 1, i / steps); at(there, 1, (i + 1) / steps);
      }
    }
    const { gl } = this;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.linkBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
    this.linkVertices = data.length / 12;
    this.linkBegan = this.still ? -1e9 : performance.now();
    this.wake();
  }

  /** How far a neuron's pillar currently stands out of its slide. */
  private tip(n: number) {
    return pillarHeight(this.to.value[n], this.layout.tall) * (0.25 + 0.75 * this.to.weight[n]);
  }

  position(n: number): Vec3 {
    return [this.slides[this.layout.layer[n]] + this.tip(n), this.layout.y[n], this.layout.z[n]];
  }

  screen(at: Vec3): Vec3 | null {
    return project(this.matrix, at[0], at[1], at[2], this.width, this.height);
  }

  /** The front-most pillar under the pointer, or the nearest one within a few pixels. */
  pick(px: number, py: number): number | null {
    const m = this.matrix;
    const { y, z, layer, radius } = this.layout;
    let found: number | null = null;
    let best = Infinity;
    for (let n = 0; n < this.count; n++) {
      if (this.to.weight[n] < 0.5) continue;
      const x = this.slides[layer[n]];
      const a = project(m, x + this.tip(n), y[n], z[n], this.width, this.height);
      if (!a || Math.abs(a[0] - px) > 120 || Math.abs(a[1] - py) > 120) continue;
      const b = project(m, x, y[n], z[n], this.width, this.height)!;
      const dx = b[0] - a[0];
      const dy = b[1] - a[1];
      const t = Math.max(0, Math.min(1, ((px - a[0]) * dx + (py - a[1]) * dy) / (dx * dx + dy * dy || 1)));
      const miss = Math.hypot(px - a[0] - dx * t, py - a[1] - dy * t);
      const size = (radius * this.height * 1.96) / a[2];
      if (miss > size + 3) continue;
      // Direct hits compete on depth; near misses always lose to them.
      const cost = miss <= size ? a[2] + t * 0.2 : 1000 + miss;
      if (cost < best) { best = cost; found = n; }
    }
    return found;
  }

  wake() {
    if (!this.frame) this.frame = requestAnimationFrame(this.tick);
  }

  private tick = (now: number) => {
    this.frame = 0;
    const flying = this.camera.tick(now);
    const t = Math.max(0, Math.min(1, (now - this.slideBegan) / 1300));
    const k = 1 - (1 - t) ** 4;
    this.slides = this.slideTo.map((x, l) => this.slideFrom[l] + (x - this.slideFrom[l]) * k);
    this.openness = this.openFrom + (this.opening - this.openFrom) * k;
    this.draw(now);
    if (flying || t < 1 || this.clock(now) < 1 || (this.linkVertices && now - this.linkBegan < 1000)) this.wake();
  };

  private draw(now: number) {
    const { gl, look, layout } = this;
    if (!look || this.width < 2) return;
    const m = this.matrix = viewProjection(this.camera.pose, this.width / this.height);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.depthMask(true);

    let { program, at } = this.programs.pillar;
    gl.useProgram(program);
    gl.uniformMatrix4fv(at('view'), false, m);
    const presence = (l: number) => (this.open === null || l === this.open ? 1 : 1 - this.openness);
    gl.uniform2fv(at('slides'), [...this.slides].flatMap((x, l) => [x, presence(l)]));
    gl.uniform1f(at('radius'), layout.radius);
    gl.uniform1f(at('tall'), layout.tall);
    gl.uniform1f(at('chosen'), this.chosen);
    gl.uniform1f(at('clock'), this.clock(now));
    gl.uniform1f(at('layers'), Math.max(1, this.slides.length));
    gl.uniform1f(at('dark'), look.dark ? 1 : 0);
    gl.uniform3fv(at('more'), look.palette.more);
    gl.uniform3fv(at('less'), look.palette.less);
    gl.uniform3fv(at('none'), look.palette.none);
    gl.uniform3fv(at('ground'), look.ground);
    gl.bindVertexArray(this.vaos.pillar);
    gl.drawElementsInstanced(gl.TRIANGLES, SIDES * 6 + (SIDES - 2) * 3, gl.UNSIGNED_SHORT, 0, this.count);

    // Glass after everything solid, furthest slide first, so it veils only what is behind it.
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    ({ program, at } = this.programs.disc);
    gl.useProgram(program);
    gl.bindVertexArray(this.vaos.disc);
    gl.uniformMatrix4fv(at('view'), false, m);
    const ratio = this.canvas.width / this.width;
    const order = [...this.slides.keys()];
    const ahead = forward(this.camera.pose)[0];
    order.sort((a, b) => (this.slides[b] - this.slides[a]) * Math.sign(ahead));
    for (const l of order) {
      // Slides behind the open one stay as outlines; those in front leave the view clear.
      const seen = Math.max(presence(l), this.open !== null && l < this.open ? 0.3 : 0);
      if (seen < 0.02) continue;
      gl.uniform4f(at('disc'), this.slides[l], 0, 0, DISC);
      gl.uniform4f(at('fill'), ...look.glass, look.glassAlpha * presence(l));
      gl.uniform4f(at('rim'), ...look.rim, look.rimAlpha * seen);
      gl.uniform1f(at('thick'), 1.2 * ratio);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      for (const { cluster, strong } of presence(l) > 0.5 ? this.islands : []) {
        const island = layout.islands[cluster];
        gl.uniform4f(at('disc'), this.slides[l] + 0.01, island.y, island.z, island.radius);
        gl.uniform4f(at('fill'), ...look.ink, 0);
        gl.uniform4f(at('rim'), ...look.ink, strong ? 0.75 : 0.45);
        gl.uniform1f(at('thick'), (strong ? 1.5 : 1.1) * ratio);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
    }

    if (this.linkVertices) {
      ({ program, at } = this.programs.link);
      gl.useProgram(program);
      gl.bindVertexArray(this.vaos.link);
      gl.uniformMatrix4fv(at('view'), false, m);
      gl.uniform2f(at('pixels'), this.width, this.height);
      gl.uniform1f(at('grown'), Math.min(1, (now - this.linkBegan) / 900) * 1.02);
      gl.disable(gl.DEPTH_TEST);
      gl.drawArrays(gl.TRIANGLES, 0, this.linkVertices);
    }
    gl.bindVertexArray(null);
    this.onFrame();
  }

  dispose() {
    cancelAnimationFrame(this.frame);
    this.frame = -1;
  }
}
