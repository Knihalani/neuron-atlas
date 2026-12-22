import type { Rgb } from '../colors';
import type { Vec3 } from './camera';
import type { Layout } from './layout';

/** Uniform arrays are this long. The app knows 35 triggers, plus the unexplained. */
export const MAX_GROUPS = 48;

const BEADS = `#version 300 es
precision highp float;
layout(location=0) in vec3 ball;
layout(location=1) in vec3 disc;
layout(location=2) in float group;
layout(location=3) in float level;
uniform mat4 view, projection;
uniform vec4 place[${MAX_GROUPS}];  // centre, how far open
uniform vec4 light[${MAX_GROUPS}];  // glow, presence, off, ball radius
uniform vec3 color[${MAX_GROUPS}];
uniform float bead, scale, leveled, distance_;
uniform int selected, hovered, dust;
out vec3 tint;
out vec4 look;   // glow, presence, off, shade
out float edge, fog;
void main() {
  int g = int(group);
  vec4 p = place[g], l = light[g];
  float lag = fract(sin(float(gl_VertexID) * 12.9898) * 43758.5453) * 0.35;
  float open = smoothstep(0.0, 1.0, clamp(p.w * 1.35 - lag, 0.0, 1.0));
  vec3 closed = ball * (1.0 + 0.16 * l.x);
  // Beads swing round the axis on their way, so opening reads as unwinding.
  float turn = (1.0 - open) * open * 2.4;
  vec3 at = mix(closed, disc, open);
  at.yz = mat2(cos(turn), sin(turn), -sin(turn), cos(turn)) * at.yz;
  vec4 eye = view * vec4(p.xyz + at, 1.0);
  float size = bead * (g == dust ? mix(0.42, 1.0, open) : 1.0);
  size *= mix(1.0, 0.62 + 1.1 * level, leveled);
  // Dust stays behind the subject.
  if (g == dust) size *= mix(smoothstep(1.0, 1.3, -eye.z / distance_), 1.0, open);
  bool chosen = gl_VertexID == selected, near = gl_VertexID == hovered;
  if (chosen) size *= 1.75; else if (near) size *= 1.4;
  // Beads right in front of the camera would only be in the way.
  if (!chosen) size *= smoothstep(0.12, 0.3, -eye.z / distance_);
  gl_Position = projection * eye;
  gl_PointSize = 2.0 * size * scale / -eye.z + 1.0;
  edge = 2.0 / gl_PointSize;
  tint = color[g];
  float depth = length(ball) / max(l.w, 0.01);
  look = vec4(max(l.x, level * leveled), max(l.y, level * leveled), l.z, mix(mix(0.35, 1.0, clamp(depth * depth, 0.0, 1.0)), 0.92, open));
  if (chosen || near) look = vec4(1.0, 1.0, 0.0, 1.0);
  if (chosen) tint = vec3(1.0, 0.97, 0.92);
  fog = smoothstep(0.9, 2.3, -eye.z / distance_);
}`;

const BEAD_LIGHT = `#version 300 es
precision highp float;
in vec3 tint;
in vec4 look;
in float edge, fog;
out vec4 result;
void main() {
  vec2 q = gl_PointCoord * 2.0 - 1.0;
  float r = length(q);
  float cover = 1.0 - smoothstep(1.0 - edge, 1.0, r);
  if (cover <= 0.0) discard;
  vec3 n = vec3(q.x, -q.y, sqrt(max(0.0, 1.0 - r * r)));
  float key = max(0.0, dot(n, normalize(vec3(-0.45, 0.75, 0.55))));
  float sky = 0.5 + 0.5 * n.y;
  float shine = pow(max(0.0, dot(n, normalize(vec3(-0.28, 0.5, 0.82)))), 42.0);
  float rim = pow(1.0 - n.z, 2.5);
  vec3 base = tint * tint;
  vec3 c = base * (0.16 + 0.26 * sky + 0.78 * key) * look.w;
  c += base * vec3(1.0, 0.7, 0.9) * rim * 0.28 * look.w + vec3(0.3 * shine * look.w);
  c = mix(c, (base * 1.25 + 0.12) * (0.62 + 0.5 * n.z), 0.85 * look.x);
  // Off: an ember of its colour and nothing more.
  c = mix(c, vec3(0.022, 0.017, 0.028) * (0.6 + sky) + base * rim * 0.05, look.z);
  vec3 air = vec3(0.021, 0.011, 0.031);
  c = mix(air, c, look.y * (1.0 - 0.65 * fog));
  result = vec4(sqrt(c), cover);
}`;

const SKY = `#version 300 es
void main() { gl_Position = vec4(vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0), 0.0, 1.0); }`;

const SKY_LIGHT = `#version 300 es
precision highp float;
uniform vec2 size, middle;
uniform vec3 glow;
out vec4 result;
void main() {
  vec2 p = gl_FragCoord.xy / size;
  vec2 d = (gl_FragCoord.xy - middle) / size.y;
  vec3 c = mix(vec3(0.050, 0.028, 0.066), vec3(0.128, 0.070, 0.155), p.y * p.y);
  c += glow * 0.16 * exp(-dot(d, d) * 3.2);
  float grain = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  result = vec4(c + (grain - 0.5) / 160.0, 1.0);
}`;

const LINKS = `#version 300 es
layout(location=0) in vec3 point;
layout(location=1) in vec3 toward;
layout(location=2) in vec4 paint;
layout(location=3) in float side;
uniform mat4 view, projection;
uniform vec2 size;
out vec4 color;
void main() {
  vec4 a = projection * view * vec4(point, 1.0), b = projection * view * vec4(toward, 1.0);
  vec2 way = normalize((b.xy / b.w - a.xy / a.w) * size + 1e-5);
  a.xy += vec2(-way.y, way.x) * side / size * a.w;
  gl_Position = a;
  color = paint;
}`;

const LINK_LIGHT = `#version 300 es
precision highp float;
in vec4 color;
out vec4 result;
void main() { result = color; }`;

export interface Link { from: Vec3; to: Vec3; color: Rgb; strength: number }

export interface Frame {
  view: Float32Array;
  projection: Float32Array;
  distance: number;
  width: number;
  height: number;
  ratio: number;
  /** Middle of the free area in CSS pixels, where the backdrop glows. */
  middle: [number, number];
  glow: Rgb;
  place: Float32Array;
  light: Float32Array;
  leveled: number;
  selected: number;
  hovered: number;
  links: Link[];
}

const STEPS = 28;

export function createRenderer(canvas: HTMLCanvasElement, layout: Layout, group: Uint8Array, colors: Rgb[]) {
  const gl = canvas.getContext('webgl2', { antialias: true, alpha: false, powerPreference: 'high-performance' });
  if (!gl) return null;
  const compile = (vertex: string, fragment: string) => {
    const program = gl.createProgram();
    for (const [kind, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]] as const) {
      const shader = gl.createShader(kind)!;
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(shader) ?? 'Shader error');
    }
    gl.linkProgram(program);
    const names = new Map<string, WebGLUniformLocation | null>();
    return { program, at: (name: string) => names.get(name) ?? (names.set(name, gl.getUniformLocation(program, name)), names.get(name)!) };
  };
  const beads = compile(BEADS, BEAD_LIGHT);
  const sky = compile(SKY, SKY_LIGHT);
  const wires = compile(LINKS, LINK_LIGHT);
  const count = group.length;
  const attribute = (slot: number, width: number, data: Float32Array | Uint8Array, usage: number = gl.STATIC_DRAW) => {
    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, data, usage);
    gl.enableVertexAttribArray(slot);
    gl.vertexAttribPointer(slot, width, data instanceof Uint8Array ? gl.UNSIGNED_BYTE : gl.FLOAT, false, 0, 0);
    return buffer;
  };
  const blank = gl.createVertexArray();
  const field = gl.createVertexArray();
  gl.bindVertexArray(field);
  attribute(0, 3, layout.ball);
  attribute(1, 3, layout.disc);
  attribute(2, 1, group);
  const levels = attribute(3, 1, new Float32Array(count), gl.DYNAMIC_DRAW);
  const web = gl.createVertexArray();
  const webData = gl.createBuffer();
  gl.bindVertexArray(web);
  gl.bindBuffer(gl.ARRAY_BUFFER, webData);
  for (const [slot, width, offset] of [[0, 3, 0], [1, 3, 12], [2, 4, 24], [3, 1, 40]]) {
    gl.enableVertexAttribArray(slot);
    gl.vertexAttribPointer(slot, width, gl.FLOAT, false, 44, offset);
  }
  const shades = new Float32Array(MAX_GROUPS * 3);
  colors.forEach((color, g) => shades.set(color, g * 3));
  gl.enable(gl.DEPTH_TEST);

  return {
    setLevels(values: Float32Array) {
      gl.bindBuffer(gl.ARRAY_BUFFER, levels);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, values);
    },
    draw(now: Frame) {
      const [w, h] = [Math.round(now.width * now.ratio), Math.round(now.height * now.ratio)];
      if (canvas.width !== w || canvas.height !== h) [canvas.width, canvas.height] = [w, h];
      gl.viewport(0, 0, w, h);
      gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.depthMask(false);
      gl.disable(gl.DEPTH_TEST);
      gl.useProgram(sky.program);
      gl.bindVertexArray(blank);
      gl.uniform2f(sky.at('size'), w, h);
      gl.uniform2f(sky.at('middle'), now.middle[0] * now.ratio, h - now.middle[1] * now.ratio);
      gl.uniform3fv(sky.at('glow'), now.glow);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.enable(gl.DEPTH_TEST);
      gl.depthMask(true);

      gl.useProgram(beads.program);
      gl.bindVertexArray(field);
      gl.uniformMatrix4fv(beads.at('view'), false, now.view);
      gl.uniformMatrix4fv(beads.at('projection'), false, now.projection);
      gl.uniform4fv(beads.at('place'), now.place);
      gl.uniform4fv(beads.at('light'), now.light);
      gl.uniform3fv(beads.at('color'), shades);
      gl.uniform1f(beads.at('bead'), layout.bead);
      gl.uniform1f(beads.at('scale'), (now.projection[5] * h) / 2);
      gl.uniform1f(beads.at('distance_'), now.distance);
      gl.uniform1f(beads.at('leveled'), now.leveled);
      gl.uniform1i(beads.at('selected'), now.selected);
      gl.uniform1i(beads.at('hovered'), now.hovered);
      gl.uniform1i(beads.at('dust'), colors.length - 1);
      gl.enable(gl.SAMPLE_ALPHA_TO_COVERAGE);
      gl.drawArrays(gl.POINTS, 0, count);
      gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE);

      gl.disable(gl.DEPTH_TEST);
      this.wire(now, w, h);
      // The chosen neuron again, over everything, so it is never lost behind its neighbours.
      if (now.selected >= 0) {
        gl.useProgram(beads.program);
        gl.bindVertexArray(field);
        gl.drawArrays(gl.POINTS, now.selected, 1);
      }
    },
    wire(now: Frame, w: number, h: number) {
      if (!now.links.length) return;
      const data: number[] = [];
      for (const { from, to, color, strength } of now.links) {
        const lift = Math.hypot(...from.map((value, i) => value - to[i])) * 0.07;
        const on = (t: number): Vec3 => [0, 1, 2].map((i) => from[i] + (to[i] - from[i]) * t + (i === 1 ? 4 * t * (1 - t) * lift : 0)) as Vec3;
        const push = (t: number, side: number) => data.push(...on(t), ...on(t + 0.01), ...color, 0.25 + 0.6 * t, side * (1.6 + 3 * strength) * now.ratio * (1.25 - 0.7 * t));
        for (let s = 0; s <= STEPS; s++) {
          if (!s) push(0, 1);
          push(s / STEPS, 1);
          push(s / STEPS, -1);
          if (s === STEPS) push(1, -1);
        }
      }
      gl.useProgram(wires.program);
      gl.bindVertexArray(web);
      gl.bindBuffer(gl.ARRAY_BUFFER, webData);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.DYNAMIC_DRAW);
      gl.uniformMatrix4fv(wires.at('view'), false, now.view);
      gl.uniformMatrix4fv(wires.at('projection'), false, now.projection);
      gl.uniform2f(wires.at('size'), w, h);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, data.length / 11);
      gl.disable(gl.BLEND);
    },
  };
}
