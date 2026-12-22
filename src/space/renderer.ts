import { DOWN, GROUP, rgb, UP } from '../colors';
import type { Vec3 } from './camera';
import { cell, tile, type Layout } from './layout';

/** Deepest model the scene can hold. */
export const MAX_LAYERS = 80;

const glsl = (hex: string) => `vec3(${rgb(hex).map((value) => value.toFixed(3)).join()})`;
const SHARED = `
uniform mat4 view, projection;
uniform vec2 slots[${MAX_LAYERS + 1}];  // height, presence
const vec3 UP = ${glsl(UP)}, DOWN = ${glsl(DOWN)}, GROUP = ${glsl(GROUP)}, GROUND = vec3(0.055, 0.060, 0.068);
`;

const CELLS = `#version 300 es
precision highp float;
layout(location=0) in vec3 place;   // x, z, slot
layout(location=1) in float before;
layout(location=2) in float after;
layout(location=3) in float member;
${SHARED}
uniform float blend, grouping, muted;
uniform int selected, hovered;
out vec3 color;
const vec3 CORNERS[30] = vec3[30](
  vec3(0,1,0),vec3(0,1,1),vec3(1,1,0), vec3(1,1,0),vec3(0,1,1),vec3(1,1,1),
  vec3(0,0,1),vec3(1,0,1),vec3(0,1,1), vec3(0,1,1),vec3(1,0,1),vec3(1,1,1),
  vec3(0,0,0),vec3(0,1,0),vec3(1,0,0), vec3(1,0,0),vec3(0,1,0),vec3(1,1,0),
  vec3(0,0,0),vec3(0,0,1),vec3(0,1,0), vec3(0,1,0),vec3(0,0,1),vec3(0,1,1),
  vec3(1,0,0),vec3(1,1,0),vec3(1,0,1), vec3(1,0,1),vec3(1,1,0),vec3(1,1,1));
const float SHADE[5] = float[5](1.0, 0.72, 0.4, 0.55, 0.5);
void main() {
  vec2 slot = slots[int(place.z)];
  float value = mix(before, after, blend);
  bool in_group = member > 0.5;
  if (in_group) value *= 1.0 - muted;
  float size = abs(value);
  vec3 corner = CORNERS[gl_VertexID];
  vec3 at = vec3(place.x + (corner.x - 0.5) * 0.84, slot.x + corner.y * (0.25 + size * 5.0), place.y + (corner.z - 0.5) * 0.84);
  gl_Position = projection * view * vec4(at, 1.0);
  if (slot.y < 0.02) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  vec3 rest = vec3(0.150, 0.163, 0.185);
  vec3 c = mix(rest, value > 0.0 ? UP : DOWN, pow(size, 0.75));
  if (grouping > 0.0) {
    vec3 inside = mix(GROUP * 0.42, vec3(0.86, 1.0, 0.92), pow(size, 0.8));
    inside = mix(inside, vec3(0.02), muted * 0.9);
    c = mix(c, in_group ? inside : mix(rest * 0.72, c, 0.25), grouping);
  }
  if (gl_InstanceID == selected) c = vec3(1.0);
  else if (gl_InstanceID == hovered) c = mix(c, vec3(1.0), 0.6);
  color = mix(GROUND, c * SHADE[gl_VertexID / 6], slot.y);
}`;

const FLAT = `#version 300 es
precision highp float;
in vec3 color;
out vec4 result;
void main() { result = vec4(color, 1.0); }`;

const HEADS = `#version 300 es
precision highp float;
layout(location=0) in vec3 place;
${SHARED}
uniform float side;
uniform ivec2 shape;  // heads, tokens
uniform int selected, hovered;
out vec2 at;
out float presence;
flat out ivec2 corner;
flat out float chosen;
void main() {
  vec2 q = vec2(gl_VertexID & 1, gl_VertexID >> 1);
  int head = gl_InstanceID % shape.x, slot = int(place.z);
  gl_Position = projection * view * vec4(place.x + q.x * side, slots[slot].x + 0.25, place.y + q.y * side, 1.0);
  presence = slots[slot].y;
  if (presence < 0.02) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  at = q;
  corner = ivec2(head * shape.y, (gl_InstanceID / shape.x) * shape.y);
  chosen = gl_InstanceID == selected ? 1.0 : gl_InstanceID == hovered ? 0.6 : 0.0;
}`;

const HEAD_PAINT = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 at;
in float presence;
flat in ivec2 corner;
flat in float chosen;
uniform sampler2D patterns;
uniform int tokens, token;
uniform float strength;
${SHARED.split('\n').filter((line) => line.startsWith('const')).join('\n')}
out vec4 result;
void main() {
  vec2 p = at * float(tokens);
  ivec2 c = min(ivec2(p), ivec2(tokens - 1));
  float value = texelFetch(patterns, corner + c, 0).r;
  bool reading = c.y == token;
  vec3 rest = c.x > c.y ? vec3(0.082, 0.089, 0.101) : vec3(0.150, 0.163, 0.185);
  if (reading && c.x <= c.y) rest = vec3(0.24, 0.26, 0.29);
  vec3 color = mix(rest, UP, pow(value, 0.7) * (reading ? 1.0 : 0.42) * strength);
  // Lines between cells, once they are large enough to draw.
  vec2 wide = fwidth(p);
  vec2 near = min(fract(p), 1.0 - fract(p)) / wide;
  color *= mix(1.0, smoothstep(0.0, 0.9, min(near.x, near.y)), smoothstep(0.35, 0.12, max(wide.x, wide.y)) * 0.55);
  vec2 rim = min(at, 1.0 - at) / fwidth(at);
  color = mix(color, vec3(1.0), chosen * (1.0 - smoothstep(1.4, 2.4, min(rim.x, rim.y))));
  result = vec4(mix(GROUND, color, presence), 1.0);
}`;

const LINES = `#version 300 es
precision highp float;
layout(location=0) in vec3 from;
layout(location=1) in vec3 to;
layout(location=2) in vec4 paint;
layout(location=3) in float wide;
uniform mat4 view, projection;
uniform vec2 size;
out vec3 color;
void main() {
  vec4 a = projection * view * vec4(from, 1.0), b = projection * view * vec4(to, 1.0);
  vec2 way = normalize((b.xy / b.w - a.xy / a.w) * size + 1e-5);
  vec4 p = gl_VertexID < 2 ? a : b;
  p.xy += vec2(-way.y, way.x) * (gl_VertexID % 2 == 0 ? wide : -wide) / size * p.w;
  gl_Position = p;
  color = mix(vec3(0.055, 0.060, 0.068), paint.rgb, paint.a);
}`;

export interface Line { from: Vec3; to: Vec3; color: [number, number, number, number]; width: number; over?: boolean }

export interface Frame {
  view: Float32Array;
  projection: Float32Array;
  width: number;
  height: number;
  ratio: number;
  /** Slot by slot: height, presence. */
  slots: Float32Array;
  blend: number;
  grouping: number;
  muted: number;
  neuron: number;
  hoverNeuron: number;
  head: number;
  hoverHead: number;
  token: number;
  lines: Line[];
}

export function createRenderer(canvas: HTMLCanvasElement, layout: Layout) {
  const gl = canvas.getContext('webgl2', { antialias: true, alpha: false, powerPreference: 'high-performance' });
  if (!gl || layout.layers > MAX_LAYERS) return null;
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
  const cells = compile(CELLS, FLAT);
  const heads = compile(HEADS, HEAD_PAINT);
  const lines = compile(LINES, FLAT);

  const neurons = layout.layers * layout.inter;
  const count = neurons + (layout.layers + 1) * layout.dim;
  const places = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const s = i - neurons;
    const [x, z] = s < 0 ? cell(layout, layout.neurons, i % layout.inter) : cell(layout, layout.stream, s % layout.dim);
    places.set([x, z, s < 0 ? Math.floor(i / layout.inter) + 1 : Math.floor(s / layout.dim)], i * 3);
  }
  const attribute = (slot: number, width: number, data: Float32Array | Uint8Array, usage: number = gl.DYNAMIC_DRAW) => {
    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, data, usage);
    gl.enableVertexAttribArray(slot);
    gl.vertexAttribPointer(slot, width, data instanceof Uint8Array ? gl.UNSIGNED_BYTE : gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(slot, 1);
    return buffer;
  };
  const field = gl.createVertexArray();
  gl.bindVertexArray(field);
  attribute(0, 3, places, gl.STATIC_DRAW);
  const before = attribute(1, 1, new Float32Array(count));
  const after = attribute(2, 1, new Float32Array(count));
  const member = attribute(3, 1, new Uint8Array(count));
  const tiles = gl.createVertexArray();
  gl.bindVertexArray(tiles);
  const corners = new Float32Array(layout.layers * layout.heads * 3);
  for (let h = 0; h < layout.layers * layout.heads; h++) corners.set([...tile(layout, h % layout.heads), Math.floor(h / layout.heads) + 1], h * 3);
  attribute(0, 3, corners, gl.STATIC_DRAW);
  const web = gl.createVertexArray();
  const webData = gl.createBuffer();
  gl.bindVertexArray(web);
  gl.bindBuffer(gl.ARRAY_BUFFER, webData);
  for (const [slot, width, offset] of [[0, 3, 0], [1, 3, 12], [2, 4, 24], [3, 1, 40]]) {
    gl.enableVertexAttribArray(slot);
    gl.vertexAttribPointer(slot, width, gl.FLOAT, false, 44, offset);
    gl.vertexAttribDivisor(slot, 1);
  }
  const patterns = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, patterns);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 1, 1, 0, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array(1));
  let tokens = 0;
  gl.clearColor(0.055, 0.06, 0.068, 1);
  const fill = (buffer: WebGLBuffer, data: Float32Array | Uint8Array) => {
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, data);
  };

  return {
    count,
    /** Cell heights and colours, −1 to 1: where they are now, and where they are going. */
    setValues(now: Float32Array, next: Float32Array) {
      fill(before, now);
      fill(after, next);
    },
    setMembers(flags: Uint8Array) {
      fill(member, flags);
    },
    setPatterns(attention: Uint8Array, size: number) {
      const { heads: H, layers: L } = layout;
      const wide = H * size;
      const data = new Uint8Array(wide * L * size);
      for (let h = 0; h < L * H; h++) {
        for (let row = 0; row < size; row++) {
          data.set(attention.subarray((h * size + row) * size, (h * size + row + 1) * size), (Math.floor(h / H) * size + row) * wide + (h % H) * size);
        }
      }
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.bindTexture(gl.TEXTURE_2D, patterns);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, wide, L * size, 0, gl.RED, gl.UNSIGNED_BYTE, data);
      tokens = size;
    },
    draw(now: Frame) {
      const [w, h] = [Math.round(now.width * now.ratio), Math.round(now.height * now.ratio)];
      if (canvas.width !== w || canvas.height !== h) [canvas.width, canvas.height] = [w, h];
      gl.viewport(0, 0, w, h);
      gl.enable(gl.DEPTH_TEST);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      for (const { program, at } of [cells, heads, lines]) {
        gl.useProgram(program);
        gl.uniformMatrix4fv(at('view'), false, now.view);
        gl.uniformMatrix4fv(at('projection'), false, now.projection);
        if (program !== lines.program) gl.uniform2fv(at('slots'), now.slots);
      }
      gl.useProgram(cells.program);
      gl.bindVertexArray(field);
      gl.uniform1f(cells.at('blend'), now.blend);
      gl.uniform1f(cells.at('grouping'), now.grouping);
      gl.uniform1f(cells.at('muted'), now.muted);
      gl.uniform1i(cells.at('selected'), now.neuron);
      gl.uniform1i(cells.at('hovered'), now.hoverNeuron);
      gl.enable(gl.CULL_FACE);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 30, count);
      gl.disable(gl.CULL_FACE);

      if (tokens) {
        gl.useProgram(heads.program);
        gl.bindVertexArray(tiles);
        gl.bindTexture(gl.TEXTURE_2D, patterns);
        gl.uniform1f(heads.at('side'), layout.attention.tile);
        gl.uniform2i(heads.at('shape'), layout.heads, tokens);
        gl.uniform1i(heads.at('selected'), now.head);
        gl.uniform1i(heads.at('hovered'), now.hoverHead);
        gl.uniform1i(heads.at('tokens'), tokens);
        gl.uniform1i(heads.at('token'), now.token);
        gl.uniform1f(heads.at('strength'), 1 - now.grouping * 0.7);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, layout.layers * layout.heads);
      }

      gl.useProgram(lines.program);
      gl.bindVertexArray(web);
      gl.uniform2f(lines.at('size'), w, h);
      for (const over of [false, true]) {
        const some = now.lines.filter((line) => !!line.over === over);
        if (!some.length) continue;
        if (over) gl.disable(gl.DEPTH_TEST);
        gl.bindBuffer(gl.ARRAY_BUFFER, webData);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(some.flatMap((line) => [...line.from, ...line.to, ...line.color, line.width * now.ratio])), gl.DYNAMIC_DRAW);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, some.length);
      }
    },
  };
}
