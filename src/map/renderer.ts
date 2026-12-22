import type { MapLayout } from './layout';

const VERTEX = `#version 300 es
in vec2 position;
in float side;
in vec4 color;
uniform vec2 view;
uniform float ratio;
out vec4 tint;
out float px;
void main() {
  gl_Position = vec4(position.x / view.x * 2.0 - 1.0, 1.0 - position.y / view.y * 2.0, 0.0, 1.0);
  px = side * ratio;
  gl_PointSize = px + 1.0;
  tint = color;
}`;

// A rounded square with a one-pixel soft edge, so it stays crisp at any size.
const FRAGMENT = `#version 300 es
precision highp float;
in vec4 tint;
in float px;
out vec4 result;
void main() {
  vec2 p = abs(gl_PointCoord - 0.5) * (px + 1.0);
  float corner = px * 0.24;
  vec2 q = p - vec2(px * 0.5 - corner);
  float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - corner;
  float a = clamp(0.5 - d, 0.0, 1.0) * tint.a * step(0.05, px);
  result = vec4(tint.rgb * a, a);
}`;

const STRIDE = 7; // x, y, side, r, g, b, a

const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

/** Draws every neuron as one square and glides between states. Draws nothing while idle. */
export class MapRenderer {
  private gl: WebGL2RenderingContext;
  private buffer: WebGLBuffer;
  private view: WebGLUniformLocation | null;
  private ratio: WebGLUniformLocation | null;
  private from = new Float32Array(0);
  private to = new Float32Array(0);
  private now = new Float32Array(0);
  private delay: Float32Array = new Float32Array(0);
  private began = 0;
  private duration = 0;
  private frame = 0;
  private width = 1;
  private height = 1;

  constructor(private canvas: HTMLCanvasElement) {
    const gl = canvas.getContext('webgl2', { alpha: true, antialias: false, premultipliedAlpha: true });
    if (!gl) throw new Error('This browser cannot draw the map because WebGL 2 is turned off.');
    this.gl = gl;
    const program = gl.createProgram();
    for (const [type, code] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]] as const) {
      const shader = gl.createShader(type)!;
      gl.shaderSource(shader, code);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader) ?? 'Shader error');
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    gl.useProgram(program);
    this.view = gl.getUniformLocation(program, 'view');
    this.ratio = gl.getUniformLocation(program, 'ratio');
    this.buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    ([['position', 2, 0], ['side', 1, 2], ['color', 4, 3]] as const).forEach(([name, size, offset]) => {
      const at = gl.getAttribLocation(program, name);
      gl.enableVertexAttribArray(at);
      gl.vertexAttribPointer(at, size, gl.FLOAT, false, STRIDE * 4, offset * 4);
    });
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  resize(width: number, height: number) {
    const ratio = Math.min(3, window.devicePixelRatio || 1);
    this.width = width;
    this.height = height;
    this.canvas.width = Math.round(width * ratio);
    this.canvas.height = Math.round(height * ratio);
    this.gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    this.gl.uniform2f(this.view, width, height);
    this.gl.uniform1f(this.ratio, ratio);
    this.draw();
  }

  /**
   * Moves to a new state. `delays` (0 to 1 per neuron) staggers the start, which
   * is how a new reading is seen travelling through the layers.
   */
  show(layout: MapLayout, colors: Float32Array, duration: number, delays?: Float32Array) {
    const count = layout.x.length;
    const target = new Float32Array(count * STRIDE);
    for (let n = 0; n < count; n++) {
      const o = n * STRIDE;
      target[o] = layout.x[n];
      target[o + 1] = layout.y[n];
      target[o + 2] = layout.shown[n] ? layout.size : 0;
      target.set(colors.subarray(n * 4, n * 4 + 4), o + 3);
    }
    if (this.now.length !== target.length) {
      this.now = target.slice();
      duration = 0;
    }
    this.from = this.now.slice();
    this.to = target;
    this.delay = delays ?? new Float32Array(count);
    this.duration = duration;
    this.began = performance.now();
    cancelAnimationFrame(this.frame);
    this.tick();
  }

  private tick = () => {
    const t = this.duration ? Math.min(1, (performance.now() - this.began) / this.duration) : 1;
    if (t >= 1) {
      this.now.set(this.to);
    } else {
      for (let n = 0; n < this.delay.length; n++) {
        const local = ease(Math.max(0, Math.min(1, t * 1.6 - this.delay[n] * 0.6)));
        for (let k = n * STRIDE; k < (n + 1) * STRIDE; k++) this.now[k] = this.from[k] + (this.to[k] - this.from[k]) * local;
      }
      this.frame = requestAnimationFrame(this.tick);
    }
    this.draw();
  };

  private draw() {
    const { gl } = this;
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (!this.now.length || !this.width || !this.height) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, this.now, gl.DYNAMIC_DRAW);
    gl.drawArrays(gl.POINTS, 0, this.now.length / STRIDE);
  }

  dispose() {
    cancelAnimationFrame(this.frame);
  }
}
