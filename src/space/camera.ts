export type Vec3 = [number, number, number];
export type Mat4 = Float32Array;

export interface Pose {
  /** Turn around the vertical axis. 0 looks straight at the slides from the output end. */
  yaw: number;
  pitch: number;
  distance: number;
  target: Vec3;
}

const FOV = 0.5;
const ease = (t: number) => 1 - (1 - t) ** 4;
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

export function forward({ yaw, pitch }: Pose): Vec3 {
  return [-Math.cos(yaw) * Math.cos(pitch), -Math.sin(pitch), Math.sin(yaw) * Math.cos(pitch)];
}

function axes(pose: Pose): { right: Vec3; up: Vec3; ahead: Vec3 } {
  const ahead = forward(pose);
  const right: Vec3 = [-Math.sin(pose.yaw), 0, -Math.cos(pose.yaw)];
  const up: Vec3 = [
    right[1] * ahead[2] - right[2] * ahead[1],
    right[2] * ahead[0] - right[0] * ahead[2],
    right[0] * ahead[1] - right[1] * ahead[0],
  ];
  return { right, up, ahead };
}

/** World to clip space, column by column. */
export function viewProjection(pose: Pose, aspect: number): Mat4 {
  const { right, up, ahead } = axes(pose);
  const eye = pose.target.map((value, i) => value - ahead[i] * pose.distance);
  const dot = (v: Vec3) => v[0] * eye[0] + v[1] * eye[1] + v[2] * eye[2];
  const f = 1 / Math.tan(FOV / 2);
  const near = Math.max(0.05, pose.distance * 0.02);
  const far = pose.distance + 80;
  const a = (far + near) / (far - near);
  const b = (2 * far * near) / (far - near);
  const m = new Float32Array(16);
  for (let i = 0; i < 3; i++) {
    m[i * 4] = (right[i] * f) / aspect;
    m[i * 4 + 1] = up[i] * f;
    m[i * 4 + 2] = ahead[i] * a;
    m[i * 4 + 3] = ahead[i];
  }
  m[12] = (-dot(right) * f) / aspect;
  m[13] = -dot(up) * f;
  m[14] = -dot(ahead) * a - b;
  m[15] = -dot(ahead);
  return m;
}

/** Clip-space point as [x, y, depth] in pixels, or null when behind the viewer. */
export function project(m: Mat4, x: number, y: number, z: number, width: number, height: number): Vec3 | null {
  const w = m[3] * x + m[7] * y + m[11] * z + m[15];
  if (w <= 0.01) return null;
  return [
    ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * 0.5 + 0.5) * width,
    (0.5 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / w * 0.5) * height,
    w,
  ];
}

/** Closest view from this angle in which all the points fit inside the margins. */
export function fit(yaw: number, pitch: number, points: Vec3[], width: number, height: number, margin: { x: number; y: number }): Pose {
  const pose: Pose = { yaw, pitch, distance: 200, target: [0, 0, 0] };
  const { right, up, ahead } = axes(pose);
  const f = 1 / Math.tan(FOV / 2);
  const along = (p: Vec3, v: Vec3) => p[0] * v[0] + p[1] * v[1] + p[2] * v[2];
  const wide = Math.max(0.2, 1 - (2 * margin.x) / width) * (width / height) / f;
  const high = Math.max(0.2, 1 - (2 * margin.y) / height) / f;
  // Each side is a plane through the eye; the eye sits where opposite planes meet.
  const meet = (v: Vec3, slope: number) => {
    const high_ = Math.max(...points.map((p) => along(p, v) - slope * along(p, ahead)));
    const low = Math.min(...points.map((p) => along(p, v) + slope * along(p, ahead)));
    return { centre: (high_ + low) / 2, back: (low - high_) / 2 / slope };
  };
  const across = meet(right, wide);
  const upward = meet(up, high);
  const depth = Math.min(across.back, upward.back);
  const middle = points.reduce((sum, p) => sum + along(p, ahead), 0) / points.length;
  pose.distance = middle - depth;
  pose.target = [0, 1, 2].map((i) => right[i] * across.centre + up[i] * upward.centre + ahead[i] * middle) as Vec3;
  return pose;
}

/** Orbit camera with momentum, and flights between poses. */
export class Camera {
  pose: Pose;
  home: Pose;
  private flight: { from: Pose; to: Pose; began: number; time: number } | null = null;
  private spin = { yaw: 0, pitch: 0 };
  private last = 0;
  held = false;

  constructor(pose: Pose) {
    this.pose = this.home = pose;
  }

  flyTo(to: Pose, time: number) {
    this.spin = { yaw: 0, pitch: 0 };
    const turn = to.yaw - this.pose.yaw;
    const yaw = this.pose.yaw + Math.atan2(Math.sin(turn), Math.cos(turn));
    if (time) this.flight = { from: this.pose, to: { ...to, yaw }, began: performance.now(), time };
    else { this.flight = null; this.pose = { ...to, yaw }; }
  }

  private change(next: Partial<Pose>) {
    this.flight = null;
    this.pose = { ...this.pose, ...next };
    this.pose.pitch = Math.max(-1.45, Math.min(1.45, this.pose.pitch));
    this.pose.distance = Math.max(2.5, Math.min(140, this.pose.distance));
  }

  orbit(dx: number, dy: number) {
    const step = { yaw: -dx * 0.006, pitch: dy * 0.006 };
    this.spin = { yaw: this.spin.yaw * 0.5 + step.yaw * 0.5, pitch: this.spin.pitch * 0.5 + step.pitch * 0.5 };
    this.change({ yaw: this.pose.yaw + step.yaw, pitch: this.pose.pitch + step.pitch });
  }

  /** Drags the scene so the point under the pointer stays under it. */
  pan(dx: number, dy: number, height: number) {
    const { right, up } = axes(this.pose);
    const unit = (2 * Math.tan(FOV / 2) * this.pose.distance) / height;
    this.change({ target: this.pose.target.map((value, i) => value - right[i] * dx * unit + up[i] * dy * unit) as Vec3 });
  }

  /** Zooms towards a point given in pixels from the centre of the view. */
  zoom(factor: number, x: number, y: number, height: number) {
    const before = this.pose.distance;
    this.change({ distance: before * factor });
    const kept = 1 - this.pose.distance / before;
    const { right, up } = axes(this.pose);
    const unit = (2 * Math.tan(FOV / 2) * before) / height;
    this.pose.target = this.pose.target.map((value, i) => value + (right[i] * x - up[i] * y) * unit * kept) as Vec3;
  }

  stopSpin() {
    this.spin = { yaw: 0, pitch: 0 };
  }

  /** Advances one frame. Returns whether the view is still moving. */
  tick(now: number): boolean {
    const frames = Math.min(3, (now - this.last) / 16.7);
    this.last = now;
    if (this.flight) {
      const { from, to, began, time } = this.flight;
      const t = Math.min(1, Math.max(0, now - began) / time);
      const k = ease(t);
      this.pose = {
        yaw: lerp(from.yaw, to.yaw, k), pitch: lerp(from.pitch, to.pitch, k), distance: lerp(from.distance, to.distance, k),
        target: from.target.map((value, i) => lerp(value, to.target[i], k)) as Vec3,
      };
      if (t === 1) this.flight = null;
      return true;
    }
    const speed = Math.abs(this.spin.yaw) + Math.abs(this.spin.pitch);
    if (this.held || speed < 0.0004) return false;
    this.pose = { ...this.pose, yaw: this.pose.yaw + this.spin.yaw * frames, pitch: Math.max(-1.45, Math.min(1.45, this.pose.pitch + this.spin.pitch * frames)) };
    const drag = 0.92 ** frames;
    this.spin = { yaw: this.spin.yaw * drag, pitch: this.spin.pitch * drag };
    return true;
  }
}
