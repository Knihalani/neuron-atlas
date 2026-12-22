export type Vec3 = [number, number, number];

/** Looking at `target` from `distance` away. Yaw 0 looks along −z with x to the right. */
export interface Pose { yaw: number; pitch: number; distance: number; target: Vec3 }

/** Pixels of the canvas covered by panels, so the subject is centred in what is left. */
export interface Insets { left: number; right: number; top: number; bottom: number }

export const FOCAL = 2.6;

export function axes({ yaw, pitch }: Pick<Pose, 'yaw' | 'pitch'>): { right: Vec3; up: Vec3; back: Vec3 } {
  const [cy, sy, cp, sp] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)];
  return { right: [cy, 0, -sy], up: [-sy * sp, cp, -cy * sp], back: [sy * cp, sp, cy * cp] };
}

/** World to camera space, where −z is ahead. Column by column. */
export function viewMatrix(pose: Pose): Float32Array {
  const { right, up, back } = axes(pose);
  const m = new Float32Array(16);
  [right, up, back].forEach((axis, row) => {
    axis.forEach((value, column) => { m[column * 4 + row] = value; });
    m[12 + row] = -axis.reduce((sum, value, i) => sum + value * pose.target[i], 0) - (row === 2 ? pose.distance : 0);
  });
  m[15] = 1;
  return m;
}

/** Camera to clip space. The focal length is relative to the free area's height, so panels never crop the subject. */
export function projectionMatrix(width: number, height: number, insets: Insets, distance: number): Float32Array {
  const near = distance * 0.02;
  const far = distance * 6 + 60;
  const m = new Float32Array(16);
  m[0] = (FOCAL * height) / width;
  m[5] = FOCAL;
  m[8] = -(insets.left - insets.right) / width;
  m[9] = (insets.top - insets.bottom) / height;
  m[10] = -(far + near) / (far - near);
  m[11] = -1;
  m[14] = (-2 * far * near) / (far - near);
  return m;
}

/** A point in pixels, with its depth ahead of the camera. */
export function project(view: Float32Array, projection: Float32Array, [x, y, z]: Vec3, width: number, height: number): Vec3 {
  const at = (row: number) => view[row] * x + view[row + 4] * y + view[row + 8] * z + view[row + 12];
  const depth = Math.max(1e-3, -at(2));
  return [
    ((projection[0] * at(0)) / depth - projection[8] + 1) * width / 2,
    (1 - (projection[5] * at(1)) / depth + projection[9]) * height / 2,
    depth,
  ];
}

/** The closest pose from this angle that shows every ball inside the free part of the canvas. */
export function frame(yaw: number, pitch: number, balls: Array<{ at: Vec3; radius: number }>, width: number, height: number, insets: Insets): Pose {
  const { right, up, back } = axes({ yaw, pitch });
  const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const seen = balls.map(({ at, radius }) => ({ x: dot(at, right), y: dot(at, up), z: dot(at, back), radius }));
  const freeX = Math.max(80, width - insets.left - insets.right) / height / FOCAL;
  const freeY = Math.max(80, height - insets.top - insets.bottom) / height / FOCAL;
  // Each edge of the view is a plane through the camera. The subject fits when the camera is behind the planes that touch it.
  const span = (value: 'x' | 'y', free: number) => {
    const slack = Math.hypot(1, free);
    let low = Infinity;
    let high = -Infinity;
    for (const ball of seen) {
      low = Math.min(low, ball[value] - (ball.radius * slack) - free * ball.z);
      high = Math.max(high, ball[value] + (ball.radius * slack) + free * ball.z);
    }
    return { middle: (low + high) / 2, distance: (high - low) / 2 / free };
  };
  // Distances are measured from the plane z = 0 of the camera's axes, so shift to the subject's own middle.
  const h = span('x', freeX);
  const v = span('y', freeY);
  const camera = Math.max(h.distance, v.distance);
  const z = seen.reduce((sum, ball) => sum + ball.z, 0) / seen.length;
  const target = [0, 1, 2].map((i) => right[i] * h.middle + up[i] * v.middle + back[i] * z) as Vec3;
  return { yaw, pitch, distance: Math.max(0.5, camera - z), target };
}

/** Moves a value towards its goal like a damped spring: gentle start, no overshoot. */
export class Spring {
  speed = 0;
  constructor(public value: number, public goal = value) {}
  step(dt: number, time: number): boolean {
    const omega = 2 / Math.max(1e-4, time);
    const x = omega * dt;
    const decay = 1 / (1 + x + 0.48 * x * x + 0.235 * x * x * x);
    const change = this.value - this.goal;
    const temp = (this.speed + omega * change) * dt;
    this.speed = (this.speed - omega * temp) * decay;
    this.value = this.goal + (change + temp) * decay;
    if (Math.abs(this.value - this.goal) < 1e-4 && Math.abs(this.speed) < 1e-3) {
      this.jump(this.goal);
      return false;
    }
    return true;
  }
  jump(to: number) {
    this.value = this.goal = to;
    this.speed = 0;
  }
}
