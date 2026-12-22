// CPU inference kernels, compiled to WebAssembly SIMD by scripts/build-kernels.sh.
// Everything works on whole batches of rows, in memory the caller lays out.
#include <wasm_simd128.h>
#define EXPORT __attribute__((visibility("default")))
typedef unsigned int u32;
typedef unsigned short u16;
typedef v128_t v;
#define ADD wasm_f32x4_add
#define SUB wasm_f32x4_sub
#define MUL wasm_f32x4_mul
#define DIV wasm_f32x4_div
#define SET wasm_f32x4_splat
#define LOAD wasm_v128_load
#define STORE wasm_v128_store

static inline float sum4(v x) {
  return wasm_f32x4_extract_lane(x, 0) + wasm_f32x4_extract_lane(x, 1) + wasm_f32x4_extract_lane(x, 2) + wasm_f32x4_extract_lane(x, 3);
}
static inline v hsum(v a, v b, v c, v d) {
  v x = ADD(wasm_i32x4_shuffle(a, b, 0, 4, 1, 5), wasm_i32x4_shuffle(a, b, 2, 6, 3, 7));
  v y = ADD(wasm_i32x4_shuffle(c, d, 0, 4, 1, 5), wasm_i32x4_shuffle(c, d, 2, 6, 3, 7));
  return ADD(wasm_i64x2_shuffle(x, y, 0, 2), wasm_i64x2_shuffle(x, y, 1, 3));
}

EXPORT void half_to_float(const u16 *in, float *out, u32 n) {
  for (u32 i = 0; i < n; i++) {
    u32 h = in[i], sign = (h & 0x8000u) << 16, body = h & 0x7fffu;
    union { u32 u; float f; } x;
    if (body >= 0x7c00u) x.u = 0x7f800000u | ((body & 0x3ffu) << 13);
    else { x.u = body << 13; x.f *= 0x1p112f; }
    x.u |= sign;
    out[i] = x.f;
  }
}
EXPORT void bfloat_to_float(const u16 *in, u32 *out, u32 n) {
  for (u32 i = 0; i < n; i++) out[i] = (u32)in[i] << 16;
}
EXPORT void transpose(const float *in, float *out, u32 rows, u32 cols) {
  for (u32 r0 = 0; r0 < rows; r0 += 32)
    for (u32 c0 = 0; c0 < cols; c0 += 32)
      for (u32 r = r0; r < r0 + 32 && r < rows; r++)
        for (u32 c = c0; c < c0 + 32 && c < cols; c++) out[c * rows + r] = in[r * cols + c];
}

// out[r][c] = a[r] . w[c] + bias[c], with each output's weights contiguous.
EXPORT void matmul(const float *a, const float *w, const float *bias, float *out, u32 rows, u32 in, u32 outs) {
  u32 in4 = in & ~3u;
  for (u32 r0 = 0; r0 < rows; r0 += 24) {
    u32 r1 = r0 + 24 < rows ? r0 + 24 : rows;
    u32 c = 0;
    for (; c + 4 <= outs; c += 4) {
      const float *w0 = w + c * in, *w1 = w0 + in, *w2 = w1 + in, *w3 = w2 + in;
      v b = bias ? LOAD(bias + c) : SET(0);
      u32 r = r0;
      for (; r + 2 <= r1; r += 2) {
        const float *x = a + r * in, *y = x + in;
        v p0 = SET(0), p1 = p0, p2 = p0, p3 = p0, q0 = p0, q1 = p0, q2 = p0, q3 = p0;
        for (u32 k = 0; k < in4; k += 4) {
          v xk = LOAD(x + k), yk = LOAD(y + k);
          v a0 = LOAD(w0 + k), a1 = LOAD(w1 + k), a2 = LOAD(w2 + k), a3 = LOAD(w3 + k);
          p0 = ADD(p0, MUL(xk, a0)); p1 = ADD(p1, MUL(xk, a1)); p2 = ADD(p2, MUL(xk, a2)); p3 = ADD(p3, MUL(xk, a3));
          q0 = ADD(q0, MUL(yk, a0)); q1 = ADD(q1, MUL(yk, a1)); q2 = ADD(q2, MUL(yk, a2)); q3 = ADD(q3, MUL(yk, a3));
        }
        v p = hsum(p0, p1, p2, p3), q = hsum(q0, q1, q2, q3);
        for (u32 k = in4; k < in; k++) {
          v col = wasm_f32x4_make(w0[k], w1[k], w2[k], w3[k]);
          p = ADD(p, MUL(SET(x[k]), col)); q = ADD(q, MUL(SET(y[k]), col));
        }
        STORE(out + r * outs + c, ADD(p, b)); STORE(out + (r + 1) * outs + c, ADD(q, b));
      }
      for (; r < r1; r++) {
        const float *x = a + r * in;
        v p = SET(0);
        for (u32 k = 0; k < in; k++) p = ADD(p, MUL(SET(x[k]), wasm_f32x4_make(w0[k], w1[k], w2[k], w3[k])));
        STORE(out + r * outs + c, ADD(p, b));
      }
    }
    for (; c < outs; c++)
      for (u32 r = r0; r < r1; r++) {
        float s = bias ? bias[c] : 0;
        for (u32 k = 0; k < in; k++) s += a[r * in + k] * w[c * in + k];
        out[r * outs + c] = s;
      }
  }
}

EXPORT void norm(const float *x, const float *weight, const float *bias, float *out, u32 rows, u32 dim, float eps, u32 rms) {
  for (u32 r = 0; r < rows; r++, x += dim, out += dim) {
    float mean = 0, square = 0;
    if (!rms) { for (u32 d = 0; d < dim; d++) mean += x[d]; mean /= dim; }
    for (u32 d = 0; d < dim; d++) square += (x[d] - mean) * (x[d] - mean);
    float scale = 1.0f / __builtin_sqrtf(square / dim + eps);
    for (u32 d = 0; d < dim; d++) out[d] = (x[d] - mean) * scale * weight[d] + (bias ? bias[d] : 0);
  }
}

EXPORT void add(float *x, const float *y, u32 n) {
  u32 i = 0;
  for (; i + 4 <= n; i += 4) STORE(x + i, ADD(LOAD(x + i), LOAD(y + i)));
  for (; i < n; i++) x[i] += y[i];
}

// Rotates one vector per row, `stride` floats apart. Tables hold cos and sin by position.
EXPORT void rotary(float *x, const u32 *start, const float *cosine, const float *sine, u32 rows, u32 stride, u32 half) {
  for (u32 r = 0; r < rows; r++, x += stride) {
    const float *c = cosine + (r - start[r]) * half, *s = sine + (r - start[r]) * half;
    for (u32 i = 0; i < half; i++) {
      float a = x[i], b = x[i + half];
      x[i] = a * c[i] - b * s[i];
      x[i + half] = b * c[i] + a * s[i];
    }
  }
}

static inline v vexp(v x) {
  x = wasm_f32x4_max(wasm_f32x4_min(x, SET(88.0f)), SET(-87.0f));
  v n = wasm_f32x4_nearest(MUL(x, SET(1.44269504088896341f)));
  v r = SUB(SUB(x, MUL(n, SET(0.693359375f))), MUL(n, SET(-2.12194440e-4f)));
  v p = SET(1.9875691500e-4f);
  p = ADD(MUL(p, r), SET(1.3981999507e-3f)); p = ADD(MUL(p, r), SET(8.3334519073e-3f));
  p = ADD(MUL(p, r), SET(4.1665795894e-2f)); p = ADD(MUL(p, r), SET(1.6666665459e-1f));
  p = ADD(MUL(p, r), SET(5.0000001201e-1f));
  p = ADD(ADD(MUL(MUL(p, r), r), r), SET(1));
  return MUL(p, wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(n), wasm_i32x4_splat(127)), 23));
}

// One query head over its own sentence. Offsets are in floats within a row of q, k, v.
EXPORT void attention(const float *qkv, const u32 *start, float *out, float *scores, u32 rows, u32 width, u32 q, u32 k, u32 val, u32 head, u32 outStride, float scale) {
  for (u32 r = 0; r < rows; r++) {
    const float *query = qkv + r * width + q;
    u32 first = start[r], n = r - first + 1;
    float high = -3e38f, total = 0;
    for (u32 j = 0; j < n; j++) {
      const float *key = qkv + (first + j) * width + k;
      v s = SET(0); u32 d = 0; float tail = 0;
      for (; d + 4 <= head; d += 4) s = ADD(s, MUL(LOAD(query + d), LOAD(key + d)));
      for (; d < head; d++) tail += query[d] * key[d];
      scores[j] = (sum4(s) + tail) * scale;
      if (scores[j] > high) high = scores[j];
    }
    for (u32 j = 0; j < n; j++) {
      scores[j] = wasm_f32x4_extract_lane(vexp(SET(scores[j] - high)), 0);
      total += scores[j];
    }
    float *o = out + r * outStride;
    for (u32 d = 0; d < head; d++) o[d] = 0;
    for (u32 j = 0; j < n; j++) {
      const float *value = qkv + (first + j) * width + val;
      float p = scores[j] / total;
      for (u32 d = 0; d < head; d++) o[d] += p * value[d];
    }
  }
}

static inline v act4(v x, u32 mode) {
  if (mode == 2) return wasm_f32x4_max(x, SET(0));
  if (mode == 3) return DIV(x, ADD(SET(1), vexp(wasm_f32x4_neg(x))));
  if (mode == 0) {  // tanh form of GELU
    v inner = MUL(SET(0.7978845608028654f), ADD(x, MUL(SET(0.044715f), MUL(x, MUL(x, x)))));
    // 0.5 * (1 + tanh(y)) is the logistic function of 2y.
    return DIV(x, ADD(SET(1), vexp(MUL(SET(-2), inner))));
  }
  v y = MUL(x, SET(0.7071067811865476f)), a = wasm_f32x4_abs(y);
  v t = DIV(SET(1), ADD(SET(1), MUL(SET(0.3275911f), a)));
  v p = ADD(MUL(SET(1.061405429f), t), SET(-1.453152027f));
  p = ADD(MUL(p, t), SET(1.421413741f)); p = ADD(MUL(p, t), SET(-0.284496736f)); p = ADD(MUL(p, t), SET(0.254829592f));
  v erf = SUB(SET(1), MUL(MUL(p, t), vexp(wasm_f32x4_neg(MUL(a, a)))));
  erf = wasm_f32x4_pmin(wasm_v128_or(erf, wasm_v128_and(y, wasm_i32x4_splat(0x80000000))), SET(1));
  return MUL(MUL(SET(0.5f), x), ADD(SET(1), erf));
}

// For gated MLPs each input row holds the gates, then the values they multiply.
EXPORT void activate(const float *in, float *out, u32 rows, u32 width, u32 mode, u32 gated) {
  for (u32 r = 0; r < rows; r++, out += width, in += width * (gated ? 2 : 1)) {
    for (u32 i = 0; i < width; i += 4) {
      v y;
      if (i + 4 <= width) {
        y = act4(LOAD(in + i), mode);
        if (gated) y = MUL(y, LOAD(in + width + i));
        STORE(out + i, y);
      } else {
        for (u32 j = i; j < width; j++) out[j] = wasm_f32x4_extract_lane(act4(SET(in[j]), mode), 0) * (gated ? in[width + j] : 1);
      }
    }
  }
}
