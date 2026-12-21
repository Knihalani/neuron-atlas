export function mean(values: number[] | Float32Array): number {
  if (!values.length) return 0;
  let sum = 0;
  for (let i = 0; i < values.length; i++) sum += values[i];
  return sum / values.length;
}

export function standardDeviation(values: number[] | Float32Array, average = mean(values)): number {
  if (values.length < 2) return 1;
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    const centered = values[i] - average;
    sum += centered * centered;
  }
  return Math.sqrt(sum / (values.length - 1)) || 1;
}

export function zScoreMatrix(matrix: Float32Array, rows: number, cols: number): Float32Array {
  const out = new Float32Array(matrix.length);
  const row = new Float32Array(cols);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) row[c] = matrix[r * cols + c];
    const avg = mean(row);
    const sd = standardDeviation(row, avg);
    for (let c = 0; c < cols; c++) out[r * cols + c] = (matrix[r * cols + c] - avg) / sd;
  }
  return out;
}

export function standardizeColumns(matrix: Float32Array, rows: number, cols: number): Float32Array {
  const out = new Float32Array(matrix.length);
  for (let c = 0; c < cols; c++) {
    let sum = 0;
    for (let r = 0; r < rows; r++) sum += matrix[r * cols + c];
    const avg = sum / rows;
    let variance = 0;
    for (let r = 0; r < rows; r++) {
      const centered = matrix[r * cols + c] - avg;
      variance += centered * centered;
    }
    const sd = Math.sqrt(variance / Math.max(1, rows - 1)) || 1;
    for (let r = 0; r < rows; r++) out[r * cols + c] = (matrix[r * cols + c] - avg) / sd;
  }
  return out;
}

function seededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

export function kmeans(matrix: Float32Array, rows: number, dims: number, clusters: number, iterations = 32): { assignments: Uint16Array; centers: Float32Array; inertia: number } {
  const random = seededRandom(912931);
  const centers = new Float32Array(clusters * dims);
  const first = Math.floor(random() * rows);
  centers.set(matrix.subarray(first * dims, first * dims + dims), 0);
  const distances = new Float32Array(rows);
  distances.fill(Infinity);

  for (let center = 1; center < clusters; center++) {
    let total = 0;
    for (let r = 0; r < rows; r++) {
      let best = distances[r];
      const previous = center - 1;
      let dist = 0;
      for (let d = 0; d < dims; d++) {
        const delta = matrix[r * dims + d] - centers[previous * dims + d];
        dist += delta * delta;
      }
      if (dist < best) best = dist;
      distances[r] = best;
      total += best;
    }
    let threshold = random() * total;
    let chosen = rows - 1;
    for (let r = 0; r < rows; r++) {
      threshold -= distances[r];
      if (threshold <= 0) {
        chosen = r;
        break;
      }
    }
    centers.set(matrix.subarray(chosen * dims, chosen * dims + dims), center * dims);
  }

  const assignments = new Uint16Array(rows);
  const counts = new Uint32Array(clusters);
  for (let iteration = 0; iteration < iterations; iteration++) {
    counts.fill(0);
    const nextCenters = new Float32Array(clusters * dims);
    let changed = 0;
    for (let r = 0; r < rows; r++) {
      let bestCluster = 0;
      let bestDistance = Infinity;
      for (let c = 0; c < clusters; c++) {
        let distance = 0;
        for (let d = 0; d < dims; d++) {
          const delta = matrix[r * dims + d] - centers[c * dims + d];
          distance += delta * delta;
        }
        if (distance < bestDistance) {
          bestDistance = distance;
          bestCluster = c;
        }
      }
      if (assignments[r] !== bestCluster) changed++;
      assignments[r] = bestCluster;
      counts[bestCluster]++;
      for (let d = 0; d < dims; d++) nextCenters[bestCluster * dims + d] += matrix[r * dims + d];
    }
    for (let c = 0; c < clusters; c++) {
      if (!counts[c]) {
        const source = Math.floor(random() * rows);
        centers.set(matrix.subarray(source * dims, source * dims + dims), c * dims);
      } else {
        for (let d = 0; d < dims; d++) centers[c * dims + d] = nextCenters[c * dims + d] / counts[c];
      }
    }
    if (!changed && iteration > 2) break;
  }

  let inertia = 0;
  for (let r = 0; r < rows; r++) {
    const c = assignments[r];
    for (let d = 0; d < dims; d++) {
      const delta = matrix[r * dims + d] - centers[c * dims + d];
      inertia += delta * delta;
    }
  }
  return { assignments, centers, inertia };
}

export function jacobiEigen(covariance: Float32Array, dim: number, iterations = 80): { values: Float32Array; vectors: Float32Array } {
  const a = Float32Array.from(covariance);
  const vectors = new Float32Array(dim * dim);
  for (let i = 0; i < dim; i++) vectors[i * dim + i] = 1;

  for (let iter = 0; iter < iterations; iter++) {
    let p = 0;
    let q = 1;
    let largest = 0;
    for (let i = 0; i < dim; i++) {
      for (let j = i + 1; j < dim; j++) {
        const value = Math.abs(a[i * dim + j]);
        if (value > largest) {
          largest = value;
          p = i;
          q = j;
        }
      }
    }
    if (largest < 1e-8) break;
    const app = a[p * dim + p];
    const aqq = a[q * dim + q];
    const apq = a[p * dim + q];
    const angle = 0.5 * Math.atan2(2 * apq, aqq - app);
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    for (let k = 0; k < dim; k++) {
      const akp = a[k * dim + p];
      const akq = a[k * dim + q];
      a[k * dim + p] = c * akp - s * akq;
      a[k * dim + q] = s * akp + c * akq;
    }
    for (let k = 0; k < dim; k++) {
      const apk = a[p * dim + k];
      const aqk = a[q * dim + k];
      a[p * dim + k] = c * apk - s * aqk;
      a[q * dim + k] = s * apk + c * aqk;
    }
    for (let k = 0; k < dim; k++) {
      const vkp = vectors[k * dim + p];
      const vkq = vectors[k * dim + q];
      vectors[k * dim + p] = c * vkp - s * vkq;
      vectors[k * dim + q] = s * vkp + c * vkq;
    }
  }

  const order = [...Array(dim).keys()].sort((x, y) => a[y * dim + y] - a[x * dim + x]);
  const values = new Float32Array(dim);
  const orderedVectors = new Float32Array(dim * dim);
  for (let out = 0; out < dim; out++) {
    const source = order[out];
    values[out] = a[source * dim + source];
    for (let r = 0; r < dim; r++) orderedVectors[r * dim + out] = vectors[r * dim + source];
  }
  return { values, vectors: orderedVectors };
}

export function projectPca(matrix: Float32Array, rows: number, dims: number, outputDims = 3): Float32Array {
  const covariance = new Float32Array(dims * dims);
  for (let i = 0; i < dims; i++) {
    for (let j = i; j < dims; j++) {
      let sum = 0;
      for (let r = 0; r < rows; r++) sum += matrix[r * dims + i] * matrix[r * dims + j];
      const value = sum / Math.max(1, rows - 1);
      covariance[i * dims + j] = value;
      covariance[j * dims + i] = value;
    }
  }
  const eigen = jacobiEigen(covariance, dims);
  const out = new Float32Array(rows * outputDims);
  const scales = new Float32Array(outputDims);
  for (let component = 0; component < outputDims; component++) {
    let largest = 1e-9;
    for (let r = 0; r < rows; r++) {
      let value = 0;
      for (let d = 0; d < dims; d++) value += matrix[r * dims + d] * eigen.vectors[d * dims + component];
      out[r * outputDims + component] = value;
      largest = Math.max(largest, Math.abs(value));
    }
    scales[component] = largest;
  }
  for (let r = 0; r < rows; r++) {
    for (let component = 0; component < outputDims; component++) {
      out[r * outputDims + component] /= scales[component];
    }
  }
  return out;
}
