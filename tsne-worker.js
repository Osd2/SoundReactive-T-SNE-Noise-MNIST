// t-SNE exact en 3D, dans un Web Worker (le dessin ne saccade jamais)
//
// Reçoit : { type: 'init', pixels: Uint8Array(N*784), N, perplexity, steps, minStepMs }
// Renvoie : { type: 'progress', stage, value }    préparation (0..1)
//           { type: 'nn', nn: Int32Array }          plus proche voisin de chaque image
//           { type: 'step', iter, ms, Y: Float32Array } solution 3D (N*3) à chaque itération
//
// Recette : ACP à 40 dimensions, affinités sur les 3·perplexité plus proches
// voisins, départ sur les 3 premiers axes de l'ACP, exagération ×4 pendant
// 250 itérations, taux d'apprentissage 200, gains adaptatifs, momentum 0,5 puis 0,8.
// Une seule passe N² par itération : l'attraction n'utilise que les voisins (P creuse).
//
// Exagération ×4 et non ×12 : à ×12, la solution s'écrase sur une droite entre les
// itérations 30 et 120 (axe le plus long 30 fois le plus court, mesuré sur MNIST).
// À ×4 avec départ ACP, le nuage reste en volume (ratio ≤ 4,6), même qualité finale.

const EXAGGERATION = 4;
const EXAG_ITERS = 250;
const LEARNING_RATE = 200;
const PCA_DIMS = 40;

self.onmessage = (e) => {
  if (e.data.type === 'init') prepare(e.data);
};

function post(msg, transfer) {
  self.postMessage(msg, transfer || []);
}

function prepare({ pixels, N, perplexity, steps, minStepMs = 0 }) {
  // --- 1. Images 28×28 réduites en 14×14 (196 dimensions, 0..1), centrées ---
  const D0 = 196;
  const X0 = new Float64Array(N * D0);
  const mean = new Float64Array(D0);
  for (let n = 0; n < N; n++) {
    const src = n * 784;
    for (let r = 0; r < 14; r++) {
      for (let c = 0; c < 14; c++) {
        const a = src + r * 56 + c * 2;
        const v = (pixels[a] + pixels[a + 1] + pixels[a + 28] + pixels[a + 29]) / 1020;
        X0[n * D0 + r * 14 + c] = v;
        mean[r * 14 + c] += v / N;
      }
    }
  }
  for (let n = 0; n < N; n++) for (let k = 0; k < D0; k++) X0[n * D0 + k] -= mean[k];
  post({ type: 'progress', stage: 'ACP', value: 0.1 });

  // --- 2. ACP : 196 → 40 dimensions ---
  const D = PCA_DIMS;
  const X = pca(X0, N, D0, D);
  post({ type: 'progress', stage: 'ACP', value: 1 });

  // --- 3. K plus proches voisins (distances au carré) ---
  const K = Math.min(N - 1, Math.floor(3 * perplexity));
  const kd = new Float64Array(N * K).fill(Infinity);
  const ki = new Int32Array(N * K);

  function insert(i, j, d) {
    const base = i * K;
    if (d >= kd[base + K - 1]) return;
    let p = K - 1;
    while (p > 0 && kd[base + p - 1] > d) {
      kd[base + p] = kd[base + p - 1];
      ki[base + p] = ki[base + p - 1];
      p--;
    }
    kd[base + p] = d;
    ki[base + p] = j;
  }

  for (let i = 0; i < N; i++) {
    const oi = i * D;
    for (let j = i + 1; j < N; j++) {
      const oj = j * D;
      let d = 0;
      for (let k = 0; k < D; k++) {
        const e = X[oi + k] - X[oj + k];
        d += e * e;
      }
      insert(i, j, d);
      insert(j, i, d);
    }
    if (i % 50 === 0) post({ type: 'progress', stage: 'voisins', value: progressTri(i, N) });
  }

  const nn = new Int32Array(N);
  for (let i = 0; i < N; i++) nn[i] = ki[i * K];
  post({ type: 'nn', nn }, [nn.buffer]);

  // --- 4. Affinités : précision de chaque point par dichotomie ---
  const Pd = new Float32Array(N * N); // dense temporaire, convertie en creuse ensuite
  const Htarget = Math.log(perplexity);
  const row = new Float64Array(K);
  for (let i = 0; i < N; i++) {
    const base = i * K;
    const dmin = kd[base];
    let beta = 1, bmin = -Infinity, bmax = Infinity, sum = 0;
    for (let it = 0; it < 100; it++) {
      sum = 0;
      let dsum = 0;
      for (let k = 0; k < K; k++) {
        const dd = kd[base + k] - dmin;
        const p = Math.exp(-dd * beta);
        row[k] = p;
        sum += p;
        dsum += dd * p;
      }
      const diff = Math.log(sum) + (beta * dsum) / sum - Htarget;
      if (Math.abs(diff) < 1e-5) break;
      if (diff > 0) {
        bmin = beta;
        beta = bmax === Infinity ? beta * 2 : (beta + bmax) / 2;
      } else {
        bmax = beta;
        beta = bmin === -Infinity ? beta / 2 : (beta + bmin) / 2;
      }
    }
    // symétrisation : P_ij = (p_j|i + p_i|j) / 2N
    const norm = 1 / (sum * 2 * N);
    for (let k = 0; k < K; k++) {
      const j = ki[base + k];
      const v = row[k] * norm;
      Pd[i * N + j] += v;
      Pd[j * N + i] += v;
    }
  }
  // format creux (CSR)
  const rowStart = new Int32Array(N + 1);
  for (let i = 0; i < N; i++) {
    let c = 0;
    for (let j = 0; j < N; j++) if (Pd[i * N + j] > 0) c++;
    rowStart[i + 1] = rowStart[i] + c;
  }
  const colIdx = new Int32Array(rowStart[N]);
  const pVal = new Float64Array(rowStart[N]);
  for (let i = 0, p = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const v = Pd[i * N + j];
      if (v > 0) { colIdx[p] = j; pVal[p] = v; p++; }
    }
  }
  post({ type: 'progress', stage: 'affinités', value: 1 });

  // --- 5. Optimisation ---
  // Départ sur les 3 premiers axes de l'ACP (écart-type 1e-4 sur le premier)
  const Y = new Float64Array(N * 3);
  let sd = 0;
  for (let i = 0; i < N; i++) sd += X[i * D] * X[i * D];
  sd = Math.sqrt(sd / N) || 1;
  for (let i = 0; i < N; i++) {
    for (let d = 0; d < 3; d++) Y[i * 3 + d] = (X[i * D + d] / sd) * 1e-4;
  }
  loop({
    N, Y, steps, minStepMs, rowStart, colIdx, pVal,
    rep: new Float64Array(N * 3),
    gains: new Float64Array(N * 3).fill(1),
    ystep: new Float64Array(N * 3),
    iter: 0
  });
}

// ACP par itération de sous-espace (puissance par blocs + Gram-Schmidt)
function pca(X, N, D0, k) {
  const C = new Float64Array(D0 * D0);
  for (let n = 0; n < N; n++) {
    const o = n * D0;
    for (let a = 0; a < D0; a++) {
      const xa = X[o + a];
      if (xa === 0) continue;
      for (let b = a; b < D0; b++) C[a * D0 + b] += xa * X[o + b];
    }
  }
  for (let a = 0; a < D0; a++) for (let b = 0; b < a; b++) C[a * D0 + b] = C[b * D0 + a];

  let Q = new Float64Array(D0 * k).map(() => Math.random() - 0.5);
  const Z = new Float64Array(D0 * k);
  for (let it = 0; it < 40; it++) {
    Z.fill(0);
    for (let a = 0; a < D0; a++) {
      for (let b = 0; b < D0; b++) {
        const c = C[a * D0 + b];
        for (let m = 0; m < k; m++) Z[a * k + m] += c * Q[b * k + m];
      }
    }
    // orthonormalisation des colonnes
    for (let m = 0; m < k; m++) {
      for (let p = 0; p < m; p++) {
        let dot = 0;
        for (let a = 0; a < D0; a++) dot += Z[a * k + m] * Z[a * k + p];
        for (let a = 0; a < D0; a++) Z[a * k + m] -= dot * Z[a * k + p];
      }
      let nrm = 0;
      for (let a = 0; a < D0; a++) nrm += Z[a * k + m] * Z[a * k + m];
      nrm = Math.sqrt(nrm) || 1;
      for (let a = 0; a < D0; a++) Z[a * k + m] /= nrm;
    }
    Q.set(Z);
  }

  const out = new Float64Array(N * k);
  for (let n = 0; n < N; n++) {
    const o = n * D0;
    for (let a = 0; a < D0; a++) {
      const xa = X[o + a];
      if (xa === 0) continue;
      for (let m = 0; m < k; m++) out[n * k + m] += xa * Q[a * k + m];
    }
  }
  return out;
}

// avancement réel du calcul triangulaire (les premières lignes sont les plus longues)
function progressTri(i, N) {
  return (i * N - (i * (i + 1)) / 2) / ((N * (N - 1)) / 2);
}

// minStepMs : durée minimale d'une itération, pour voir la carte se former
function loop(s) {
  const t0 = performance.now();
  step(s);
  const ms = performance.now() - t0;
  const out = Float32Array.from(s.Y);
  post({ type: 'step', iter: s.iter, ms, Y: out }, [out.buffer]);
  if (s.iter < s.steps) setTimeout(() => loop(s), Math.max(0, s.minStepMs - ms));
}

function step(s) {
  const { N, Y, rep, gains, ystep, rowStart, colIdx, pVal } = s;
  s.iter++;
  const exag = s.iter <= EXAG_ITERS ? EXAGGERATION : 1;
  const momentum = s.iter <= EXAG_ITERS ? 0.5 : 0.8;

  // Répulsion (non normalisée) et somme Z, en une seule passe N²/2
  rep.fill(0);
  let Z = 0;
  for (let i = 0; i < N; i++) {
    const xi = Y[i * 3], yi = Y[i * 3 + 1], zi = Y[i * 3 + 2];
    let rx = 0, ry = 0, rz = 0;
    for (let j = i + 1; j < N; j++) {
      const dx = xi - Y[j * 3], dy = yi - Y[j * 3 + 1], dz = zi - Y[j * 3 + 2];
      const q = 1 / (1 + dx * dx + dy * dy + dz * dz);
      Z += q;
      const q2 = q * q;
      const fx = q2 * dx, fy = q2 * dy, fz = q2 * dz;
      rx += fx; ry += fy; rz += fz;
      rep[j * 3] -= fx; rep[j * 3 + 1] -= fy; rep[j * 3 + 2] -= fz;
    }
    rep[i * 3] += rx; rep[i * 3 + 1] += ry; rep[i * 3 + 2] += rz;
  }
  const invZ = 1 / (2 * Z);

  // Gradient = 4·(exag·attraction − répulsion/Z), puis mise à jour
  for (let i = 0; i < N; i++) {
    const xi = Y[i * 3], yi = Y[i * 3 + 1], zi = Y[i * 3 + 2];
    let ax = 0, ay = 0, az = 0;
    for (let p = rowStart[i]; p < rowStart[i + 1]; p++) {
      const j = colIdx[p];
      const dx = xi - Y[j * 3], dy = yi - Y[j * 3 + 1], dz = zi - Y[j * 3 + 2];
      const w = pVal[p] / (1 + dx * dx + dy * dy + dz * dz);
      ax += w * dx; ay += w * dy; az += w * dz;
    }
    rep[i * 3] = 4 * (exag * ax - rep[i * 3] * invZ);
    rep[i * 3 + 1] = 4 * (exag * ay - rep[i * 3 + 1] * invZ);
    rep[i * 3 + 2] = 4 * (exag * az - rep[i * 3 + 2] * invZ);
  }

  let mx = 0, my = 0, mz = 0;
  for (let k = 0; k < N * 3; k++) {
    const g = rep[k];
    const sd = ystep[k];
    let gain = (g > 0) === (sd > 0) ? gains[k] * 0.8 : gains[k] + 0.2;
    if (gain < 0.01) gain = 0.01;
    gains[k] = gain;
    const ns = momentum * sd - LEARNING_RATE * gain * g;
    ystep[k] = ns;
    Y[k] += ns;
  }
  for (let i = 0; i < N; i++) { mx += Y[i * 3]; my += Y[i * 3 + 1]; mz += Y[i * 3 + 2]; }
  mx /= N; my /= N; mz /= N;
  for (let i = 0; i < N; i++) { Y[i * 3] -= mx; Y[i * 3 + 1] -= my; Y[i * 3 + 2] -= mz; }
}
