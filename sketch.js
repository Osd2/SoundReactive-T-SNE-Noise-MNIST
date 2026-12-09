// t-SNE 3D de MNIST + flux de Perlin, dans l'esprit d'Ouchhh
// 1) On charge N_POINTS chiffres manuscrits réels, 1 000 par défaut (MNIST, 28×28 pixels = 784 dimensions)
// 2) Un Web Worker (tsne-worker.js) calcule le t-SNE en 3D sans bloquer l'animation
// 3) Des particules suivent un flux de Perlin 3D et "respirent" : elles se dissolvent,
//    puis se cristallisent en îlots, un par chiffre
// 4) Caméra orbitale projetée à la main sur un canvas 2D : traînées, bloom, profondeur
//
// À ouvrir avec Live Server (un Web Worker ne démarre pas depuis file://).

// ---------- Réglages ----------
const ANTI_CLUMP = 25;           // blue noise : écarte les particules des zones saturées (moins de blanc brûlé)
const AUTO_ROTATE = 0.0016;      // rotation automatique de la caméra
const BLOOM = 1.0;               // intensité du halo
const BREATH_SPEED = 0.0035;     // vitesse du cycle dissolution / cristallisation
const CLUMP_LIMIT = 70;          // luminosité tolérée dans le bloom flouté (0..255 ; ~120 = blanc à l'écran)
const COHESION = 0.006;          // dispersé : attraction vers le territoire de son chiffre (couleurs séparées)
const COHESION_RADIUS = 110;     // rayon libre autour du territoire (une rivière, pas une boule)
const COHESION_SPREAD = 1.6;     // territoires écartés d'autant par rapport à la carte t-SNE
const DENSITY = Math.min(2, window.devicePixelRatio || 1);
const DIGIT_SIZE = 16;           // taille des chiffres en mode [D]
const DITHER = true;             // blue noise : tramage final, efface les paliers des dégradés sombres
const FADE = 0.07;               // longueur des traînées (petit = long)
const FADE_DISPERSED = 0.025;    // traînées quand l'essaim est dispersé (plus longues : flux visibles)
const FLOW_FORCE = 0.42;         // force du flux de Perlin
const FLOW_GRID = 32;            // mode 'curl' : résolution de la grille du flux (32³ nœuds)
const FLOW_TYPE = 'perlin';      // 'perlin' : flux de Perlin d'origine | 'curl' : flux incompressible en couches
const JITTER = 0.12;             // agitation aléatoire des particules (petit = flux plus nets)
const MAX_SPEED = 30;            // vitesse maximale d'une particule (au-delà, elle deviendrait invisible)
const N_POINTS = 1000;           // images MNIST (t-SNE exact : coût en N²)
const NOISE_SCALE = 0.0055;      // taille des tourbillons
const PARTICLES_PER_POINT = 6;   // N_POINTS × 6 = 6 000 particules
const PERPLEXITY = 30;
const PULL_MAX = 0.007;          // attraction quand c'est cristallisé
const PULL_MIN = 0.0025;         // attraction quand c'est dissous (trop faible : l'essaim dérive hors écran)
const SHELL_FLOW = 0.8;          // mode 'curl' : part du flux qui glisse sur des sphères (couches qui ne se croisent pas)
const SOUND_BLOOM = 1.2;         // son actif : halo supplémentaire sur les temps forts
const SOUND_FLOOR = 0.25;        // son actif : luminosité des particules dans le silence
const SOUND_KICK = 1;            // coups forts : le torrent s'emballe (accélération sur place)
const SOUND_PEAK_DECAY = 3;      // adaptation au volume (dB/s)
const SOUND_RANGE_DB = 30;       // dynamique : le plus fort récent = plein, 30 dB dessous = plancher
const SOUND_RELEASE = 0.15;      // extinction après un son (s) ; l'allumage est immédiat
const SOUND_SPECTRUM = true;     // chaque chiffre réagit à sa bande de fréquences ([F])
const SOUND_SPEED = 1;           // réaction instantanée de la vitesse au son (0 = aucune)
const SOUND_TURBULENCE = 1;      // phases agitées : flux plus fort, tourbillons plus serrés et rapides
const SOUND_VORTEX = 0.7;        // phases agitées : force du grand tourbillon d'ensemble
const TSNE_MIN_STEP_MS = 25;     // ralentit le t-SNE pour le voir se former (0 = au plus vite)
const TSNE_STEPS = 800;          // itérations du t-SNE
const WALL_BOUNCE = 2.85;        // vitesse gardée au rebond (> 1 : la particule repart plus vite, jusqu'à MAX_SPEED)
const WALL_MARGIN = 3;           // marge intérieure des bords (px)
const WALLS = true;              // les particules rebondissent sur les bords de l'écran ([B])
const WORLD_RADIUS = 260;        // rayon de la carte 3D (unités monde)

const MNIST_IMAGES = 'https://storage.googleapis.com/learnjs-data/model-builder/mnist_images.png';
const MNIST_LABELS = 'https://storage.googleapis.com/learnjs-data/model-builder/mnist_labels_uint8';
const MNIST_COUNT = 65000;

// Une couleur néon par chiffre (0 à 9)
const PALETTE = ['#00e5ff', '#ff2bd6', '#7c4dff', '#ff9e2c', '#c6ff3d',
                 '#2f80ff', '#ff4d6d', '#00ffa3', '#ffd23f', '#b388ff'];
const DEPTH_ALPHA = [0.12, 0.25, 0.42];  // loin, milieu, près
const DEPTH_WIDTH = [0.6, 1.0, 1.7];
const FAST_ALPHA = 0.3;                  // opacité des traits rapides (explosions)

// ---------- État ----------
let phase = 'chargement';   // chargement | préparation | tsne | fini | erreur
let statusMsg = 'Chargement de MNIST (10 Mo)…';
let progress = 0;
let mnistImg, mnistLabels;
let N = N_POINTS, labels, digitPix, atlas;
const ATLAS_COLS = 64;

let worker, Y = null, nn = null, tsneIter = 0, stepMs = 0;
let tX, tY, tZ, sX, sY, sK;                 // cibles monde, puis écran (+ facteur de profondeur)
let px, py, pz, vx, vy, vz, psx, psy, pData; // particules
let groups = [];
let viewR = 1;                              // rayon lissé de la solution t-SNE
const CAM_DIST = 800;                       // distance de départ de la caméra (zoom 1)
const cam = { yaw: 0.7, pitch: -0.3, dist: CAM_DIST };
let cosYaw, sinYaw, cosPitch, sinPitch, focal;
let layer, lctx, small, sctx, small2, s2ctx, vignette;
let breathShown = 0;
let breathT = 0, breathPaused = false, showDigits = false, walls = WALLS;
let wallPlanes = [];                        // les 4 murs, en plans 3D [nx, ny, nz, décalage]
let wallKx = 0, wallKy = 0, wallApex = 0;   // pyramide des murs (voir updateCamera)
let projX = 0, projY = 0, projCX = 0, projCY = 0; // résultat de project()
let drag = { active: false, moved: 0 };

const PALETTE_RGB = PALETTE.map(h => {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
});

function setup() {
  pixelDensity(DENSITY);
  createCanvas(windowWidth, windowHeight);
  noiseDetail(2, 0.5);
  buildBuffers();
  loadMNIST().catch(err => fail(`MNIST n'a pas pu être chargé : ${err.message}`));

  // Déposer un fichier audio sur la page : il est joué en boucle et pilote la luminosité
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('audio')) startSoundFile(file);
  });
}

function fail(msg) {
  phase = 'erreur';
  statusMsg = msg;
  console.error(msg);
}

// ---------- Calques de rendu ----------
function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.floor(w));
  c.height = Math.max(1, Math.floor(h));
  return c;
}

function buildBuffers() {
  // Calque des traînées, opaque (noir)
  layer = makeCanvas(width * DENSITY, height * DENSITY);
  lctx = layer.getContext('2d', { alpha: false });
  lctx.setTransform(DENSITY, 0, 0, DENSITY, 0, 0);
  clearLayer();

  small = makeCanvas(width / 4, height / 4);
  sctx = small.getContext('2d');
  small2 = makeCanvas(width / 8, height / 8);
  s2ctx = small2.getContext('2d', { willReadFrequently: ANTI_CLUMP > 0 }); // relu par l'anti-amas

  vignette = makeCanvas(width, height);
  const vctx = vignette.getContext('2d');
  const g = vctx.createRadialGradient(
    width / 2, height / 2, min(width, height) * 0.25,
    width / 2, height / 2, max(width, height) * 0.75
  );
  g.addColorStop(0, 'rgba(0,0,0,0)');
  g.addColorStop(1, 'rgba(0,0,0,0.6)');
  vctx.fillStyle = g;
  vctx.fillRect(0, 0, width, height);

  if (psx) psx.fill(NaN); // pas de traînée géante après un redimensionnement
}

function clearLayer() {
  lctx.globalCompositeOperation = 'source-over';
  lctx.fillStyle = '#000';
  lctx.fillRect(0, 0, width, height);
}

// Estompe les traînées. Un fondu seul ne revient jamais au noir (arrondi 8 bits :
// voile gris), donc on soustrait aussi 1 niveau : inverser, ajouter, réinverser.
function fadeLayer(fade) {
  lctx.globalCompositeOperation = 'source-over';
  lctx.fillStyle = `rgba(0,0,0,${fade})`;
  lctx.fillRect(0, 0, width, height);
  lctx.globalCompositeOperation = 'difference';
  lctx.fillStyle = '#fff';
  lctx.fillRect(0, 0, width, height);
  lctx.globalCompositeOperation = 'lighter';
  lctx.fillStyle = 'rgb(1,1,1)';
  lctx.fillRect(0, 0, width, height);
  lctx.globalCompositeOperation = 'difference';
  lctx.fillStyle = '#fff';
  lctx.fillRect(0, 0, width, height);
}

// ---------- Données MNIST ----------
// (pas "loadImage" : p5 écraserait ce nom en mode global)
function fetchImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('image introuvable'));
    img.src = url;
  });
}

async function loadMNIST() {
  const [img, buf] = await Promise.all([
    fetchImage(MNIST_IMAGES),
    fetch(MNIST_LABELS).then(r => {
      if (!r.ok) throw new Error(`étiquettes : HTTP ${r.status}`);
      return r.arrayBuffer();
    })
  ]);
  mnistImg = img;
  mnistLabels = new Uint8Array(buf);
  startProject();
}

// Tire N images consécutives au hasard dans les 65 000 et relance le t-SNE
function startProject() {
  const offset = floor(random(MNIST_COUNT - N));

  // L'image MNIST fait 784 px de large : une ligne = une image 28×28
  const c = makeCanvas(784, N);
  const cctx = c.getContext('2d', { willReadFrequently: true });
  cctx.drawImage(mnistImg, 0, offset, 784, N, 0, 0, 784, N);
  const rgba = cctx.getImageData(0, 0, 784, N).data;
  digitPix = new Uint8Array(N * 784);
  for (let k = 0; k < digitPix.length; k++) digitPix[k] = rgba[k * 4];

  // Étiquettes en "one-hot" : 10 octets par image
  labels = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    const o = (offset + i) * 10;
    for (let l = 0; l < 10; l++) if (mnistLabels[o + l] === 1) labels[i] = l;
  }

  buildAtlas();
  initParticles();

  Y = null;
  nn = null;
  tsneIter = 0;
  breathT = 0;
  progress = 0;
  phase = 'préparation';
  statusMsg = 'Préparation…';
  startWorker();
}

// Toutes les images dans une seule texture, teintées de la couleur de leur chiffre
function buildAtlas() {
  const rows = Math.ceil(N / ATLAS_COLS);
  atlas = makeCanvas(ATLAS_COLS * 28, rows * 28);
  const actx = atlas.getContext('2d');
  const im = actx.createImageData(atlas.width, atlas.height);
  for (let i = 0; i < N; i++) {
    const [r, g, b] = PALETTE_RGB[labels[i]];
    const ox = (i % ATLAS_COLS) * 28;
    const oy = Math.floor(i / ATLAS_COLS) * 28;
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        const d = ((oy + y) * atlas.width + ox + x) * 4;
        im.data[d] = r;
        im.data[d + 1] = g;
        im.data[d + 2] = b;
        im.data[d + 3] = digitPix[i * 784 + y * 28 + x];
      }
    }
  }
  actx.putImageData(im, 0, 0);
}

// ---------- Web Worker ----------
function startWorker() {
  if (worker) worker.terminate();
  try {
    worker = new Worker('tsne-worker.js');
  } catch (e) {
    fail('Le Web Worker ne démarre pas : ouvre la page avec Live Server (pas en file://).');
    return;
  }
  worker.onerror = (e) => fail(`Erreur du worker : ${e.message || 'inconnue'} — ouvre la page avec Live Server.`);
  worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === 'progress') {
      statusMsg = `Préparation : ${m.stage}`;
      progress = m.value;
    } else if (m.type === 'nn') {
      nn = m.nn;
    } else if (m.type === 'step') {
      if (!Y) breathT = 0;
      Y = m.Y;
      tsneIter = m.iter;
      stepMs = m.ms;
      phase = m.iter >= TSNE_STEPS ? 'fini' : 'tsne';
    }
  };
  const pixels = digitPix.slice();
  worker.postMessage(
    { type: 'init', pixels, N, perplexity: PERPLEXITY, steps: TSNE_STEPS, minStepMs: TSNE_MIN_STEP_MS },
    [pixels.buffer]
  );
}

// ---------- Particules ----------
function initParticles() {
  const total = N * PARTICLES_PER_POINT;
  // Mélange additif : au-delà de 12 000 particules, on baisse l'opacité des traits
  // pour garder la même luminosité (sinon tout sature en blanc)
  const alphaScale = Math.min(1, 12000 / total);
  px = new Float32Array(total); py = new Float32Array(total); pz = new Float32Array(total);
  vx = new Float32Array(total); vy = new Float32Array(total); vz = new Float32Array(total);
  psx = new Float32Array(total).fill(NaN); psy = new Float32Array(total);
  pData = new Int32Array(total);
  tX = new Float32Array(N); tY = new Float32Array(N); tZ = new Float32Array(N);
  sX = new Float32Array(N); sY = new Float32Array(N); sK = new Float32Array(N);

  // Rangées par chiffre : un tracé par couleur et par profondeur
  groups = [];
  let k = 0;
  for (let l = 0; l < 10; l++) {
    const start = k;
    for (let i = 0; i < N; i++) {
      if (labels[i] !== l) continue;
      for (let j = 0; j < PARTICLES_PER_POINT; j++) {
        pData[k] = i;
        px[k] = randomGaussian(0, WORLD_RADIUS * 0.5);
        py[k] = randomGaussian(0, WORLD_RADIUS * 0.5);
        pz[k] = randomGaussian(0, WORLD_RADIUS * 0.5);
        k++;
      }
    }
    const [r, g, b] = PALETTE_RGB[l];
    groups.push({
      start, end: k,
      styles: DEPTH_ALPHA.map(a => `rgba(${r},${g},${b},${(a * alphaScale).toFixed(3)})`),
      // traits longs (particule rapide) plus transparents, comme un flou de bougé
      fastStyles: DEPTH_ALPHA.map(a => `rgba(${r},${g},${b},${(a * alphaScale * FAST_ALPHA).toFixed(3)})`),
      dot: `rgb(${r},${g},${b})`
    });
  }

  clearLayer();
}

// ---------- Boucle ----------
function draw() {
  if (!px) {
    drawMessage();
    return;
  }

  updateSound();
  const sound = soundMode !== 'off';
  const A = sound ? soundAgitation * SOUND_TURBULENCE : 0;

  // 0 = dissous dans le flux, 1 = cristallisé sur la carte t-SNE.
  // Sans son : cycle automatique. Avec le son : calme = la carte, agité = les torrents.
  if (Y && !breathPaused && !sound) breathT += BREATH_SPEED;
  const breathTarget = !Y ? 0 : sound ? 1 - soundAgitation : 0.5 - 0.5 * Math.cos(breathT);
  breathShown += (breathTarget - breathShown) * 0.05; // transitions douces
  const breath = breathShown;
  const crystal = breath * breath;
  const pull = Y ? lerp(PULL_MIN, PULL_MAX, crystal) : 0;
  const flow = FLOW_FORCE * (1.2 - 0.8 * breath) * (sound ? 0.5 + 1.5 * A : 1);

  updateCamera();
  if (Y) updateTargets();
  drawParticles(pull, flow, A);
  composite(crystal);
  drawHud();
}

function updateCamera() {
  if (!drag.active) cam.yaw += AUTO_ROTATE;
  cosYaw = Math.cos(cam.yaw); sinYaw = Math.sin(cam.yaw);
  cosPitch = Math.cos(cam.pitch); sinPitch = Math.sin(cam.pitch);
  focal = min(width, height) * 1.3;

  // Murs = pyramide de vision d'une caméra virtuelle restée à la distance de départ
  // (CAM_DIST), qui tourne avec la vraie. Au zoom de départ, ce sont les bords de
  // l'écran ; en dézoomant, la fenêtre rétrécit à l'écran, en zoomant elle s'agrandit.
  // Repère de la caméra : x droite, y bas, z profondeur ; sommet virtuel en z = wallApex.
  wallKx = (width / 2 - WALL_MARGIN) / focal;
  wallKy = (height / 2 - WALL_MARGIN) / focal;
  wallApex = cam.dist - CAM_DIST;
  const lx = Math.hypot(1, wallKx), ly = Math.hypot(1, wallKy);
  const ox = wallKx * wallApex / lx, oy = wallKy * wallApex / ly;
  wallPlanes = [
    [1 / lx, 0, -wallKx / lx, ox], [-1 / lx, 0, -wallKx / lx, ox],
    [0, 1 / ly, -wallKy / ly, oy], [0, -1 / ly, -wallKy / ly, oy]
  ];
}

// Cibles : solution t-SNE remise à l'échelle du monde, puis projetée à l'écran
function updateTargets() {
  let s2 = 0;
  for (let k = 0; k < N * 3; k++) s2 += Y[k] * Y[k];
  const rms = Math.sqrt(s2 / N) || 1;
  viewR = lerp(viewR, rms * 1.6, 0.08);
  const s = WORLD_RADIUS / viewR;

  const W2 = width / 2, H2 = height / 2;
  for (let i = 0; i < N; i++) {
    const x = Y[i * 3] * s, y = Y[i * 3 + 1] * s, z = Y[i * 3 + 2] * s;
    tX[i] = x; tY[i] = y; tZ[i] = z;
    const x1 = x * cosYaw - z * sinYaw;
    const z1 = x * sinYaw + z * cosYaw;
    const y2 = y * cosPitch - z1 * sinPitch;
    const zc = y * sinPitch + z1 * cosPitch + cam.dist;
    if (zc < 20) { sK[i] = 0; continue; }
    const f = focal / zc;
    sX[i] = W2 + x1 * f;
    sY[i] = H2 + y2 * f;
    sK[i] = cam.dist / zc;
  }
}

// Projette un point du monde à l'écran (projX, projY) ; renvoie sa profondeur
function project(x, y, z) {
  const x1 = x * cosYaw - z * sinYaw;
  const z1 = x * sinYaw + z * cosYaw;
  const y2 = y * cosPitch - z1 * sinPitch;
  const zc = y * sinPitch + z1 * cosPitch + cam.dist;
  const f = focal / zc;
  projCX = x1; projCY = y2;
  projX = width / 2 + x1 * f;
  projY = height / 2 + y2 * f;
  return zc;
}

// Rebond de la particule k sur les murs : passage dans le repère de la
// caméra, retour sur le plan franchi, réflexion de la vitesse, retour au monde
function bounceOnWalls(k) {
  const dist = cam.dist;
  const x = px[k], y = py[k], z = pz[k];
  let z1 = x * sinYaw + z * cosYaw;
  let cx = x * cosYaw - z * sinYaw;
  let cy = y * cosPitch - z1 * sinPitch;
  let cz = y * sinPitch + z1 * cosPitch + dist;
  const u = vx[k], v = vy[k], w = vz[k];
  let w1 = u * sinYaw + w * cosYaw;
  let ux = u * cosYaw - w * sinYaw;
  let uy = v * cosPitch - w1 * sinPitch;
  let uz = v * sinPitch + w1 * cosPitch;

  for (const [nx, ny, nz, off] of wallPlanes) {
    const d = cx * nx + cy * ny + cz * nz + off; // > 0 : de l'autre côté du mur
    if (d <= 0) continue;
    cx -= (d + 0.5) * nx; cy -= (d + 0.5) * ny; cz -= (d + 0.5) * nz;
    const vn = ux * nx + uy * ny + uz * nz;     // > 0 : elle s'éloigne encore
    if (vn > 0) {
      const j = (1 + WALL_BOUNCE) * vn;
      ux -= j * nx; uy -= j * ny; uz -= j * nz;
    }
  }

  cz -= dist;
  z1 = -cy * sinPitch + cz * cosPitch;
  px[k] = cx * cosYaw + z1 * sinYaw;
  py[k] = cy * cosPitch + cz * sinPitch;
  pz[k] = -cx * sinYaw + z1 * cosYaw;
  w1 = -uy * sinPitch + uz * cosPitch;
  vx[k] = ux * cosYaw + w1 * sinYaw;
  vy[k] = uy * cosPitch + uz * sinPitch;
  vz[k] = -ux * sinYaw + w1 * cosYaw;
}

// Flux moyen de l'image précédente : on le retire pour que l'essaim tourbillonne
// sur place au lieu de dériver d'un bloc hors de l'écran
let meanFlowX = 0, meanFlowY = 0, meanFlowZ = 0;
let noiseT = 0; // temps du flux de Perlin (avance plus vite quand c'est agité)
let dispersion = 0; // 0 = sur la carte, 1 = très dispersé

// ---------- Flux incompressible (curl noise) ----------
// Trois potentiels de bruit de Perlin sur une grille 3D ; le flux est leur rotationnel :
// il ne converge ni ne diverge nulle part, donc les particules suivent des lignes de
// courant sans s'entasser ni laisser de trous. Recalculé toutes les 3 images, puis
// interpolé pour chaque particule (bien moins d'appels au bruit qu'un calcul direct).
const GRID_EXTENT = 460;          // la grille couvre [-460, 460]³ (zone des murs)
let flowGrid = null;              // vecteurs du flux, 3 par nœud
let flowX = 0, flowY = 0, flowZ = 0;
let gradGrid = null;              // gradient du premier potentiel (flux en couches)
let gradX = 0, gradY = 0, gradZ = 0;
// territoire de chaque chiffre : centre de ses points sur la carte, écarté (image précédente)
const groupCX = new Float32Array(10), groupCY = new Float32Array(10), groupCZ = new Float32Array(10);

// ---------- Anti-amas (répartition « blue noise » de la lumière) ----------
// Le blanc brûlé naît là où les traînées s'accumulent. On lit la luminosité réelle dans
// le petit calque du bloom (1/8 de l'écran, flouté, image précédente) ; là où elle dépasse
// CLUMP_LIMIT, l'excès pousse les particules, dans le plan de l'écran, vers les zones
// plus sombres. Les nuées gardent leur forme mais s'étalent au lieu de saturer.
let densGX = null, densGY = null, densW = 0, densH = 0;
let densX = 0, densY = 0;

function buildDensity() {
  const W = small2.width, H = small2.height, n = W * H;
  if (!densGX || densW !== W || densH !== H) {
    densW = W; densH = H;
    densGX = new Float32Array(n); densGY = new Float32Array(n);
  }
  const d = s2ctx.getImageData(0, 0, W, H).data;
  const ex = new Float32Array(n);
  const k = 1 / (255 - CLUMP_LIMIT);
  for (let c = 0; c < n; c++) {
    const m = Math.max(d[c * 4], d[c * 4 + 1], d[c * 4 + 2]); // un canal saturé suffit
    ex[c] = m > CLUMP_LIMIT ? (m - CLUMP_LIMIT) * k : 0;     // excès 0..1
  }
  // Flou large (boîte, 2 passes horizontales + verticales) : une zone saturée est un plateau,
  // sans pente au milieu ; flouté, il devient une colline qui pousse jusqu'en son cœur
  const tmp = new Float32Array(n), R = 5, inv = 1 / (2 * R + 1);
  for (let pass = 0; pass < 2; pass++) {
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
      let acc = 0;
      for (let q = -R; q <= R; q++) { const ii = i + q; acc += ii < 0 || ii >= W ? 0 : ex[j * W + ii]; }
      tmp[j * W + i] = acc * inv;
    }
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
      let acc = 0;
      for (let q = -R; q <= R; q++) { const jj = j + q; acc += jj < 0 || jj >= H ? 0 : tmp[jj * W + i]; }
      ex[j * W + i] = acc * inv;
    }
  }
  for (let j = 0; j < H; j++) {
    const j0 = Math.max(0, j - 1), j1 = Math.min(H - 1, j + 1);
    for (let i = 0; i < W; i++) {
      const i0 = Math.max(0, i - 1), i1 = Math.min(W - 1, i + 1);
      densGX[j * W + i] = (ex[j * W + i1] - ex[j * W + i0]) / ((i1 - i0) || 1);
      densGY[j * W + i] = (ex[j1 * W + i] - ex[j0 * W + i]) / ((j1 - j0) || 1);
    }
  }
}

// Pente de l'excès de lumière au point d'écran (x, y), interpolée
function sampleDensity(x, y) {
  densX = densY = 0;
  if (!(x === x)) return;
  const W = densW, H = densH;
  let u = x * W / width - 0.5, v = y * H / height - 0.5;
  if (u < 0) u = 0; else if (u > W - 1.001) u = W - 1.001;
  if (v < 0) v = 0; else if (v > H - 1.001) v = H - 1.001;
  const i = u | 0, j = v | 0, fu = u - i, fv = v - j, c = j * W + i;
  const w00 = (1 - fu) * (1 - fv), w10 = fu * (1 - fv), w01 = (1 - fu) * fv, w11 = fu * fv;
  densX = densGX[c] * w00 + densGX[c + 1] * w10 + densGX[c + W] * w01 + densGX[c + W + 1] * w11;
  densY = densGY[c] * w00 + densGY[c + 1] * w10 + densGY[c + W] * w01 + densGY[c + W + 1] * w11;
}

function buildFlowGrid(t, ns) {
  const G = FLOW_GRID, G3 = G * G * G;
  const cell = (2 * GRID_EXTENT) / (G - 1);
  const pot = new Float32Array(G3 * 3);
  for (let i = 0, n = 0; i < G; i++) {
    const x = (-GRID_EXTENT + i * cell) * ns;
    for (let j = 0; j < G; j++) {
      const y = (-GRID_EXTENT + j * cell) * ns;
      for (let k = 0; k < G; k++, n++) {
        const z = (-GRID_EXTENT + k * cell) * ns;
        pot[n * 3] = noise(x, y, z + t);
        pot[n * 3 + 1] = noise(x + 31.4, y + 47.2, z + t);
        pot[n * 3 + 2] = noise(x + 73.1, y + 11.9, z + t);
      }
    }
  }
  if (!flowGrid) flowGrid = new Float32Array(G3 * 3);
  if (!gradGrid) gradGrid = new Float32Array(G3 * 3);
  let gsum2 = 0;
  const idx = (i, j, k) => ((i * G + j) * G + k) * 3;
  let sum2 = 0;
  for (let i = 0; i < G; i++) {
    const i0 = Math.max(0, i - 1), i1 = Math.min(G - 1, i + 1);
    for (let j = 0; j < G; j++) {
      const j0 = Math.max(0, j - 1), j1 = Math.min(G - 1, j + 1);
      for (let k = 0; k < G; k++) {
        const k0 = Math.max(0, k - 1), k1 = Math.min(G - 1, k + 1);
        const dx = (i1 - i0) || 1, dy = (j1 - j0) || 1, dz = (k1 - k0) || 1;
        // rotationnel : (∂P3/∂y − ∂P2/∂z, ∂P1/∂z − ∂P3/∂x, ∂P2/∂x − ∂P1/∂y)
        const vx = (pot[idx(i, j1, k) + 2] - pot[idx(i, j0, k) + 2]) / dy - (pot[idx(i, j, k1) + 1] - pot[idx(i, j, k0) + 1]) / dz;
        const vy = (pot[idx(i, j, k1)] - pot[idx(i, j, k0)]) / dz - (pot[idx(i1, j, k) + 2] - pot[idx(i0, j, k) + 2]) / dx;
        const vz = (pot[idx(i1, j, k) + 1] - pot[idx(i0, j, k) + 1]) / dx - (pot[idx(i, j1, k)] - pot[idx(i, j0, k)]) / dy;
        const n = idx(i, j, k);
        flowGrid[n] = vx; flowGrid[n + 1] = vy; flowGrid[n + 2] = vz;
        sum2 += vx * vx + vy * vy + vz * vz;
        // gradient de P1 (pour le flux en couches r̂ × ∇P1)
        const gx = (pot[idx(i1, j, k)] - pot[idx(i0, j, k)]) / dx;
        const gy = (pot[idx(i, j1, k)] - pot[idx(i, j0, k)]) / dy;
        const gz = (pot[idx(i, j, k1)] - pot[idx(i, j, k0)]) / dz;
        gradGrid[n] = gx; gradGrid[n + 1] = gy; gradGrid[n + 2] = gz;
        gsum2 += gx * gx + gy * gy + gz * gz;
      }
    }
  }
  // normalisation : vitesse moyenne du flux = 1
  const inv = 1 / (Math.sqrt(sum2 / G3) || 1);
  const ginv = 1 / (Math.sqrt(gsum2 / G3) || 1);
  for (let n = 0; n < flowGrid.length; n++) { flowGrid[n] *= inv; gradGrid[n] *= ginv; }
}

// Interpolation trilinéaire du flux au point (x, y, z) → flowX, flowY, flowZ
function sampleFlow(x, y, z) {
  const G = FLOW_GRID, s = (G - 1) / (2 * GRID_EXTENT);
  let gx = (x + GRID_EXTENT) * s, gy = (y + GRID_EXTENT) * s, gz = (z + GRID_EXTENT) * s;
  gx = gx < 0 ? 0 : gx > G - 1.001 ? G - 1.001 : gx;
  gy = gy < 0 ? 0 : gy > G - 1.001 ? G - 1.001 : gy;
  gz = gz < 0 ? 0 : gz > G - 1.001 ? G - 1.001 : gz;
  const i = gx | 0, j = gy | 0, k = gz | 0;
  const u = gx - i, v = gy - j, w = gz - k;
  const GG = G * G * 3, Gs = G * 3;
  const b = (i * G + j) * G * 3 + k * 3;
  let ox = 0, oy = 0, oz = 0, qx = 0, qy = 0, qz = 0;
  for (let c = 0; c < 8; c++) {
    const di = c >> 2, dj = (c >> 1) & 1, dk = c & 1;
    const wt = (di ? u : 1 - u) * (dj ? v : 1 - v) * (dk ? w : 1 - w);
    const n = b + di * GG + dj * Gs + dk * 3;
    ox += flowGrid[n] * wt; oy += flowGrid[n + 1] * wt; oz += flowGrid[n + 2] * wt;
    qx += gradGrid[n] * wt; qy += gradGrid[n + 1] * wt; qz += gradGrid[n + 2] * wt;
  }
  flowX = ox; flowY = oy; flowZ = oz;
  gradX = qx; gradY = qy; gradZ = qz;
}

// A : agitation (0 calme, 1 agité)
function drawParticles(pull, flow, A) {
  // Traînées plus longues quand l'essaim est dispersé : les flux restent dessinés
  fadeLayer(lerp(FADE, FADE_DISPERSED, dispersion));
  lctx.globalCompositeOperation = 'lighter';

  // Le champ évolue lentement (un peu plus vite si c'est agité) : les particules ont
  // le temps de suivre les courants et tracent de longues lignes au lieu de gribouillis
  noiseT += 0.004 * (1 + A);
  const t = noiseT;
  const NS = NOISE_SCALE * (1 + 0.6 * A); // agité : tourbillons plus serrés
  if (FLOW_TYPE === 'curl' && (frameCount % 3 === 0 || !flowGrid)) buildFlowGrid(t, NS);
  let dispSum = 0, dispN = 0;
  if (ANTI_CLUMP > 0) buildDensity();
  // axes de l'écran (droite, bas) exprimés dans le monde
  const rightX = cosYaw, rightZ = -sinYaw;
  const downX = -sinPitch * sinYaw, downY = cosPitch, downZ = -sinPitch * cosYaw;
  // Cohésion : nulle sur la carte, maximale quand tout est dispersé
  const coh = COHESION * dispersion;

  // Grand tourbillon d'ensemble, d'axe lentement changeant, d'autant plus fort que c'est agité
  const vort = SOUND_VORTEX * A;
  let vax = Math.sin(t * 0.3) * 0.5, vay = Math.cos(t * 0.21), vaz = Math.cos(t * 0.3) * 0.5;
  const vl = Math.hypot(vax, vay, vaz);
  vax /= vl; vay /= vl; vaz /= vl;

  // Coup fort : le torrent s'emballe sur place, plus fort quand c'est agité
  if (soundKick > 0) {
    surge(soundKick * (0.3 + 0.7 * A) * SOUND_KICK);
    soundKick = 0;
  }
  const W2 = width / 2, H2 = height / 2;
  // Paroi douce à la taille de l'écran : au-delà, une force croissante ramène au centre
  const containR = WORLD_RADIUS * (walls ? 1.6 : 1.1);
  const contain2 = containR * containR;
  const dist = cam.dist;
  let sumX = 0, sumY = 0, sumZ = 0;
  // En dézoomant, les particules se concentrent sur moins de pixels : la luminosité
  // par pixel croît comme la distance. On compense pour ne pas saturer en blanc.
  // Le son module la luminosité groupe par groupe (un chiffre = une bande en mode spectre)
  const zoomAlpha = Math.min(1, CAM_DIST / cam.dist);

  for (let gi = 0; gi < groups.length; gi++) {
    const g = groups[gi];
    const gcx = groupCX[gi], gcy = groupCY[gi], gcz = groupCZ[gi];
    let gsx = 0, gsy = 0, gsz = 0;
    lctx.globalAlpha = zoomAlpha * (soundMode === 'off' ? 1 : groupGain[gi]);
    // Le son règle la vitesse du temps de ce groupe : pas plus long et frottement
    // ajusté, pour que seule la vitesse change (la forme de la carte reste la même)
    const ts = speedGain[gi];
    const damp = Math.pow(0.92, ts);
    const paths = [new Path2D(), new Path2D(), new Path2D()];
    const fastPaths = [new Path2D(), new Path2D(), new Path2D()];
    const dots = [new Path2D(), new Path2D(), new Path2D()];
    for (let k = g.start; k < g.end; k++) {
      let x = px[k], y = py[k], z = pz[k];
      const i = pData[k];

      let fx, fy, fz;
      if (FLOW_TYPE === 'curl') {
        // Flux incompressible (curl noise) lu dans la grille : lignes de courant nettes
        sampleFlow(x, y, z);
        // Flux en couches : r̂ × ∇P1, tangent aux sphères autour du centre et incompressible.
        const rr = Math.max(40, Math.sqrt(x * x + y * y + z * z));
        const rx = x / rr, ry = y / rr, rz = z / rr;
        const shx = ry * gradZ - rz * gradY, shy = rz * gradX - rx * gradZ, shz = rx * gradY - ry * gradX;
        fx = ((1 - SHELL_FLOW) * flowX + SHELL_FLOW * shx) * flow;
        fy = ((1 - SHELL_FLOW) * flowY + SHELL_FLOW * shy) * flow;
        fz = ((1 - SHELL_FLOW) * flowZ + SHELL_FLOW * shz) * flow;
      } else {
        // Flux de Perlin 3D : tourbillons horizontaux + dérive verticale
        const theta = noise(x * NS + 100, y * NS, z * NS + t) * TWO_PI * 2;
        const up = (noise(x * NS, y * NS + 200, z * NS - t) - 0.5) * 2;
        fx = Math.cos(theta) * flow; fy = up * flow; fz = Math.sin(theta) * flow;
      }
      gsx += tX[i]; gsy += tY[i]; gsz += tZ[i];
      if ((k & 15) === 0) { // dispersion : distance à sa cible, sur un échantillon
        const dx = x - tX[i], dy = y - tY[i], dz = z - tZ[i];
        dispSum += dx * dx + dy * dy + dz * dz; dispN++;
      }
      sumX += fx; sumY += fy; sumZ += fz;

      // Agitation : une particule ne s'arrête jamais (immobile, elle ne dessine rien)
      let ax = fx - meanFlowX + (Math.random() - 0.5) * JITTER;
      let ay = fy - meanFlowY + (Math.random() - 0.5) * JITTER;
      let az = fz - meanFlowZ + (Math.random() - 0.5) * JITTER;

      // Tourbillon : force tangente autour de l'axe (douce près de l'axe)
      if (vort > 0.01) {
        const cx = vay * z - vaz * y, cy = vaz * x - vax * z, cz = vax * y - vay * x;
        const cl = Math.hypot(cx, cy, cz) + 1e-6;
        const f = vort * Math.min(1, cl / 60) / cl;
        ax += cx * f; ay += cy * f; az += cz * f;
      }

      // Cohésion : chaque chiffre reste une nuée distincte (rivière de couleur)
      if (coh > 0) {
        // ressort qui ne tire qu'au-delà de COHESION_RADIUS : nuée large, sans point de saturation
        const ex = gcx - x, ey = gcy - y, ez = gcz - z;
        const ed = Math.sqrt(ex * ex + ey * ey + ez * ez);
        if (ed > COHESION_RADIUS) {
          const c = coh * (1 - COHESION_RADIUS / ed);
          ax += ex * c; ay += ey * c; az += ez * c;
        }
      }
      // Anti-amas : descend la pente de l'excès de densité
      if (ANTI_CLUMP > 0) {
        sampleDensity(psx[k], psy[k]);
        const ux = densX * ANTI_CLUMP, uy = densY * ANTI_CLUMP; // pente à l'écran → monde
        ax -= ux * rightX + uy * downX; ay -= uy * downY; az -= ux * rightZ + uy * downZ;
      }
      if (pull > 0) {
        ax += (tX[i] - x) * pull;
        ay += (tY[i] - y) * pull;
        az += (tZ[i] - z) * pull;
      }
      const r2 = x * x + y * y + z * z;
      if (r2 > contain2) {
        const r = Math.sqrt(r2);
        const kc = ((r - containR) / r) * 0.02;
        ax -= x * kc; ay -= y * kc; az -= z * kc;
      }

      vx[k] = (vx[k] + ax * ts) * damp;
      vy[k] = (vy[k] + ay * ts) * damp;
      vz[k] = (vz[k] + az * ts) * damp;
      const sp2 = vx[k] * vx[k] + vy[k] * vy[k] + vz[k] * vz[k];
      if (sp2 > MAX_SPEED * MAX_SPEED) {
        const c = MAX_SPEED / Math.sqrt(sp2);
        vx[k] *= c; vy[k] *= c; vz[k] *= c;
      }
      x += vx[k] * ts; y += vy[k] * ts; z += vz[k] * ts;
      px[k] = x; py[k] = y; pz[k] = z;

      // Projection perspective
      let zc = project(x, y, z);
      if (zc < 20) { psx[k] = NaN; continue; }
      let sx = projX, sy = projY;

      // Rebond sur les murs (demi-largeur de la fenêtre à cette profondeur)
      if (walls && (Math.abs(projCX) > wallKx * (zc - wallApex) ||
                    Math.abs(projCY) > wallKy * (zc - wallApex))) {
        bounceOnWalls(k);
        zc = project(px[k], py[k], pz[k]);
        if (zc < 20) { psx[k] = NaN; continue; }
        sx = projX; sy = projY;
      }

      const ox = psx[k], oy = psy[k];
      if (ox === ox) { // pas NaN
        const dx = sx - ox, dy = sy - oy;
        const d2 = dx * dx + dy * dy;
        const depth = dist / zc;
        const b = depth < 0.92 ? 0 : depth < 1.12 ? 1 : 2;
        if (d2 < 1) {
          dots[b].rect(sx - 0.6, sy - 0.6, 1.2, 1.2); // presque immobile : un point
        } else if (d2 < 40000) { // au-delà de 200 px : saut (redimensionnement…), pas de trait
          const p = d2 < 144 ? paths[b] : fastPaths[b]; // plus de 12 px : trait rapide
          p.moveTo(ox, oy);
          p.lineTo(sx, sy);
        }
      }
      psx[k] = sx; psy[k] = sy;
    }
    const cnt = g.end - g.start;
    if (cnt) { const q = COHESION_SPREAD / cnt; groupCX[gi] = gsx * q; groupCY[gi] = gsy * q; groupCZ[gi] = gsz * q; }
    for (let b = 0; b < 3; b++) {
      lctx.lineWidth = DEPTH_WIDTH[b];
      lctx.strokeStyle = g.styles[b];
      lctx.stroke(paths[b]);
      lctx.strokeStyle = g.fastStyles[b];
      lctx.stroke(fastPaths[b]);
      lctx.fillStyle = g.styles[b];
      lctx.fill(dots[b]);
    }
  }

  lctx.globalAlpha = 1;
  // 0 = particules sur la carte, 1 = très dispersées (lissé)
  if (dispN && Y) {
    const d = constrain((Math.sqrt(dispSum / dispN) / WORLD_RADIUS - 0.15) / 0.6, 0, 1);
    dispersion += (d - dispersion) * 0.05;
  }
  const n = px.length;
  meanFlowX = sumX / n; meanFlowY = sumY / n; meanFlowZ = sumZ / n;
}

function composite(crystal) {
  // Bloom : calque réduit et flouté, ajouté par-dessus
  sctx.globalCompositeOperation = 'copy';
  sctx.filter = 'blur(2px)';
  sctx.drawImage(layer, 0, 0, small.width, small.height);
  s2ctx.globalCompositeOperation = 'copy';
  s2ctx.filter = 'blur(3px)';
  s2ctx.drawImage(small, 0, 0, small2.width, small2.height);

  const ctx = drawingContext;
  ctx.save();
  ctx.globalCompositeOperation = 'source-over';
  ctx.globalAlpha = 1;
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(layer, 0, 0, width, height); // calque opaque : remplace l'image précédente

  ctx.globalCompositeOperation = 'lighter';
  const bloomBoost = soundMode === 'off' ? 1 : 0.5 + SOUND_BLOOM * Math.max(soundLevel, soundFlash);
  ctx.globalAlpha = Math.min(1, 0.8 * BLOOM * bloomBoost);
  ctx.drawImage(small, 0, 0, width, height);
  ctx.globalAlpha = Math.min(1, 0.6 * BLOOM * bloomBoost);
  ctx.drawImage(small2, 0, 0, width, height);

  if (Y) {
    const a = crystal * crystal;

    // Réseau : chaque image reliée à sa voisine la plus proche en 784 dimensions
    if (nn && a > 0.01) {
      ctx.globalAlpha = 1;
      ctx.lineWidth = 0.6;
      ctx.strokeStyle = `rgba(255,255,255,${0.12 * a})`;
      ctx.beginPath();
      for (let i = 0; i < N; i++) {
        const j = nn[i];
        if (sK[i] === 0 || sK[j] === 0) continue;
        ctx.moveTo(sX[i], sY[i]);
        ctx.lineTo(sX[j], sY[j]);
      }
      ctx.stroke();
    }

    if (showDigits) {
      // Les vraies images MNIST, à leur place sur la carte
      ctx.globalAlpha = 0.2 + 0.8 * crystal;
      for (let i = 0; i < N; i++) {
        const k = sK[i];
        if (k === 0) continue;
        const sz = DIGIT_SIZE * k;
        ctx.drawImage(atlas, (i % ATLAS_COLS) * 28, Math.floor(i / ATLAS_COLS) * 28, 28, 28,
          sX[i] - sz / 2, sY[i] - sz / 2, sz, sz);
      }
    } else if (a > 0.01) {
      ctx.globalAlpha = 0.9 * a;
      for (const g of groups) {
        ctx.fillStyle = g.dot;
        ctx.beginPath();
        for (let k = g.start; k < g.end; k += PARTICLES_PER_POINT) {
          const i = pData[k];
          const r = sK[i] * 1.1;
          if (r > 0) ctx.rect(sX[i] - r, sY[i] - r, 2 * r, 2 * r);
        }
        ctx.fill();
      }
    }
  }

  ctx.globalCompositeOperation = 'source-over';
  ctx.globalAlpha = 1;
  ctx.drawImage(vignette, 0, 0, width, height);
  if (DITHER) {
    // Tramage blue noise (0 à 2 niveaux sur 255), au pixel près : masque les paliers
    // des halos et du fondu sans grain visible
    if (!ditherPattern) ditherPattern = ctx.createPattern(makeBlueNoise(64), 'repeat');
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = 'lighter';
    ctx.fillStyle = ditherPattern;
    ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height);
    ctx.restore();
  }
  if (walls) drawWindowFrame(ctx);
  ctx.restore();

  if (Y && !drag.active) drawHover();
}

// Cadre de la fenêtre (les murs), en 3D : section avant et arrière de la pyramide,
// reliées par les arêtes. Invisible au zoom de départ (il est sur le bord de l'écran).
// Tuile de blue noise : bruit blanc dont on retire plusieurs fois les basses fréquences
// (flou périodique soustrait), puis rangé par valeur pour une répartition uniforme.
// Résultat : des valeurs voisines toujours différentes, sans amas ni trous.
let ditherPattern = null;
function makeBlueNoise(S) {
  let a = new Float32Array(S * S).map(() => Math.random());
  const b = new Float32Array(S * S);
  for (let pass = 0; pass < 4; pass++) {
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      let m = 0;
      for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++)
        m += a[((y + dy + S) % S) * S + ((x + dx + S) % S)];
      b[y * S + x] = a[y * S + x] - m / 25;
    }
    a.set(b);
  }
  const order = Array.from(a.keys()).sort((p, q) => a[p] - a[q]);
  const c = document.createElement('canvas');
  c.width = c.height = S;
  const g = c.getContext('2d');
  const img = g.createImageData(S, S);
  order.forEach((p, r) => {
    const v = Math.floor((3 * r) / order.length); // 0, 1 ou 2
    img.data[p * 4] = img.data[p * 4 + 1] = img.data[p * 4 + 2] = v;
    img.data[p * 4 + 3] = 255;
  });
  g.putImageData(img, 0, 0);
  return c;
}

function drawWindowFrame(ctx) {
  const a = Math.min(0.35, Math.abs(cam.dist - CAM_DIST) / CAM_DIST * 1.5);
  if (a < 0.01) return;
  const W2 = width / 2, H2 = height / 2;
  const rects = [];
  for (const dz of [-WORLD_RADIUS, WORLD_RADIUS]) {
    const zc = cam.dist + dz;
    if (zc < 20) continue;
    const s = focal / zc;
    rects.push([wallKx * (zc - wallApex) * s, wallKy * (zc - wallApex) * s]);
  }
  ctx.globalAlpha = 1;
  ctx.lineWidth = 1;
  ctx.strokeStyle = `rgba(255,255,255,${a})`;
  ctx.beginPath();
  for (const [hx, hy] of rects) ctx.rect(W2 - hx, H2 - hy, 2 * hx, 2 * hy);
  if (rects.length === 2) {
    const [[ax, ay], [bx, by]] = rects;
    for (const [sx, sy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
      ctx.moveTo(W2 + sx * ax, H2 + sy * ay);
      ctx.lineTo(W2 + sx * bx, H2 + sy * by);
    }
  }
  ctx.stroke();
}

// Survol : l'image MNIST la plus proche de la souris, en grand
function drawHover() {
  let best = 24 * 24, bi = -1;
  for (let i = 0; i < N; i++) {
    if (sK[i] === 0) continue;
    const dx = sX[i] - mouseX, dy = sY[i] - mouseY;
    const d2 = dx * dx + dy * dy;
    if (d2 < best) { best = d2; bi = i; }
  }
  if (bi < 0) return;

  const ctx = drawingContext;
  const size = 112;
  let bx = sX[bi] + 18, by = sY[bi] - size - 18;
  if (bx + size > width - 10) bx = sX[bi] - size - 18;
  if (by < 10) by = sY[bi] + 18;

  ctx.save();
  ctx.strokeStyle = 'rgba(255,255,255,0.8)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(sX[bi], sY[bi], 6, 0, TWO_PI);
  ctx.stroke();
  ctx.fillStyle = 'rgba(0,0,0,0.75)';
  ctx.fillRect(bx - 6, by - 6, size + 12, size + 30);
  ctx.strokeStyle = PALETTE[labels[bi]];
  ctx.strokeRect(bx - 6, by - 6, size + 12, size + 30);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(atlas, (bi % ATLAS_COLS) * 28, Math.floor(bi / ATLAS_COLS) * 28, 28, 28, bx, by, size, size);
  ctx.fillStyle = PALETTE[labels[bi]];
  ctx.font = '12px monospace';
  ctx.fillText(`chiffre ${labels[bi]}`, bx, by + size + 16);
  ctx.restore();
}

function drawHud() {
  noStroke();
  textFont('monospace');
  textSize(11);
  fill(255, 110);

  let line1;
  if (phase === 'erreur') {
    fill(255, 90, 110);
    line1 = statusMsg;
  } else if (phase === 'préparation') {
    line1 = `${statusMsg} ${nf(progress * 100, 1, 0)} %`;
    fill(255, 40);
    rect(14, height - 46, 200, 3);
    fill(255, 160);
    rect(14, height - 46, 200 * progress, 3);
    fill(255, 110);
  } else {
    line1 = `MNIST ${N} images · t-SNE 3D ${tsneIter}/${TSNE_STEPS} · ${nf(stepMs, 1, 1)} ms/itération · ${nf(frameRate(), 2, 0)} fps`;
  }
  text(line1, 14, height - 30);
  text('[glisser] tourner  [molette] zoom  [clic] explosion  [D] chiffres  ' +
       '[B] murs ' + (walls ? 'on' : 'off') + '  [M] micro  [espace] pause  [R] autre tirage  [S] capture', 14, height - 14);
  drawSoundStatus();
  drawTransport();

  // Légende des couleurs
  for (let l = 0; l < 10; l++) {
    fill(PALETTE[l]);
    text(l, width - 24 - (9 - l) * 16, height - 14);
  }
}

function drawMessage() {
  background(0);
  noStroke();
  textFont('monospace');
  textAlign(CENTER, CENTER);
  textSize(13);
  fill(phase === 'erreur' ? color(255, 90, 110) : color(255, 160));
  text(statusMsg, width / 2, height / 2);
  textAlign(LEFT, BASELINE);
}

// ---------- Son ----------
// Web Audio : la source (micro ou fichier) passe par un analyseur, sans lissage.
// - Volume : valeur efficace du signal (RMS), en décibels, mesurée à chaque image.
// - Échelle : le son le plus fort récent = 1, SOUND_RANGE_DB en dessous = 0
//   (proche de la perception, s'adapte tout seul au volume).
// - Attaques : hausse brusque de l'énergie du spectre (coups, notes) = flash.
// - Mode spectre [F] : 10 bandes de fréquences, une par chiffre (0 = basses, 9 = aigus).
// - Temps de réaction en secondes, indépendants du nombre d'images par seconde.
const SOUND_BANDS = 10;
let audioCtx = null, analyser = null;
let specDb = null, specPrev = null, timeData = null, bandBins = [];
let soundSrc = null, soundStream = null, soundEl = null;
let soundMode = 'off';      // off | micro | nom du fichier
let soundSpectrum = SOUND_SPECTRUM;
let soundLevel = 0;         // volume global 0..1 (enveloppe)
let soundFlash = 0;         // attaques 0..1 (enveloppe)
const bandLevel = new Float32Array(SOUND_BANDS);
const bandPeak = new Float32Array(SOUND_BANDS);
const groupGain = new Float32Array(SOUND_BANDS).fill(1);
const speedGain = new Float32Array(SOUND_BANDS).fill(1); // vitesse du temps par chiffre
let soundAgitation = 0;     // caractère de la musique sur quelques secondes : 0 calme, 1 agité
let onsetRate = 0, slowPeak = -100, soundKick = 0, kickCooldown = 0;
let rmsPeak = -100, fluxAvg = 0, onsetPeak = 1e-6;
let soundMsg = '';

function ensureAudio() {
  if (!audioCtx) {
    audioCtx = new AudioContext();
    analyser = audioCtx.createAnalyser();
    analyser.fftSize = 2048;              // ~23 Hz par case : basses bien séparées
    analyser.smoothingTimeConstant = 0;   // pas de retard : on lisse nous-mêmes
    specDb = new Float32Array(analyser.frequencyBinCount);
    specPrev = new Float32Array(analyser.frequencyBinCount);
    timeData = new Float32Array(analyser.fftSize);
    // bandes logarithmiques de 40 Hz à 12 kHz
    const binHz = audioCtx.sampleRate / analyser.fftSize;
    bandBins = [];
    for (let b = 0; b < SOUND_BANDS; b++) {
      const lo = 40 * Math.pow(300, b / SOUND_BANDS);
      const hi = 40 * Math.pow(300, (b + 1) / SOUND_BANDS);
      const i0 = Math.max(1, Math.floor(lo / binHz));
      bandBins.push([i0, Math.max(i0 + 1, Math.ceil(hi / binHz))]);
    }
  }
  if (audioCtx.state === 'suspended') audioCtx.resume();
}

function stopSound() {
  if (soundSrc) { soundSrc.disconnect(); soundSrc = null; }
  if (soundStream) { soundStream.getTracks().forEach(t => t.stop()); soundStream = null; }
  if (soundEl) { soundEl.pause(); URL.revokeObjectURL(soundEl.src); soundEl = null; }
  if (analyser) analyser.disconnect();
  soundMode = 'off';
  soundLevel = soundFlash = soundAgitation = onsetRate = soundKick = 0;
  bandLevel.fill(0);
  groupGain.fill(1);
  speedGain.fill(1);
  soundMsg = '';
}

// audible : le fichier doit s'entendre, le micro non (sinon effet Larsen)
function connectSound(node, mode, audible) {
  soundSrc = node;
  node.connect(analyser);
  if (audible) analyser.connect(audioCtx.destination);
  soundMode = mode;
  rmsPeak = -100;
  slowPeak = -100;
  fluxAvg = 0;
  onsetPeak = 1e-6;
  bandPeak.fill(-100);
  specPrev.fill(0);
}

async function startMic() {
  ensureAudio();
  stopSound();
  soundMsg = 'autorise le micro dans le navigateur…';
  try {
    // sans traitement de la voix : on veut la musique telle quelle
    soundStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false }
    });
  } catch (e) {
    soundMsg = 'micro refusé ou indisponible';
    return;
  }
  soundMsg = '';
  connectSound(audioCtx.createMediaStreamSource(soundStream), 'micro', false);
}

function startSoundFile(file) {
  ensureAudio();
  stopSound();
  soundEl = new Audio(URL.createObjectURL(file));
  soundEl.loop = true;
  soundEl.play().catch(() => { soundMsg = 'lecture impossible'; });
  connectSound(audioCtx.createMediaElementSource(soundEl), file.name, true);
}

// Place une valeur en dB dans la fenêtre [pic − portée, pic] ; le pic redescend
// lentement pour s'adapter quand la musique devient plus douce
function dbToLevel(db, peak, range) {
  if (db < -75) return 0; // silence
  return constrain((db - (peak - range)) / range, 0, 1);
}

// Enveloppe : monte aussitôt, redescend avec la constante de temps release (s)
function envelope(current, target, release, dt) {
  return target > current ? target : current + (target - current) * (1 - Math.exp(-dt / release));
}

// Met à jour niveaux et gains ; renvoie le gain global des particules
function updateSound() {
  if (soundMode === 'off') return 1;
  const dt = Math.min(0.1, deltaTime / 1000);
  const decay = SOUND_PEAK_DECAY * dt;

  // Volume global (RMS du signal)
  analyser.getFloatTimeDomainData(timeData);
  let sum = 0;
  for (let i = 0; i < timeData.length; i++) sum += timeData[i] * timeData[i];
  const rmsDb = 10 * Math.log10(sum / timeData.length + 1e-12);
  rmsPeak = Math.max(rmsDb, rmsPeak - decay);
  soundLevel = envelope(soundLevel, dbToLevel(rmsDb, rmsPeak, SOUND_RANGE_DB), SOUND_RELEASE, dt);

  // Spectre : énergie par bande + flux (hausses d'énergie = attaques)
  analyser.getFloatFrequencyData(specDb);
  let flux = 0;
  for (let i = 1; i < specDb.length; i++) {
    const mag = Math.pow(10, specDb[i] / 20);
    if (mag > specPrev[i]) flux += mag - specPrev[i];
    specPrev[i] = mag;
  }
  // Attaque = flux nettement au-dessus de sa moyenne récente : un son tenu ou qui
  // glisse (flux régulier) ne flashe pas, un coup de batterie oui
  const onset = Math.max(0, flux - 1.5 * fluxAvg);
  fluxAvg += (flux - fluxAvg) * (1 - Math.exp(-dt / 0.4));
  onsetPeak = Math.max(onset, onsetPeak * Math.exp(-dt / 3));
  soundFlash = envelope(soundFlash, onset / onsetPeak, SOUND_RELEASE * 0.6, dt);

  // Agitation : volume sur une référence à mémoire longue (~1 min) + densité
  // d'attaques. Monte en ~0,4 s, redescend en ~2 s : suit les phases du morceau.
  slowPeak = Math.max(rmsDb, slowPeak - 0.5 * dt);
  const slowLevel = dbToLevel(rmsDb, slowPeak, 30);
  onsetRate += (soundFlash - onsetRate) * (1 - Math.exp(-dt / 1.0));
  // Les attaques comptent le plus : une nappe tenue, même forte, reste calme
  const energy = constrain(0.35 * slowLevel + 1.3 * onsetRate, 0, 1);
  const target = constrain((energy - 0.25) / 0.5, 0, 1);
  const tau = target > soundAgitation ? 0.4 : 2.0;
  soundAgitation += (target - soundAgitation) * (1 - Math.exp(-dt / tau));

  // Coups forts : seulement les attaques nettes, au plus 2 par seconde
  kickCooldown -= dt;
  if (soundFlash > 0.9 && kickCooldown <= 0) {
    soundKick = soundFlash;
    kickCooldown = 0.5;
  }

  for (let b = 0; b < SOUND_BANDS; b++) {
    const [i0, i1] = bandBins[b];
    let p = 0;
    for (let i = i0; i < i1; i++) p += Math.pow(10, specDb[i] / 10);
    const db = 10 * Math.log10(p / (i1 - i0) + 1e-20);
    bandPeak[b] = Math.max(db, bandPeak[b] - decay);
    bandLevel[b] = envelope(bandLevel[b], dbToLevel(db, bandPeak[b], SOUND_RANGE_DB * 0.8), SOUND_RELEASE, dt);
  }

  // Gains : mode spectre = un chiffre par bande, sinon tout l'écran suit le volume
  const global = constrain(0.75 * soundLevel + 0.5 * soundFlash, 0, 1);
  for (let b = 0; b < SOUND_BANDS; b++) {
    const v = soundSpectrum ? constrain(0.85 * bandLevel[b] + 0.35 * soundFlash, 0, 1) : global;
    groupGain[b] = SOUND_FLOOR + (1 - SOUND_FLOOR) * v;
    // Vitesse : silence = 1 − 0,6·intensité, temps fort = 1 + intensité
    speedGain[b] = Math.max(0.1, 1 + SOUND_SPEED * (1.6 * v - 0.6));
  }
  return SOUND_FLOOR + (1 - SOUND_FLOOR) * global;
}

// Caractère de la musique, en indications de jeu italiennes, du plus calme au plus agité
const SOUND_MOODS = ['tranquillo', 'cantabile', 'animato', 'agitato', 'furioso'];
let soundMood = 0;

function updateSoundMood() {
  // Hystérésis : on ne change de mot qu'en dépassant nettement la frontière, sans clignoter
  const n = SOUND_MOODS.length, m = 0.04;
  while (soundMood < n - 1 && soundAgitation > (soundMood + 1) / n + m) soundMood++;
  while (soundMood > 0 && soundAgitation < soundMood / n - m) soundMood--;
}

function drawSoundStatus() {
  if (soundMode === 'off' && !soundMsg) return;
  updateSoundMood();
  const head = `son : ${soundMode} · ${soundSpectrum ? 'spectre' : 'volume'} [F] · `;
  const label = soundMsg ? `son : ${soundMsg}` : head + SOUND_MOODS[soundMood];
  fill(255, 140);
  text(label, 14, 22);
  if (soundMode === 'off') return;
  // L'égaliseur reste en place quel que soit le mot affiché
  const longest = SOUND_MOODS.reduce((a, b) => (textWidth(b) > textWidth(a) ? b : a));
  const x = 14 + textWidth(soundMsg ? label : head + longest) + 10;
  if (soundSpectrum) {
    // mini égaliseur : une barre par chiffre, dans sa couleur
    for (let b = 0; b < SOUND_BANDS; b++) {
      fill(PALETTE[b]);
      const h = 2 + 14 * bandLevel[b];
      rect(x + b * 7, 25 - h, 5, h);
    }
  } else {
    fill(255, 40);
    rect(x, 15, 80, 6);
    fill(255, 200);
    rect(x, 15, 80 * constrain(0.75 * soundLevel + 0.5 * soundFlash, 0, 1), 6);
  }
  // Jauge d'agitation : tranquillo (bleu) → furioso (rouge)
  fill(255, 40);
  rect(14, 32, 120, 3);
  fill(lerpColor(color('#2f80ff'), color('#ff4d6d'), soundAgitation));
  rect(14, 32, 120 * soundAgitation, 3);
}

// ---------- Interactions ----------
// ---------- Lecteur (fichier audio) ----------
// Sous l'état du son : lecture / pause, reculer et avancer de SEEK_STEP secondes,
// clic ou glisser sur la barre pour se placer. Clavier : [P], [←] et [→].
const SEEK_STEP = 10;  // pas des boutons et des flèches (s)
let seekDrag = false;

function transportLayout() {
  const y = 42;
  return {
    back: [14, y, 18, 16], play: [34, y, 18, 16], fwd: [54, y, 18, 16],
    bar: [82, y + 6, 240, 4], hit: [78, y, 248, 16], y
  };
}

function inRect(r, x, y) {
  return x >= r[0] && x <= r[0] + r[2] && y >= r[1] && y <= r[1] + r[3];
}

function overTransport(x, y) {
  if (!soundEl) return false;
  const L = transportLayout();
  return inRect(L.back, x, y) || inRect(L.play, x, y) || inRect(L.fwd, x, y) || inRect(L.hit, x, y);
}

function seekTo(t) {
  if (!soundEl || !isFinite(soundEl.duration)) return;
  soundEl.currentTime = constrain(t, 0, Math.max(0, soundEl.duration - 0.05));
  kickCooldown = 1; // le saut fait un pic dans le spectre : pas d'explosion pour autant
}

function seekBy(dt) {
  if (soundEl) seekTo(soundEl.currentTime + dt);
}

function seekFromMouse(x = mouseX) {
  if (!soundEl) return;
  const bar = transportLayout().bar;
  seekTo(constrain((x - bar[0]) / bar[2], 0, 1) * soundEl.duration);
}

function togglePlay() {
  if (!soundEl) return;
  if (soundEl.paused) {
    ensureAudio();
    soundEl.play().catch(() => { soundMsg = 'lecture impossible'; });
  } else {
    soundEl.pause();
  }
}

// Renvoie true si le clic était pour le lecteur
function transportPress(x, y) {
  if (!overTransport(x, y)) return false;
  const L = transportLayout();
  if (inRect(L.play, x, y)) togglePlay();
  else if (inRect(L.back, x, y)) seekBy(-SEEK_STEP);
  else if (inRect(L.fwd, x, y)) seekBy(SEEK_STEP);
  else { seekDrag = true; seekFromMouse(x); }
  return true;
}

function fmtTime(sec) {
  if (!isFinite(sec)) return '-:--';
  sec = Math.floor(sec);
  return Math.floor(sec / 60) + ':' + String(sec % 60).padStart(2, '0');
}

function drawTransport() {
  const cnv = drawingContext.canvas;
  const over = overTransport(mouseX, mouseY) || seekDrag;
  const cur = over ? 'pointer' : '';
  if (cnv.style.cursor !== cur) cnv.style.cursor = cur; // '' : curseur « main » de la page
  if (!soundEl) return;

  const L = transportLayout();
  noStroke();
  const tone = (r) => fill(255, inRect(r, mouseX, mouseY) ? 235 : 150);
  // reculer
  let [x, y] = L.back;
  tone(L.back);
  triangle(x + 9, y + 3, x + 9, y + 13, x + 2, y + 8);
  triangle(x + 16, y + 3, x + 16, y + 13, x + 9, y + 8);
  // lecture / pause
  [x, y] = L.play;
  tone(L.play);
  if (soundEl.paused) triangle(x + 5, y + 3, x + 5, y + 13, x + 14, y + 8);
  else { rect(x + 5, y + 3, 3, 10); rect(x + 10, y + 3, 3, 10); }
  // avancer
  [x, y] = L.fwd;
  tone(L.fwd);
  triangle(x + 2, y + 3, x + 2, y + 13, x + 9, y + 8);
  triangle(x + 9, y + 3, x + 9, y + 13, x + 16, y + 8);

  // barre de progression, curseur à la position de lecture
  const [bx, by, bw, bh] = L.bar;
  const d = soundEl.duration, t = soundEl.currentTime;
  const p = isFinite(d) && d > 0 ? t / d : 0;
  fill(255, 40);
  rect(bx, by, bw, bh, 2);
  fill(255, 190);
  rect(bx, by, bw * p, bh, 2);
  fill(255, inRect(L.hit, mouseX, mouseY) || seekDrag ? 255 : 210);
  circle(bx + bw * p, by + bh / 2, seekDrag ? 11 : 9);

  fill(255, 140);
  text(`${fmtTime(t)} / ${fmtTime(d)}   [P] lecture  [←] [→] ±${SEEK_STEP} s`, bx + bw + 12, L.y + 12);
}

function mousePressed() {
  // un clic sur le lecteur ne fait ni tourner la caméra ni exploser l'essaim
  if (transportPress(mouseX, mouseY)) { drag = { active: false, moved: 0 }; return; }
  drag = { active: true, moved: 0 };
}

function mouseDragged() {
  if (seekDrag) { seekFromMouse(); return; }
  if (!drag.active) return;
  const dx = mouseX - pmouseX, dy = mouseY - pmouseY;
  drag.moved += Math.abs(dx) + Math.abs(dy);
  cam.yaw += dx * 0.006;
  cam.pitch = constrain(cam.pitch + dy * 0.006, -1.4, 1.4);
}

function mouseReleased() {
  seekDrag = false;
  if (drag.active && drag.moved < 5 && px) explode();
  drag.active = false;
}

function mouseWheel(e) {
  cam.dist = constrain(cam.dist * (1 + e.delta * 0.001), 350, 2500);
  return false;
}

// Coup fort : chaque particule accélère dans sa propre direction (+ un peu de hasard).
// Le mouvement s'emballe là où il est, sans repousser l'essaim vers les bords.
function surge(f) {
  const mult = 1 + 1.5 * f;
  for (let k = 0; k < px.length; k++) {
    vx[k] = vx[k] * mult + (Math.random() - 0.5) * 2 * f;
    vy[k] = vy[k] * mult + (Math.random() - 0.5) * 2 * f;
    vz[k] = vz[k] * mult + (Math.random() - 0.5) * 2 * f;
  }
}

// Explosion depuis le centre de la carte
function explode() {
  for (let k = 0; k < px.length; k++) {
    const r = Math.sqrt(px[k] * px[k] + py[k] * py[k] + pz[k] * pz[k]) + 1;
    const f = 12 + Math.random() * 14;
    vx[k] += (px[k] / r) * f;
    vy[k] += (py[k] / r) * f;
    vz[k] += (pz[k] / r) * f;
  }
}

function keyPressed() {
  if ((key === 'r' || key === 'R') && mnistImg) startProject();
  if (key === 's' || key === 'S') saveCanvas('tsne-mnist', 'png');
  if (key === 'd' || key === 'D') showDigits = !showDigits;
  if (key === ' ') breathPaused = !breathPaused;
  if (key === 'b' || key === 'B') walls = !walls;
  if (key === 'm' || key === 'M') soundMode === 'off' ? startMic() : stopSound();
  if (key === 'f' || key === 'F') soundSpectrum = !soundSpectrum;
  if (key === 'p' || key === 'P') togglePlay();
  if (keyCode === LEFT_ARROW) seekBy(-SEEK_STEP);
  if (keyCode === RIGHT_ARROW) seekBy(SEEK_STEP);
}

function windowResized() {
  resizeCanvas(windowWidth, windowHeight);
  buildBuffers();
}
