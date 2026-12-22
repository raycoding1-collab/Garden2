// Rainlight explorer - real-time version of the path traced model.
import * as THREE from './vendor/three.module.js';
import * as G from './shaders.js';

const $ = s => document.querySelector(s);
const V3 = THREE.Vector3, D2R = Math.PI / 180;
const params = new URLSearchParams(location.search);
const phone = matchMedia('(pointer:coarse)').matches || innerWidth < 760;
const calm = matchMedia('(prefers-reduced-motion:reduce)').matches;
const Q = { scale: phone ? .8 : 1, refl: phone ? 0 : 1, lod: phone ? 2.1 : 1.15, shadow: phone ? 2048 : 4096, msaa: phone ? 2 : 4 };
if (params.get('q') === 'low') Object.assign(Q, { scale: .6, refl: 0, lod: 2.4, shadow: 2048, msaa: 0 });

// ------------------------------------------------------------------ data
async function fetchModel(man, onProgress) {      // the model arrives as a few files that form one buffer
  const out = new Uint8Array(man.bytes); let got = 0, at = 0;
  await Promise.all(man.parts.map(async (size, i) => {
    let o = at; const end = at += size;
    const url = `data/rainlight-${i}.bin`, r = await fetch(url);
    if (!r.ok) throw new Error(url + ' ' + r.status);
    const rd = r.body.getReader();
    for (;;) { const { done, value } = await rd.read(); if (done) break; out.set(value, o); o += value.length; got += value.length; onProgress(got); }
    if (o !== end) throw new Error(url + ' is incomplete');
  }));
  return out.buffer;
}
async function envPixels(url) {
  const im = new Image(); im.src = url; await im.decode();
  const c = document.createElement('canvas'); c.width = im.width; c.height = im.height;
  const x = c.getContext('2d', { willReadFrequently: true, colorSpace: 'srgb' }); x.drawImage(im, 0, 0);
  const d = x.getImageData(0, 0, c.width, c.height).data, f = new Float32Array(c.width * c.height * 4);
  for (let y = 0; y < c.height; y++) for (let i = 0; i < c.width; i++) {           // decode sqrt/24, flip to bottom-up
    const s = (y * c.width + i) * 4, t = ((c.height - 1 - y) * c.width + i) * 4;
    for (let k = 0; k < 3; k++) { const v = d[s + k] / 255; f[t + k] = v * v * 24; } f[t + 3] = 1;
  }
  return { w: c.width, h: c.height, f };
}

async function skyTexture(url, u) {
  const t = u.value = await new THREE.TextureLoader().loadAsync(url);
  t.colorSpace = THREE.NoColorSpace; t.wrapS = THREE.RepeatWrapping; t.minFilter = t.magFilter = THREE.LinearFilter; t.generateMipmaps = false;
}

const prog = (f, t) => { $('#bar i').style.width = (f * 100).toFixed(1) + '%'; if (t) $('#bar span').textContent = t; };

// ------------------------------------------------------------------ renderer
const canvas = $('#c');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance', preserveDrawingBuffer: params.has('shot') });
renderer.autoClear = false; renderer.info.autoReset = false;
renderer.outputColorSpace = THREE.LinearSRGBColorSpace;      // the final pass is already display encoded
const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(60, 1, .08, 2600);
cam.up.set(0, 0, 1);
scene.matrixWorldAutoUpdate = false;

const U = {
  uTime: { value: 0 }, uMix: { value: 0 }, uDayMax: { value: 12 }, uNightMax: { value: 12 }, uSunOn: { value: 1 }, uLod: { value: 0 }, uJit: { value: 0 },
  uCam: { value: new V3() }, uSun: { value: new V3() }, uSunCol: { value: new V3(18, 15.66, 12.6) }, uSunMat: { value: new THREE.Matrix4() },
  uShadow: { value: null }, uEnv: { value: null }, uSkyD: { value: null }, uSkyN: { value: null }, uNoise: { value: null },
  uRefl: { value: null }, uReflMat: { value: new THREE.Matrix4() }, uReflOn: { value: Q.refl },
  uImpact: { value: [[-17.9, 10.2, 1], [-16, 13.5, .4], [-22.5, 7.9, .4], [0, 0, .5]].map(a => new THREE.Vector4(a[0], a[1], a[2], 0)) }
};
const own = o => ({ ...U, ...Object.fromEntries(Object.entries(o).map(([k, v]) => [k, { value: v }])) });
const mat = (vs, fs, o = {}) => new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, uniforms: own(o.u || {}), vertexShader: vs, fragmentShader: fs, defines: { ...(o.d || {}), TAPS: phone ? 5 : 9 }, side: o.side ?? THREE.DoubleSide,
  transparent: !!o.blend, depthWrite: o.dw ?? !o.blend, blending: o.blend || THREE.NoBlending });

function noiseTexture() {            // tiling 4-channel fractal noise, value distribution centred on .5
  const n = 256, d = new Uint8Array(n * n * 4); let s = 1234567; const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
  for (let c = 0; c < 4; c++) {
    const acc = new Float32Array(n * n); let amp = 1, tot = 0;
    for (const p of c === 3 ? [128] : [8, 16, 32, 64, 128]) {
      const g = Float32Array.from({ length: p * p }, rnd), k = n / p;
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
        let fx = x / k, fy = y / k; const ix = fx | 0, iy = fy | 0; fx -= ix; fy -= iy; fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy);
        const a = g[iy * p + ix], b = g[iy * p + (ix + 1) % p], e = g[((iy + 1) % p) * p + ix], f = g[((iy + 1) % p) * p + (ix + 1) % p];
        acc[y * n + x] += amp * ((a + (b - a) * fx) * (1 - fy) + (e + (f - e) * fx) * fy);
      }
      tot += amp; amp *= .55;
    }
    for (let i = 0; i < n * n; i++) d[i * 4 + c] = Math.max(0, Math.min(255, (.5 + (acc[i] / tot - .5) * (c === 3 ? 1 : 1.7)) * 255));
  }
  const t = new THREE.DataTexture(d, n, n, THREE.RGBAFormat); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.anisotropy = 4; t.needsUpdate = true;
  return t;
}

// ------------------------------------------------------------------ geometry
const L_MAIN = 0, L_GLASS = 1, L_NOSHADOW = 2, L_WATER = 3, L_REFL = 4;
const NO_REFL = new Set(['grass', 'calathea', 'orchid', 'anthurium', 'bromeliad', 'birdnest', 'alocasia', 'fern', 'tillandsia']);     // too small to miss in rippled water
function geometry(buf, m, inst) {
  const g = new THREE.BufferGeometry(), n = m.nv, q = new Uint16Array(buf, m.pos, n * 4), uq = new Uint16Array(buf, m.uv, n * 2);
  const p = new Float32Array(n * 3), uv = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 3; k++) p[i * 3 + k] = m.lo[k] + q[i * 4 + k] / 65535 * m.ext[k];
    uv[i * 2] = m.ulo[0] + uq[i * 2] / 65535 * m.uext[0]; uv[i * 2 + 1] = m.ulo[1] + uq[i * 2 + 1] / 65535 * m.uext[1];
  }
  g.setAttribute('position', new THREE.BufferAttribute(p, 3)); g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  g.setAttribute('normal', new THREE.BufferAttribute(new Int8Array(buf, m.nor, n * 4), 4, true));
  g.setAttribute('col', new THREE.BufferAttribute(new Uint8Array(buf, m.col, n * 4), 4, true));
  if (!inst) for (const k of ['day', 'night']) g.setAttribute(k, new THREE.BufferAttribute(new Uint8Array(buf, m[k], n * 4), 4, true));
  g.setIndex(new THREE.BufferAttribute(m.idx32 ? new Uint32Array(buf, m.idx, m.ni) : new Uint16Array(buf, m.idx, m.ni), 1));
  return g;
}

const WIDE = { tree: 5.5, palm: 5, tree_fern: 3.2, banana: 2.6, bamboo: 4, vine: 1.6, heliconia: 1.5, fan_palm: 1.4, tillandsia: 1.2, person: 1 };
const groups = [];                   // instanced species
function buildPlants(buf, man) {
  const geo = {};
  for (const m of man.meshes) if (m.kind === 'plant') geo[m.name + m.variant + '_' + m.lod] = { g: geometry(buf, m, true), tris: m.ni / 3 };
  const leafD = { INST: 1, WIND: 1, FACEV: 1 }, mats = {};
  const waxy = new Set(['fan_palm', 'banana', 'monstera', 'alocasia', 'birdnest', 'calathea', 'anthurium', 'heliconia', 'bromeliad', 'lily_pad']);
  const pick = n => { const k = n === 'person' ? 'plain' : waxy.has(n) ? 'waxy' : 'leaf';
    return mats[k] ||= mat(G.VERT, G.FRAG(k === 'plain' ? G.SURF.plain : G.SURF.leaf + (k === 'waxy' ? G.SURF.leaf_waxy : '')), { d: k === 'plain' ? { INST: 1 } : leafD }); };
  for (const e of man.instances) {
    const n = e.n, p = new Uint16Array(buf, e.pos, n * 4), q = new Int16Array(buf, e.quat, n * 4);
    const M = new Float32Array(n * 16), C = new Float32Array(n * 4), t = new THREE.Matrix4(), P = new V3(), R = new THREE.Quaternion(), S = new V3();
    for (let i = 0; i < n; i++) {
      P.set(e.lo[0] + p[i * 4] / 65535 * e.ext[0], e.lo[1] + p[i * 4 + 1] / 65535 * e.ext[1], e.lo[2] + p[i * 4 + 2] / 65535 * e.ext[2]);
      const s = p[i * 4 + 3] / 65535 * e.smax; R.set(q[i * 4] / 32767, q[i * 4 + 1] / 32767, q[i * 4 + 2] / 32767, q[i * 4 + 3] / 32767).normalize(); S.setScalar(s);
      t.compose(P, R, S).toArray(M, i * 16);
      const r = (WIDE[e.name] || .7) * s, up = e.name === 'tree' ? 9.5 * s : e.name === 'palm' ? 5 * s : e.name === 'tree_fern' ? 2.6 * s : e.name === 'vine' ? -1.3 * s : r * .4;
      C.set([P.x, P.y, P.z + up, r], i * 4);
    }
    const lods = [0, 1, 2].map(l => {
      const src = geo[e.name + e.variant + '_' + l]; const g = new THREE.InstancedBufferGeometry(); g.index = src.g.index; for (const k in src.g.attributes) g.setAttribute(k, src.g.attributes[k]);
      const im = new THREE.InstancedBufferAttribute(new Float32Array(n * 16), 16), d = new THREE.InstancedBufferAttribute(new Uint8Array(n * 4), 4, true), k = new THREE.InstancedBufferAttribute(new Uint8Array(n * 4), 4, true);
      for (const a of [im, d, k]) a.setUsage(THREE.DynamicDrawUsage);
      // a mat4 attribute has to be exposed as four interleaved vec4 columns
      g.setAttribute('instanceMatrix', im); g.setAttribute('iDay', d); g.setAttribute('iNight', k); g.instanceCount = 0;
      const mesh = new THREE.Mesh(g, pick(e.name)); mesh.frustumCulled = false; mesh.matrixAutoUpdate = false; if (!NO_REFL.has(e.name)) mesh.layers.enable(L_REFL); scene.add(mesh);
      return { mesh, im, d, k, n: 0, tris: src.tris };
    });
    groups.push({ name: e.name, n, M, C, day: new Uint32Array(buf, e.day, n), night: new Uint32Array(buf, e.night, n), lods, near: Math.min(.38, Math.max(.3, Math.sqrt(lods[1].tris / 12000))), mid: Math.max(.07, Math.sqrt(lods[2].tris / 12000)) });      // about one triangle per 24 pixels
  }
}
const _f = new THREE.Frustum(), _f2 = new THREE.Frustum(), _s = new THREE.Sphere(), _m = new THREE.Matrix4();
let stats = { inst: 0, tris: 0 };
function binInstances(force) {       // per instance frustum culling + level of detail
  _f.setFromProjectionMatrix(_m.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse));
  if (Q.refl) _f2.setFromProjectionMatrix(_m.multiplyMatrices(mirror.projectionMatrix, mirror.matrixWorldInverse));
  const cx = cam.position.x, cy = cam.position.y, cz = cam.position.z, k = 1 / (Math.tan(cam.fov * D2R / 2) * Q.lod); let ni = 0, nt = 0;
  for (const g of groups) {
    for (const l of g.lods) l.n = 0;
    for (let i = 0; i < g.n; i++) {
      const o = i * 4, x = g.C[o], y = g.C[o + 1], z = g.C[o + 2], r = g.C[o + 3];
      let lv = 2;
      if (!force) {
        _s.center.set(x, y, z); _s.radius = r * 1.5;
        if (!_f.intersectsSphere(_s) && !(Q.refl && _f2.intersectsSphere(_s))) continue;
        if (g.fix) { lv = g.fix[i]; if (lv > 2) continue; } else {     // the film decides once per shot
          const c = r * k / Math.max(Math.hypot(x - cx, y - cy, z - cz) - r * .6, .3);
          if (c < .009) continue;
          lv = c > g.near ? 0 : c > g.mid ? 1 : 2;
        }
      } else if (g.name === 'tree' && Math.hypot(x, y) < 42) lv = 1;
      const l = g.lods[lv], j = l.n++;
      l.im.array.set(g.M.subarray(i * 16, i * 16 + 16), j * 16);
      l.d32 ||= new Uint32Array(l.d.array.buffer); l.k32 ||= new Uint32Array(l.k.array.buffer);
      l.d32[j] = g.day[i]; l.k32[j] = g.night[i];
    }
    for (const l of g.lods) {
      l.mesh.geometry.instanceCount = l.n; l.mesh.visible = l.n > 0; ni += l.n; nt += l.n * l.tris;
      if (l.n) for (const a of [l.im, l.d, l.k]) { a.clearUpdateRanges(); a.addUpdateRange(0, l.n * a.itemSize); a.needsUpdate = true; }
    }
  }
  stats.inst = ni; stats.tris = nt;
}

function buildStatic(buf, man) {
  const A = THREE.CustomBlending, soft = m => { m.blending = THREE.NormalBlending; m.transparent = true; m.depthWrite = false; return m; };
  const made = {};
  for (const m of man.meshes) {
    if (m.kind !== 'static') continue;
    const g = geometry(buf, m, false); let mt = made[m.name], layer = L_MAIN, order = 0;
    if (mt) ({ layer, order } = mt.userData);
    else if (m.name === 'water') { mt = soft(mat(G.VERT, G.WATER_FRAG)); mt.depthWrite = true; layer = L_WATER; order = 1; }
    else if (m.name === 'fall') { mt = soft(mat(G.VERT, G.FALL_FRAG)); layer = L_NOSHADOW; order = 3; }
    else if (m.name === 'foam') { mt = soft(mat(G.VERT, G.FOAM_FRAG)); layer = L_NOSHADOW; order = 2; }
    else if (m.name.startsWith('glass')) { mt = soft(mat(G.VERT, G.GLASS_FRAG, { u: { uTint: m.name === 'glass_rail' ? .035 : .012 } })); mt.blending = A; mt.blendSrc = THREE.OneFactor; mt.blendDst = THREE.OneMinusSrcAlphaFactor; layer = L_GLASS; order = 4; }
    else mt = mat(G.VERT, G.FRAG(G.SURF[m.name] || G.SURF.plain));
    if (m.name === 'city' || m.name === 'ground_ext') layer = L_NOSHADOW;
    made[m.name] = mt; mt.userData = { layer, order };
    const o = new THREE.Mesh(g, mt); o.layers.set(layer); if (layer === L_MAIN || layer === L_NOSHADOW) o.layers.enable(L_REFL); o.renderOrder = order; g.computeBoundingSphere(); o.matrixAutoUpdate = false; scene.add(o);
  }
  // sky
  const sky = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 24), mat(G.VERT.replace('p = modelMatrix*p;', 'p = vec4(position*2000.+uCam,1.);').replace('in vec4 day; in vec4 night;', 'const vec4 day=vec4(0.), night=vec4(0.);').replace('in vec4 col;', 'const vec4 col=vec4(1.);'), G.SKY_FRAG));
  sky.frustumCulled = false; sky.layers.set(L_NOSHADOW); sky.layers.enable(L_REFL); sky.renderOrder = -5; scene.add(sky);
  // rain chandelier
  const n = man.drops.length / 4, pr = [[0, -.075], [.045, -.062], [.062, -.025], [.045, .03], [.018, .085], [.002, .13]].map(a => new THREE.Vector2(a[0], a[1]));
  const lg = new THREE.LatheGeometry(pr, 9).rotateX(Math.PI / 2), ig = new THREE.InstancedBufferGeometry(); ig.index = lg.index; for (const k in lg.attributes) ig.setAttribute(k, lg.attributes[k]);
  const M = new Float32Array(n * 16); for (let i = 0; i < n; i++) { const [x, y, z, s] = man.drops.slice(i * 4, i * 4 + 4); M.set([s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, x, y, z, 1], i * 16); }
  ig.setAttribute('instanceMatrix', new THREE.InstancedBufferAttribute(M, 16)); ig.instanceCount = n;
  const fake = s => s.replace('in vec4 col;', 'const vec4 col=vec4(1.);').replace('in vec4 iDay; in vec4 iNight;', 'const vec4 iDay=vec4(.4), iNight=vec4(.4);');
  const drops = new THREE.Mesh(ig, mat(fake(G.VERT), G.DROP_FRAG, { d: { INST: 1 } })); drops.frustumCulled = false; drops.layers.set(L_GLASS); scene.add(drops);
  // mist at the foot of the falls
  const pts = [], sd = [], spots = [[-17.9, 10.2, -.2, 34], [-21.4, 12.3, 8.5, 22], [-16, 13.5, -.2, 9], [-22.5, 7.9, -.2, 9]];
  let sr = 7; const rnd = () => (sr = (sr * 16807) % 2147483647) / 2147483647;      // the same mist every time
  for (let i = 0; i < 9; i++) rnd();
  for (const [x, y, z, k] of spots) for (let i = 0; i < k; i++) { const a = rnd() * 6.28, r = rnd() * 2.6; pts.push(x + Math.cos(a) * r, y + Math.sin(a) * r, z); sd.push(rnd(), rnd(), rnd(), .6 + rnd()); }
  const pg = new THREE.InstancedBufferGeometry(); pg.setAttribute('corner', new THREE.Float32BufferAttribute([-.5, -.5, .5, -.5, .5, .5, -.5, .5], 2)); pg.setIndex([0, 1, 2, 0, 2, 3]); pg.instanceCount = pts.length / 3;
  pg.setAttribute('spot', new THREE.InstancedBufferAttribute(new Float32Array(pts), 3)); pg.setAttribute('seed', new THREE.InstancedBufferAttribute(new Float32Array(sd), 4));
  // a layer of its own (rgb = added light, a = how much of the scene is left), drawn once the scene's depth is known
  const mm = mat(G.MIST_VERT, G.MIST_FRAG); mm.uniforms.uDepth = pShaft.u.uDepth; Object.assign(mm, { transparent: true, depthTest: false, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.SrcAlphaFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor });
  const mist = new THREE.Mesh(pg, mm); mist.frustumCulled = false; misty.add(mist);
}

// ------------------------------------------------------------------ passes
const fsCam = new THREE.Camera(), tri = new THREE.BufferGeometry(); tri.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
const pass = (fs, u) => { const m = new THREE.Mesh(tri, new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: G.FSQ, fragmentShader: fs, uniforms: u, depthTest: false, depthWrite: false, blending: THREE.NoBlending })); m.frustumCulled = false; const s = new THREE.Scene(); s.add(m); return { s, u }; };
const draw = (p, t) => { renderer.setRenderTarget(t); renderer.render(p.s, fsCam); };
const HF = { type: THREE.HalfFloatType, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: false, depthBuffer: false };
let rtS, rtV, rtR, rtM, chain = [], ups = [], W = 0, H = 0;
const mirror = new THREE.PerspectiveCamera();
const pShaft = pass(G.SHAFT_FRAG, { ...U, uDepth: { value: null }, uInvVP: { value: new THREE.Matrix4() }, uBlob: { value: [[-18, 10.4, .8, 3.8], [-21.4, 12.4, 9.4, 2.5], [-22.3, 8, 1, 2.6], [-16, 13.6, 1, 2.6], [0, 0, .6, 3]].map(a => new THREE.Vector4(...a)) } });
const misty = new THREE.Scene();
const pDown = pass(G.DOWN_FRAG, { t: { value: null }, px: { value: new THREE.Vector2() }, thr: { value: 0 } });
const pUp = pass(G.UP_FRAG, { t: { value: null }, b: { value: null }, px: { value: new THREE.Vector2() } });
const pFinal = pass(G.FINAL_FRAG, { uScene: { value: null }, uShaft: { value: null }, uMist: { value: null }, uBloom: { value: null }, uExp: { value: 1 }, uMix: U.uMix, uTime: U.uTime, uRes: { value: new THREE.Vector2() } });

function resize() {
  const w = innerWidth, h = innerHeight, pr = Math.min(devicePixelRatio || 1, phone ? 1.6 : 2) * Q.scale;
  renderer.setPixelRatio(1); renderer.setSize(Math.round(w * pr), Math.round(h * pr), false); W = Math.round(w * pr); H = Math.round(h * pr);
  for (const r of [rtS, rtV, rtR, rtM, ...chain, ...ups]) r?.dispose();
  rtS = new THREE.WebGLRenderTarget(W, H, { ...HF, depthBuffer: true, samples: Q.msaa }); rtS.depthTexture = new THREE.DepthTexture(W, H, THREE.UnsignedIntType);
  rtM = new THREE.WebGLRenderTarget(W, H, HF); rtV = new THREE.WebGLRenderTarget(W >> 1, H >> 1, HF); rtR = new THREE.WebGLRenderTarget(W >> 1, H >> 1, { ...HF, depthBuffer: true });
  chain = []; ups = []; for (let i = 0; i < 6; i++) { const a = Math.max(W >> (i + 1), 2), b = Math.max(H >> (i + 1), 2); chain.push(new THREE.WebGLRenderTarget(a, b, HF)); ups.push(new THREE.WebGLRenderTarget(a, b, HF)); }
  cam.aspect = w / h; applyLens();
  pFinal.u.uRes.value.set(W, H); dirty = true;
}
function applyLens() {
  const hf = 2 * Math.atan(18 / nav.lens), v = 2 * Math.atan(Math.tan(hf / 2) / Math.max(cam.aspect, 1.2));
  cam.fov = Math.max(38, Math.min(cam.aspect < 1 ? 84 : 78, v / D2R)); cam.updateProjectionMatrix();
}
function bakeShadow(sun) {
  const o = new THREE.OrthographicCamera(-46, 46, 46, -46, 1, 260), c = new V3(-4, 0, 16); o.up.set(0, 0, 1); o.position.copy(c).addScaledVector(sun, 120); o.lookAt(c); o.updateMatrixWorld(); o.updateProjectionMatrix();
  U.uSunMat.value.multiplyMatrices(o.projectionMatrix, o.matrixWorldInverse);
  const rt = new THREE.WebGLRenderTarget(Q.shadow, Q.shadow, { depthBuffer: true, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter }); rt.depthTexture = new THREE.DepthTexture(Q.shadow, Q.shadow, THREE.UnsignedIntType);
  binInstances(true); const keep = new Map(), vs = G.VERT;
  const sm = { s: mat(vs, G.SHADOW_FRAG, { d: { SUNPASS: 1 } }), i: mat(vs, G.SHADOW_FRAG, { d: { SUNPASS: 1, INST: 1 } }) };
  for (const m of Object.values(sm)) m.blending = THREE.NoBlending;
  scene.traverse(x => { if (x.isMesh && x.layers.isEnabled(L_MAIN)) { keep.set(x, x.material); x.material = x.geometry.getAttribute('instanceMatrix') ? sm.i : sm.s; } });
  const dummy = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1); dummy.needsUpdate = true; U.uShadow.value = dummy;
  o.layers.set(L_MAIN); renderer.setRenderTarget(rt); renderer.setClearColor(0, 1); renderer.clear(); renderer.render(scene, o);
  for (const [x, m] of keep) x.material = m; U.uShadow.value = rt.depthTexture;
}
let envA, envB, envTex, envAt = -1;
function blendEnv(k) {
  if (Math.abs(k - envAt) < .02 && !(k === 0 || k === 1) || k === envAt) return; envAt = k;
  const d = envTex.image.data; for (let i = 0; i < d.length; i++) d[i] = THREE.DataUtils.toHalfFloat(envA.f[i] * (1 - k) + envB.f[i] * k); envTex.needsUpdate = true;
}

// ------------------------------------------------------------------ navigation
const nav = { pos: new V3(-7, -26.6, 4.6), yaw: Math.PI / 2, pitch: .2, vel: new V3(), lens: 17, fly: null, tour: false, keys: {}, dv: [0, 0], idle: 0 };
const look = (a, b) => { const d = new V3().subVectors(b, a); return [Math.atan2(d.y, d.x), Math.atan2(d.z, Math.hypot(d.x, d.y))]; };
const dirOf = (y, p, o = new V3()) => o.set(Math.cos(p) * Math.cos(y), Math.cos(p) * Math.sin(y), Math.sin(p));
const ease = t => t * t * t * (t * (t * 6 - 15) + 10);
let dirty = true, VIEWS = [];
function flyTo(v, dur = 3.2) {
  const [y, p] = look(new V3(...v.loc), new V3(...v.tgt)); let dy = (y - nav.yaw) % (2 * Math.PI); if (dy > Math.PI) dy -= 2 * Math.PI; if (dy < -Math.PI) dy += 2 * Math.PI;
  const d = nav.pos.distanceTo(new V3(...v.loc));
  nav.fly = { t: 0, dur: calm ? .01 : Math.min(dur + d * .035, 6), a: nav.pos.clone(), b: new V3(...v.loc), y0: nav.yaw, y1: nav.yaw + dy, p0: nav.pitch, p1: p, l0: nav.lens, l1: v.lens, lift: d > 14 && !v.out ? Math.min(d * .10, 4) : 0 }; nav.vel.set(0, 0, 0);
  document.querySelectorAll('#views button').forEach(b => b.setAttribute('aria-current', b.dataset.id === v.id));
}
function bounds(p) {                 // keep walkers inside the hall, or outside it, never in the wall
  const r = Math.hypot(p.x, p.y), a = Math.atan2(p.y, p.x), R = 33 * (1 + .16 * Math.cos(a - 195 * D2R) + .09 * Math.cos(2 * a) + .025 * Math.cos(3 * a + .8));
  if (r < R + 2) { const m = R - 1.1; if (r > m) { p.x *= m / r; p.y *= m / r; } p.z = Math.max(1.0, Math.min(30.5, p.z)); } else { if (r > 130) { p.x *= 130 / r; p.y *= 130 / r; } p.z = Math.max(1.0, Math.min(60, p.z)); }
}
function step(dt) {
  const n = nav;
  if (n.fly) {
    const f = n.fly; f.t += dt / f.dur; const k = ease(Math.min(f.t, 1)); n.pos.lerpVectors(f.a, f.b, k); n.pos.z += Math.sin(k * Math.PI) * f.lift; n.yaw = f.y0 + (f.y1 - f.y0) * k; n.pitch = f.p0 + (f.p1 - f.p0) * k; n.lens = f.l0 + (f.l1 - f.l0) * k; applyLens();
    if (f.t >= 1) { n.fly = null; n.idle = 0; }
  } else {
    n.yaw += n.dv[0]; n.pitch = Math.max(-1.45, Math.min(1.45, n.pitch + n.dv[1])); const dp = Math.exp(-dt * 7); n.dv[0] *= dp; n.dv[1] *= dp;
    const k = n.keys, f = (k.KeyW || k.ArrowUp ? 1 : 0) - (k.KeyS || k.ArrowDown ? 1 : 0) + (joy.y || 0), s = (k.KeyD || k.ArrowRight ? 1 : 0) - (k.KeyA || k.ArrowLeft ? 1 : 0) + (joy.x || 0), u = (k.KeyE || k.Space ? 1 : 0) - (k.KeyQ || k.KeyC ? 1 : 0);
    const sp = (k.ShiftLeft || k.ShiftRight ? 16 : 6.5), d = dirOf(n.yaw, n.pitch), r = new V3(Math.sin(n.yaw), -Math.cos(n.yaw), 0), w = d.multiplyScalar(f).addScaledVector(r, s); w.z += u; if (w.lengthSq() > 1) w.normalize();
    n.vel.lerp(w.multiplyScalar(sp), 1 - Math.exp(-dt * 5)); if (n.vel.lengthSq() > 1e-5) { n.pos.addScaledVector(n.vel, dt); bounds(n.pos); n.idle = 0; document.querySelectorAll('#views button').forEach(b => b.removeAttribute('aria-current')); }
    n.idle += dt;
    if (n.tour && n.idle > 4.5) { n.at = ((n.at ?? 0) + 1) % VIEWS.length; flyTo(VIEWS[n.at], 5); }
  }
  const drift = calm || shot ? 0 : Math.min(n.idle, 3) / 3; const t = U.uTime.value;
  cam.position.copy(n.pos); cam.position.z += Math.sin(t * .35) * .05 * drift;
  const d = dirOf(n.yaw + Math.sin(t * .11) * .014 * drift, n.pitch + Math.sin(t * .17) * .006 * drift); cam.lookAt(d.add(cam.position)); cam.updateMatrixWorld();
}
const joy = { x: 0, y: 0 };
function input() {
  const pts = new Map(); let pinch = 0;
  canvas.addEventListener('pointerdown', e => { canvas.setPointerCapture(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]); nav.tour = false; syncTour(); nav.fly = null; canvas.classList.add('drag'); hint(); });
  canvas.addEventListener('pointermove', e => {
    const p = pts.get(e.pointerId); if (!p) return; const k = cam.fov * D2R / innerHeight; nav.idle = 0;
    if (pts.size === 1) { const dx = (e.clientX - p[0]) * k * 1.05, dy = (e.clientY - p[1]) * k * 1.05; nav.yaw += dx; nav.pitch = Math.max(-1.45, Math.min(1.45, nav.pitch + dy)); nav.dv = [dx * .35, dy * .35]; }
    p[0] = e.clientX; p[1] = e.clientY;
    if (pts.size === 2) { const [a, b] = [...pts.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pinch) nav.vel.addScaledVector(dirOf(nav.yaw, nav.pitch), (d - pinch) * .06); pinch = d; }
  });
  const up = e => { pts.delete(e.pointerId); pinch = 0; if (!pts.size) canvas.classList.remove('drag'); }; canvas.addEventListener('pointerup', up); canvas.addEventListener('pointercancel', up);
  canvas.addEventListener('wheel', e => { e.preventDefault(); nav.fly = null; nav.tour = false; syncTour(); nav.vel.addScaledVector(dirOf(nav.yaw, nav.pitch), -Math.sign(e.deltaY) * Math.min(Math.abs(e.deltaY), 120) * .045); }, { passive: false });
  addEventListener('keydown', e => { if (e.target.closest('input,dialog') || e.metaKey || e.ctrlKey) return; if (/^(Key[WASDQEC]|Arrow|Space|Shift)/.test(e.code) && !(e.code === 'Space' && e.target.closest('button'))) { nav.keys[e.code] = 1; nav.fly = null; nav.tour = false; syncTour(); if (!e.code.startsWith('Shift')) e.preventDefault(); hint(); } });
  addEventListener('keyup', e => { delete nav.keys[e.code]; }); addEventListener('blur', () => { nav.keys = {}; });
  const j = $('#joy'), kn = $('#joy i'); let id = null;
  const mv = e => { const r = j.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * 2 - 1, y = (e.clientY - r.top) / r.height * 2 - 1, l = Math.max(1, Math.hypot(x, y)); joy.x = x / l; joy.y = -y / l; kn.style.transform = `translate(${joy.x * 26}px,${-joy.y * 26}px)`; };
  j.addEventListener('pointerdown', e => { id = e.pointerId; j.setPointerCapture(id); nav.fly = null; nav.tour = false; syncTour(); mv(e); }); j.addEventListener('pointermove', e => { if (e.pointerId === id) mv(e); });
  const end = () => { id = null; joy.x = joy.y = 0; kn.style.transform = ''; }; j.addEventListener('pointerup', end); j.addEventListener('pointercancel', end);
}

// ------------------------------------------------------------------ interface
const SPOTS = [
  ['The Calyx', [0, 0, 15], 'The glass roof does not rest on columns: it swirls down into this single timber lattice. Its ribs split like leaf veins as they climb, and the rain the roof collects falls down the middle.', { loc: [-9.2, -9.6, 1.75], tgt: [-2.2, -1, 17], lens: 14 }],
  ['Strata Falls', [-21, 12, 15], 'Water leaves the top terrace and drops 26 metres in two stages over stacked stone ledges, with seven side streams.', { loc: [-7.6, -3.4, 2], tgt: [-20.5, 11, 9.5], lens: 17 }],
  ['Spiral skywalk', [-12.2, -3, 8.8], 'A timber deck that climbs from the lagoon to the second terrace in one and a fifth turns, hung from the roof on slender steel rods.', { loc: [-1.9, -12, 10.6], tgt: [-15, 5, 8.8], lens: 18 }],
  ['Seed pod', [7.4, 14.4, 19.6], 'One of three woven timber rooms suspended in the canopy, each with a ring bench and a single lamp.', { loc: [2.2, 6.4, 18.4], tgt: [7.4, 14.6, 18.6], lens: 20 }],
  ['Floating gardens', [-8.5, 11, 18.2], 'Eight planted dishes hang at different heights, so the middle of the hall is as green as its edges.', { loc: [-1.5, 3.4, 20.4], tgt: [-11, 14.5, 17.6], lens: 20 }],
  ['Lagoon', [-10.6, 4.4, 1], 'Stone discs hover a hand above the water between giant lily pads and lotus.', { loc: [-4.2, -15.2, 1.9], tgt: [-11, 4, 1.6], lens: 20 }]
];
let spotEls = [], labels = true;
function syncTour() { $('#tour').setAttribute('aria-pressed', nav.tour); }
function hint() { $('#hint').classList.add('gone'); }
function setMix(v) { U.uMix.value = v; U.uSunOn.value = Math.max(0, 1 - v * 1.6); pFinal.u.uExp.value = 1.0 + .25 * v; blendEnv(v); $('#time').value = v; }
function ui(man) {
  const N = { '01_rainlight': 'Arrival', '03_calyx_vortex': 'Under the Calyx', '05_skywalk': 'Skywalk', '02_canopy_terrace': 'Canopy terrace', '07_crown_level': 'Crown level', '04_falls': 'Strata Falls', '06_lotus_water': 'Water level', '08_exterior': 'Outside' };
  VIEWS = Object.entries(N).filter(([k]) => man.cams[k]).map(([k, n]) => ({ id: k, name: n, ...man.cams[k], out: k === '08_exterior' }));
  for (const v of VIEWS) if (v.id === '06_lotus_water') { v.loc = [-4.2, -10.4, 1.05]; v.lens = 21; }
  $('#views').innerHTML = VIEWS.map(v => `<button data-id="${v.id}">${v.name}</button>`).join('');
  $('#views').addEventListener('click', e => { const b = e.target.closest('button'); if (b) { nav.tour = false; syncTour(); flyTo(VIEWS.find(v => v.id === b.dataset.id)); b.scrollIntoView({ block: 'nearest', inline: 'center', behavior: calm ? 'auto' : 'smooth' }); } });
  const vs = $('#views'), more = () => { vs.classList.toggle('more', vs.scrollLeft + vs.clientWidth < vs.scrollWidth - 8); }; vs.addEventListener('scroll', more, { passive: true }); new ResizeObserver(more).observe(vs); document.fonts?.ready.then(more);
  if (matchMedia('(pointer:coarse)').matches) $('#hint').textContent = 'Drag to look around. Use the stick to move.';
  $('#time').addEventListener('input', e => setMix(+e.target.value));
  $('#tour').addEventListener('click', () => { nav.tour = !nav.tour; nav.idle = 9; syncTour(); });
  $('#marks').addEventListener('click', () => { labels = !labels; $('#marks').setAttribute('aria-pressed', labels); $('#spots').hidden = !labels; });
  $('#spots').innerHTML = SPOTS.map((s, i) => `<button data-i="${i}"><i></i><span>${s[0]}</span></button>`).join(''); spotEls = [...document.querySelectorAll('#spots button')];
  $('#spots').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; const s = SPOTS[b.dataset.i]; flyTo(s[3]); $('#card h2').textContent = s[0]; $('#card p').textContent = s[2]; $('#card').hidden = false; });
  $('#card button').addEventListener('click', () => { $('#card').hidden = true; });
}
const _p = new V3();
function placeSpots() {
  if (!labels) return; const inside = Math.hypot(nav.pos.x, nav.pos.y) < 44;
  const seen = SPOTS.map((s, i) => { _p.set(...s[1]); const d = _p.distanceTo(cam.position); _p.project(cam); return { i, d, x: (_p.x * .5 + .5) * innerWidth, y: (-_p.y * .5 + .5) * innerHeight, on: inside && !nav.fly && _p.z < 1 && d > 7 }; }).sort((a, b) => a.d - b.d);
  const top = innerWidth < 900 ? 120 : 84, foot = innerHeight - (innerWidth < 900 ? 170 : 120), put = [];
  for (const s of seen) {              // nearest first; a label that would cover another one stays hidden
    const el = spotEls[s.i], w = el.offsetWidth, left = s.x + w - 22 > innerWidth - 8, x0 = left ? s.x - w + 22 : s.x - 22;
    const on = s.on && s.x > 14 && s.x < innerWidth - 14 && x0 > 0 && s.y > top && s.y < foot && !put.some(q => x0 < q[0] + q[2] && x0 + w > q[0] && Math.abs(s.y - q[1]) < 34);
    if (on) { put.push([x0, s.y, w]); el.classList.toggle('left', left); el.style.transform = `translate(${x0 + 22}px,${s.y}px)`; }
    el.style.opacity = on ? 1 : 0; el.style.pointerEvents = on ? '' : 'none'; el.tabIndex = on ? 0 : -1;
  }
}

// ------------------------------------------------------------------ frame
const last = { p: new V3(1e9), y: 0, t: 0, f: 0 }; const shot = params.has('shot'); let outRT = null;
function frame() {
  const u = U; u.uCam.value.copy(cam.position);
  const WZ = -.32; let refl = Q.refl && cam.position.z > WZ && cam.position.z < 34;
  if (Q.refl) {                      // mirrored camera for the lagoon and the outdoor pool
    const p = cam.position, d = dirOf(nav.yaw, nav.pitch); mirror.fov = cam.fov; mirror.aspect = cam.aspect; mirror.near = .2; mirror.far = 2600; mirror.updateProjectionMatrix(); mirror.up.set(0, 0, -1);
    mirror.position.set(p.x, p.y, 2 * WZ - p.z); mirror.lookAt(p.x + d.x, p.y + d.y, 2 * WZ - p.z - d.z); mirror.updateMatrixWorld();
    _m.set(.5, 0, 0, .5, 0, .5, 0, .5, 0, 0, .5, .5, 0, 0, 0, 1); u.uReflMat.value.copy(_m).multiply(mirror.projectionMatrix).multiply(mirror.matrixWorldInverse);
    // oblique near plane so nothing under the surface leaks into the mirror
    const pl = new THREE.Plane(new V3(0, 0, 1), -WZ).applyMatrix4(mirror.matrixWorldInverse), c = new THREE.Vector4(pl.normal.x, pl.normal.y, pl.normal.z, pl.constant), e = mirror.projectionMatrix.elements;
    const q = new THREE.Vector4((Math.sign(c.x) + e[8]) / e[0], (Math.sign(c.y) + e[9]) / e[5], -1, (1 + e[10]) / e[14]); c.multiplyScalar(2 / c.dot(q)); e[2] = c.x; e[6] = c.y; e[10] = c.z + 1; e[14] = c.w; mirror.projectionMatrixInverse.copy(mirror.projectionMatrix).invert();
  }
  if (dirty || last.p.distanceTo(cam.position) > .35 || Math.abs(last.y - nav.yaw * 3 - nav.pitch * 5) > .05) { binInstances(); last.p.copy(cam.position); last.y = nav.yaw * 3 + nav.pitch * 5; dirty = false; }
  renderer.info.reset(); renderer.setClearColor(0, 1);
  if (refl) { mirror.layers.set(L_REFL); u.uCam.value.copy(mirror.position); renderer.setRenderTarget(rtR); renderer.clear(); if (Q.pre) prepass(mirror, L_REFL); renderer.render(scene, mirror); u.uCam.value.copy(cam.position); }
  u.uReflOn.value = refl ? 1 : 0; u.uRefl.value = rtR.texture;
  cam.layers.enableAll(); renderer.setRenderTarget(rtS); renderer.clear(); if (Q.pre) { prepass(cam, L_MAIN); cam.layers.enableAll(); } renderer.render(scene, cam);
  pShaft.u.uDepth.value = rtS.depthTexture; pShaft.u.uInvVP.value.multiplyMatrices(cam.matrixWorld, cam.projectionMatrixInverse); draw(pShaft, rtV);
  renderer.setRenderTarget(rtM); renderer.clear(); renderer.render(misty, cam); pFinal.u.uMist.value = rtM.texture;
  let src = rtS; chain.forEach((r, i) => { pDown.u.t.value = src.texture; pDown.u.px.value.set(1 / src.width, 1 / src.height); pDown.u.thr.value = i ? 0 : (1.6 - .4 * u.uMix.value); draw(pDown, r); src = r; });
  let up = chain[5]; for (let i = 4; i >= 0; i--) { pUp.u.t.value = up.texture; pUp.u.b.value = chain[i].texture; pUp.u.px.value.set(1 / up.width, 1 / up.height); draw(pUp, ups[i]); up = ups[i]; }
  pFinal.u.uScene.value = rtS.texture; pFinal.u.uShaft.value = rtV.texture; pFinal.u.uBloom.value = up.texture; draw(pFinal, outRT);
}
// depth first: hidden leaves are then never shaded (used for the film, where every pixel is costly)
let depthOf;
function prepass(camera, layer) {
  depthOf ||= new Map(); const keep = [];
  const off = []; scene.traverse(x => { if (!(x.isMesh || x.isPoints) || !x.visible) return; if (!x.layers.isEnabled(L_MAIN)) { off.push(x); x.visible = false; return; }
    const d = x.material.defines, k = (d.INST ? 'i' : 's') + (d.WIND ? 'w' : ''); if (!depthOf.has(k)) { const m = mat(G.VERT, G.SHADOW_FRAG, { d: { ...(d.INST && { INST: 1 }), ...(d.WIND && { WIND: 1 }) } }); m.colorWrite = false; m.polygonOffset = true; m.polygonOffsetFactor = 1; m.polygonOffsetUnits = 2; depthOf.set(k, m); }
    keep.push([x, x.material]); x.material = depthOf.get(k); });
  camera.layers.set(layer); renderer.render(scene, camera); for (const [x, m] of keep) x.material = m; for (const x of off) x.visible = true;
}
let slow = 0, ok = 0;
function loop(ms) {
  const t = ms / 1000, dt = Math.min(t - last.t, .1); last.t = t; U.uTime.value += calm ? dt * .25 : dt; step(dt); frame(); placeSpots();
  // adapt resolution to the device
  if (dt > .034) slow++; else ok++;
  if (slow + ok > 90) { if (slow > 60 && Q.scale > .45) { Q.scale *= .82; if (Q.scale < .62) Q.refl = 0; Q.lod *= 1.18; resize(); } slow = ok = 0; }
  requestAnimationFrame(loop);
}

async function main() {
  const man = await (await fetch('data/rainlight.json')).json();
  prog(.03, 'Growing the garden'); ui(man);
  const [buf, a, b] = await Promise.all([fetchModel(man, n => prog(.03 + .85 * n / man.bytes, `Growing the garden, ${Math.round(100 * n / man.bytes)}%`)), envPixels('data/env_day.png'), envPixels('data/env_night.png'), skyTexture('data/sky_day.jpg', U.uSkyD), skyTexture('data/sky_night.jpg', U.uSkyN)]);
  envA = a; envB = b; prog(.9, 'Letting the light in'); await new Promise(r => setTimeout(r, 30));
  envTex = new THREE.DataTexture(new Uint16Array(a.f.length), a.w, a.h, THREE.RGBAFormat, THREE.HalfFloatType); envTex.wrapS = THREE.RepeatWrapping; envTex.magFilter = THREE.LinearFilter; envTex.minFilter = THREE.LinearMipmapLinearFilter; envTex.generateMipmaps = true;
  U.uEnv.value = envTex; U.uNoise.value = noiseTexture(); U.uDayMax.value = man.dayMax; U.uNightMax.value = man.nightMax; U.uSun.value.set(...man.sun);
  buildStatic(buf, man); buildPlants(buf, man); prog(.96);
  const v0 = VIEWS.find(v => v.id === params.get('view')) || VIEWS[0]; nav.pos.set(...v0.loc); [nav.yaw, nav.pitch] = look(new V3(...v0.loc), new V3(...v0.tgt)); nav.lens = v0.lens; $(`#views button[data-id="${v0.id}"]`)?.setAttribute('aria-current', 'true');
  resize(); setMix(+(params.get('t') || 0)); step(0); mirror.updateMatrixWorld(); bakeShadow(U.uSun.value); dirty = true;
  addEventListener('resize', resize); input(); prog(1);
  if (shot) { U.uTime.value = 12; step(0); frame(); await new Promise(r => setTimeout(r, 50)); frame(); renderer.getContext().finish(); document.body.classList.add('ready'); placeSpots(); window.__rl = { groups, nav, renderer, stats, THREE, G, Q, U, cam, look, pass, draw, applyLens, setMix, step, bakeShadow, frame: rt => { outRT = rt || null; dirty = true; frame(); outRT = null; } }; window.__ready = { ...stats, calls: renderer.info.render.calls, tris: renderer.info.render.triangles }; window.__go = (id, t) => { const v = VIEWS.find(x => x.id === id); nav.pos.set(...v.loc); [nav.yaw, nav.pitch] = look(new V3(...v.loc), new V3(...v.tgt)); nav.lens = v.lens; applyLens(); setMix(t); dirty = true; step(0); frame(); renderer.getContext().finish(); placeSpots(); return renderer.info.render.triangles; }; return; }
  requestAnimationFrame(t => { last.t = t / 1000; loop(t); document.body.classList.add('ready'); });
}
main().catch(e => { console.error(e); window.noModel(); });
