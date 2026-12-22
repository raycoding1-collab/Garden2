// node film/render.js OUTDIR WIDTH HEIGHT [--sub N] [--shots 1,2] [--every N] [--part K/N]
// Renders the film frame by frame with the explorer's renderer. Every frame is the average of N moments
// inside a short shutter (108 degrees), each shifted by a fraction of a pixel: real motion blur and clean edges.
// Finished frames are skipped, so a stopped render picks up where it left off.
const { chromium } = require('playwright'), fs = require('fs'), path = require('path'), http = require('http');
const film = require('./shots.js');
const A = process.argv.slice(2), opt = (n, d) => { const i = A.indexOf('--' + n); return i < 0 ? d : A[i + 1]; };
const [out, W, H] = [A[0], +A[1], +A[2]], subAll = +opt('sub', 0), [part, parts] = opt('part', '0/1').split('/').map(Number), every = +opt('every', 1), only = opt('shots', '');
const ROOT = path.join(__dirname, '..', 'explorer'), TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg' };

const cr = (a, b, c, d, t) => .5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t * t * t);
function curve(keys, u) {                             // Catmull-Rom through the keys
  const x = Math.max(0, Math.min(1, u)) * (keys.length - 1), i = Math.min(Math.floor(x), keys.length - 2), f = x - i;
  const k = j => keys[j] || (j < 0 ? ext(keys[0], keys[1]) : ext(keys.at(-1), keys.at(-2))), v = [k(i - 1), k(i), k(i + 1), k(i + 2)];
  const at = g => cr(g(v[0]), g(v[1]), g(v[2]), g(v[3]), f);
  return { p: [0, 1, 2].map(n => at(q => q.p[n])), t: [0, 1, 2].map(n => at(q => q.t[n])), lens: at(q => q.lens) };
}
const ext = (a, b) => ({ p: a.p.map((v, i) => 2 * v - b.p[i]), t: a.t.map((v, i) => 2 * v - b.t[i]), lens: 2 * a.lens - b.lens });
const ss = x => { x = Math.max(0, Math.min(1, x)); return x * x * (3 - 2 * x); };
const pace = { out: u => u + .12 * Math.sin(Math.PI * u) / Math.PI * 1, in: u => { const k = .25; return u < 1 - k ? u / (1 - k / 2) : (1 - k + (u - 1 + k) - (u - 1 + k) ** 2 / (2 * k)) / (1 - k / 2); } };
function moment(s, sec, start) {
  const u = sec / s.dur, e = (pace[s.ease] || (x => x))(u), c = curve(s.keys, e), d = s.dusk ? ss((u - s.dusk[0]) / (s.dusk[1] - s.dusk[0])) : 0;
  return { ...c, mix: s.mix[0] + (s.mix[1] - s.mix[0]) * d, time: 20 + start + sec };
}

if (A.includes('--paths')) {                           // print how evenly each camera moves, then stop
  const D = Math.PI / 180, dir = m => { const d = m.t.map((v, i) => v - m.p[i]); return [Math.atan2(d[1], d[0]) / D, Math.atan2(d[2], Math.hypot(d[0], d[1])) / D]; };
  for (const s of film.shots) { const v = [], w = []; let a = moment(s, 0, 0); for (let i = 1; i <= s.dur * 8; i++) { const b = moment(s, i / 8, 0), x = dir(a), y = dir(b); v.push(Math.hypot(...b.p.map((q, k) => q - a.p[k])) * 8); w.push(Math.hypot(((y[0] - x[0] + 540) % 360 - 180) * Math.cos(y[1] * D), y[1] - x[1]) * 8); a = b; }
    const f = q => q.filter((_, i) => i % 8 === 4).map(x => x.toFixed(1)).join(' '); console.log(s.id.padEnd(10), 'm/s', f(v), '| deg/s', f(w)); } process.exit(0);
}

(async () => {
  const srv = http.createServer((q, r) => { const f = path.join(ROOT, decodeURIComponent(q.url.split('?')[0])); if (!f.startsWith(ROOT) || !fs.existsSync(f)) { r.writeHead(404); return r.end(); } r.writeHead(200, { 'content-type': TYPES[path.extname(f)] || 'application/octet-stream' }); fs.createReadStream(f).pipe(r); });
  await new Promise(r => srv.listen(0, '127.0.0.1', r)); const base = `http://127.0.0.1:${srv.address().port}`;
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 800, height: 450 }, deviceScaleFactor: 1 });
  p.on('pageerror', e => console.log('PAGE', e.message)); p.on('console', m => { if (m.type() === 'error' || / moved$/.test(m.text())) console.log('LOG', m.text().slice(0, 400)); });
  await p.goto(base + '/index.html?shot'); await p.waitForFunction('window.__ready||document.body.classList.contains("failed")', { timeout: 180000 });
  const clear = film.shots.flatMap(s => Array.from({ length: 80 }, (_, i) => moment(s, s.dur * i / 79, 0).p));
  await p.evaluate(o => Object.assign(window.__rl.Q, o), { lod: +opt('lod', .7), msaa: +opt('msaa', 0), pre: +opt('pre', 1) }); await p.setViewportSize({ width: W, height: H }); await p.waitForTimeout(500);
  await p.evaluate(([W, H, clear]) => {
    const { THREE: T, renderer, pass, draw, nav, look, U, Q, cam, applyLens, setMix, step, frame } = window.__rl, V = a => new T.Vector3(...a);
    const o = { depthBuffer: false, generateMipmaps: false, minFilter: T.NearestFilter, magFilter: T.NearestFilter }, one = new T.WebGLRenderTarget(W, H, o), sum = new T.WebGLRenderTarget(W, H, { ...o, type: T.HalfFloatType });
    const add = pass('precision highp float; uniform sampler2D t; uniform float k; in vec2 v; out vec4 o; void main(){ o=vec4(pow(texture(t,v).rgb,vec3(2.2))*k,1.); }', { t: { value: one.texture }, k: { value: 1 } });
    const show = pass('precision highp float; uniform sampler2D t; in vec2 v; out vec4 o; void main(){ o=vec4(pow(texture(t,v).rgb,vec3(1./2.2)),1.); }', { t: { value: sum.texture } });
    Object.assign(add.s.children[0].material, { blending: T.CustomBlending, blendSrc: T.OneFactor, blendDst: T.OneFactor, blendEquation: T.AddEquation, transparent: true });
    // visitors standing in the camera's way step aside before the sun's shadows are drawn
    for (const g of __rl.groups) if (/person|people|visitor|walk/.test(g.name)) { let k = 0; for (let i = 0; i < g.n; i++) { const c = g.C.subarray(i * 4, i * 4 + 3); if (clear.some(q => Math.hypot(q[0] - c[0], q[1] - c[1]) < 2.3 && Math.abs(q[2] - c[2]) < 2.2)) continue; if (k !== i) { g.C.copyWithin(k * 4, i * 4, i * 4 + 4); g.M.copyWithin(k * 16, i * 16, i * 16 + 16); g.day[k] = g.day[i]; g.night[k] = g.night[i]; } k++; } if (k < g.n) console.log(g.name, g.n - k, 'moved'); g.n = k; }
    __rl.bakeShadow(U.uSun.value);
    let lastMix = -1;
    // one level of detail per plant and shot, taken from the closest the camera gets: nothing pops while it moves
    window.__fix = path => { const eye = path.map(m => { nav.lens = m.lens; applyLens(); return [...m.p, 1 / (Math.tan(cam.fov * Math.PI / 360) * Q.lod)]; });
      for (const g of __rl.groups) { g.fix = new Uint8Array(g.n); for (let i = 0; i < g.n; i++) { const [x, y, z, r] = g.C.subarray(i * 4, i * 4 + 4); let c = 0; for (const e of eye) c = Math.max(c, r * e[3] / Math.max(Math.hypot(x - e[0], y - e[1], z - e[2]) - r * .6, .3)); g.fix[i] = c < .009 ? 3 : c > g.near ? 0 : c > g.mid ? 1 : 2; } } };
    window.__film = ms => {
      renderer.setRenderTarget(sum); renderer.setClearColor(0, 1); renderer.clear(); renderer.autoClear = false;
      ms.forEach((m, i) => {
        nav.pos.set(...m.p); [nav.yaw, nav.pitch] = look(V(m.p), V(m.t)); nav.lens = m.lens; applyLens(); U.uTime.value = m.time; U.uJit.value = m.jit || 0; if (i === 0 && m.mix !== lastMix) { setMix(m.mix); lastMix = m.mix; } step(0);
        cam.setViewOffset(W, H, ((i + .5) / ms.length - .5), ((i * .618 + .5) % 1 - .5), W, H); cam.updateProjectionMatrix(); cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
        frame(one); add.u.k.value = 1 / ms.length; draw(add, sum); cam.clearViewOffset();
      });
      draw(show, null); return renderer.domElement.toDataURL('image/jpeg', .97).slice(23);
    };
  }, [W, H, clear]);
  let start = 0, n = 0; const t0 = Date.now();
  for (const s of film.shots) {
    const N = Math.round(s.dur * film.fps), dir = path.join(out, s.id); fs.mkdirSync(dir, { recursive: true });
    const sub = subAll || s.sub || 2;
    if (only && !only.split(',').includes(s.id[0])) { start += s.dur - film.fade; continue; }
    await p.evaluate(m => window.__fix(m), Array.from({ length: 33 }, (_, i) => { const m = moment(s, s.dur * i / 32, 0); return { p: m.p, lens: m.lens }; }));
    for (let i = 0; i < N; i += every) {
      if ((i / every) % parts !== part) continue;
      const f = path.join(dir, String(i).padStart(4, '0') + '.jpg'); if (fs.existsSync(f)) continue;
      const ms = Array.from({ length: sub }, (_, k) => moment(s, (i + (sub > 1 ? (k + .5) / sub * .3 : 0)) / film.fps, start)).map((m, k) => ({ ...m, jit: ((i * sub + k) * .61803) % 1 }));
      const d = await p.evaluate(m => window.__film(m), ms); fs.writeFileSync(f + '.tmp', Buffer.from(d, 'base64')); fs.renameSync(f + '.tmp', f); n++;
      if (n % 5 === 0 || every > 1) console.log(new Date().toISOString().slice(11, 19), s.id, i, ((Date.now() - t0) / 1000 / n).toFixed(2), 's/frame');
    }
    start += s.dur - film.fade;
  }
  console.log('done', n, 'frames', ((Date.now() - t0) / 1000).toFixed(0), 's'); await b.close(); srv.close();
})().catch(e => { console.log('ERR', e.message.slice(0, 800)); process.exit(1); });
