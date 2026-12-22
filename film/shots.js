// Rainlight - the film. Each shot is a camera path: keys of position, target and lens, joined by a smooth curve.
const walk = require('./skywalk.json');
const mix = (a, b, k) => a.map((v, i) => v + (b[i] - v) * k);
const along = (u, side = 0, up = 1.75) => {           // a point above the skywalk deck, u in 0..1
  const x = Math.max(0, Math.min(.9999, u)) * (walk.length - 1), i = Math.floor(x), a = walk[i], b = walk[i + 1], p = mix(a, b, x - i), l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
  return [p[0] - (b[1] - a[1]) / l * side, p[1] + (b[0] - a[0]) / l * side, p[2] + up];
};
const onDeck = (u0, u1, n, side, up, ahead, lift, lens) => Array.from({ length: n }, (_, i) => { const u = u0 + (u1 - u0) * i / (n - 1), t = along(u + ahead, side * .2, up); return { p: along(u, side, up), t: [t[0], t[1], t[2] + lift], lens }; });

module.exports = {
  fps: 24, fade: .75,                                 // seconds of overlap between shots
  shots: [
    { id: '1_arrival', dur: 9, mix: [1, 1], ease: 'out', keys: [
      { p: [-29, -61, 1.2], t: [-5, 0, 15.5], lens: 19 }, { p: [-20.5, -56.5, 1.35], t: [-4, 0, 14.6], lens: 19 }, { p: [-11, -48, 2.2], t: [-3, 0, 13], lens: 19.5 }] },
    { id: '2_lagoon', dur: 8, mix: [0, 0], keys: [
      { p: [-2.6, -13.9, .5], t: [-12.6, 1.6, 2.6], lens: 25 }, { p: [-3.7, -12.7, .75], t: [-13.2, 2.6, 3.6], lens: 23.5 }, { p: [-4.5, -11.4, 1.35], t: [-14.4, 5, 5.2], lens: 21.5 }, { p: [-4.9, -10.2, 2.3], t: [-15.6, 7.5, 6.6], lens: 20 }] },
    { id: '3_falls', dur: 8, sub: 3, mix: [0, 0], keys: [
      { p: [-25.6, -2.2, 2.4], t: [-16, 11, 7.6], lens: 18 }, { p: [-22.6, -3.2, 6.4], t: [-17, 11, 11], lens: 18 }, { p: [-18.6, -4.4, 11.6], t: [-18, 11, 15], lens: 18.5 }, { p: [-14, -5, 17], t: [-19, 11, 17.4], lens: 19 }] },
    { id: '4_skywalk', dur: 9, sub: 4, mix: [0, 0], keys: onDeck(.41, .67, 9, .35, 1.8, .10, -.1, 18) },
    { id: '5_calyx', dur: 8, sub: 3, mix: [0, 0], keys: [
      { p: [-10.4, -8.8, 1.7], t: [-1.4, -.8, 9], lens: 17 }, { p: [-7.6, -11.2, 2.1], t: [-1.2, -1, 13.5], lens: 15.5 }, { p: [-3.4, -12.6, 2.8], t: [-.6, -1, 18], lens: 14.5 }, { p: [1.6, -12.2, 3.8], t: [0, -.8, 21], lens: 14 }] },
    { id: '6_evening', dur: 13, sub: 3, mix: [0, 1], dusk: [.12, .72], ease: 'in', keys: [
      { p: [3, -19.5, 16.5], t: [-9, 5, 10.5], lens: 17 }, { p: [-4.5, -18.5, 17.6], t: [-7, 5, 12.5], lens: 17 }, { p: [-10.5, -14.5, 19], t: [-3.5, 3, 16.5], lens: 16.5 }, { p: [-13.2, -9.5, 20.3], t: [-.5, 0, 21.5], lens: 15.6 }, { p: [-13, -5.5, 21.4], t: [0, 0, 26], lens: 14.6 }] },
  ],
};
