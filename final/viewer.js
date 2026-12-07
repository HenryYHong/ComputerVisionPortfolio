// Viewer: loads a scene made by pipeline/build_scene.py and shows it as a
// stack of depth-displaced meshes ("plates") you can look around in.
//
// Geometry.  The painting is treated as a photo taken by a camera at the
// origin looking down -z with vertical field of view FOV.  A pixel at
// normalized position (x, y) in [-1, 1] with depth z sits at
//     P = (x * z * tan(FOV/2) * aspect,  y * z * tan(FOV/2),  -z)
// so from the origin every plate lines up exactly with the original painting,
// whatever the depths are.  Moving the camera is what reveals the depth.
//
// The model only gives "near" in [0, 1] (relative inverse depth), so depth is
//     z = 1 / (near * (1/zNear - 1/zFar) + 1/zFar),   zNear = 1, zFar = slider
// The slider is the unknown we have to choose: how deep the painting's world is.
import * as THREE from 'three';

const FOV = 40;
const T = Math.tan(THREE.MathUtils.degToRad(FOV / 2));
const stage = document.getElementById('stage');
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
stage.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(FOV, 1, 0.02, 100);

const state = { zFar: 1.8, sway: true, water: true, depthView: false, wire: false, fill: true,
  speed: 1, yaw: 0, pitch: 0, dolly: 0, panX: 0, panY: 0, t: 0 };
let current = null;      // { info, plates: [mesh], aspect }

const VERT = /* glsl */`
  uniform sampler2D uDepth;
  uniform float uZFar, uAspect, uT;
  uniform vec2 uGrow;
  varying vec2 vUv;
  varying vec2 vOut;
  varying float vNear;
  float nearAt(vec2 uv) {
    vec4 d = texture2D(uDepth, uv);
    return (d.r * 255.0 * 256.0 + d.g * 255.0) / 65535.0;
  }
  void main() {
    // the backdrop plate reaches a little past the page (uGrow > 1) so that
    // when far things slide in behind the window frame there is paper there,
    // not a hole.  Past the edge the fragment shader repeats the edge pixels,
    // blurred along the edge, and fades the outermost part to the page color.
    vec2 g = (uv - 0.5) * uGrow + 0.5;
    vUv = clamp(g, 0.0, 1.0);
    vOut = abs(g - vUv) / max(uGrow - 1.0, vec2(1e-4)) * 2.0;
    vNear = nearAt(vUv);
    float z = 1.0 / (vNear * (1.0 - 1.0 / uZFar) + 1.0 / uZFar);
    vec2 n = g * 2.0 - 1.0;
    vec3 p = vec3(n.x * z * uT * uAspect, n.y * z * uT, -z);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
  }`;

const FRAG = /* glsl */`
  uniform sampler2D uColor, uWater, uDepth, uAlpha;
  uniform float uStreaks, uFigure, uAspect;
  uniform float uTime, uHasWater, uDepthView, uCutEdges, uEdgeTau, uWaterOn;
  uniform vec2 uCells;
  varying vec2 vUv;
  varying vec2 vOut;
  varying float vNear;
  vec3 inferno(float t) {
    return clamp(vec3(1.6 * t + 0.5 * sin(3.14 * t) * 0.3, 1.25 * t * t, 0.55 * sin(3.14 * t) + t * t * t * 0.6), 0.0, 1.0);
  }
  float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
  }
  void main() {
    // A triangle that bridges a depth jump gets stretched into a long
    // "rubber sheet" when the camera moves.  Detect it by how fast depth
    // changes across the triangle (per unit of image, not of screen) and
    // drop it; the plate behind shows through instead.
    if (uCutEdges > 0.5) {
      // screen-space derivatives -> change of depth per unit of u and of v
      // (solve the 2x2 system), then per grid cell on each axis
      vec2 gx = dFdx(vUv), gy = dFdy(vUv);
      float nx = dFdx(vNear), ny = dFdy(vNear);
      float det = gx.x * gy.y - gy.x * gx.y;
      if (abs(det) > 1e-12) {
        vec2 d = vec2(nx * gy.y - ny * gx.y, ny * gx.x - nx * gy.x) / det;
        // drop the whole triangle: any pixel kept from it would be drawn
        // across the stretched area as a streak
        if (length(d / uCells) > uEdgeTau * 0.5) discard;
      }
    }
    vec2 uv = vUv;
    vec3 col;
    if (uHasWater > 0.5 && uWaterOn > 0.5) {
      // water.png: R = how much this pixel is water, G/B = the direction it
      // moves on the page, in pixels.
      vec4 w = texture2D(uWater, vUv);
      vec2 flow = (w.gb * 2.0 - 1.0) * vec2(1.0, -1.0);   // image y is down, uv y is up
      float m = smoothstep(0.45, 0.85, w.r);
      float fall = smoothstep(0.6, 0.9, length(flow));      // water.py stores 1 = waterfall, 0.5 = river
      // The arrow is a direction in pixels.  A step (dx, dy) in pixels is
      // (dx / W, dy / H) in uv, so its direction in uv is flow / (aspect, 1).
      // Read as a uv direction, an arrow turned on any picture that is not
      // square (the stream on a tall scroll ran 22 degrees steeper than
      // drawn).  Lengths stay in uv: a level river and a vertical fall move
      // as before.
      vec2 fl = normalize((flow + 1e-5) / vec2(uAspect, 1.0)), pr = vec2(-fl.y, fl.x);
      float along = dot(vUv, fl), across = dot(vUv, pr);
      if (uStreaks > 0.5) {
        // Bare-paper water (ink paintings).  The water is the paper, so
        // nothing is drawn lighter than the paper: brightened paper read as a
        // gloss the painting does not have.  Fine ink-toned lines travel along
        // the flow, the way the painter draws water.
        float line = smoothstep(0.55, 0.85, vnoise(vec2(across * 260.0, along * 9.0 - uTime * 5.0)));
        float dens = vnoise(vec2(across * 30.0, along * 3.0 - uTime * 3.0));
        col = texture2D(uColor, vUv).rgb * (1.0 - 0.16 * m * line * dens);
      } else {
        // Painted water.  Three copies of the texture slide along the flow, a
        // third of a cycle apart, each fading out before it snaps back.  Every
        // streak across the flow runs on its own clock (a noise offset), so the
        // snaps never line up into a pulse.  A waterfall slides; a river also
        // ripples: a small sideways wave that travels downstream.
        // falls: every thin streak on its own clock.  rivers: the clock changes
        // only slowly across the stream, or the painted waves tear into strips
        float clock = uTime * mix(0.55, 2.2, fall)
                    + mix(vnoise(vec2(across * 4.0, along * 1.0)) * 0.5, vnoise(vec2(across * 14.0, along * 1.5)) * 1.2, fall);
        float amp = mix(0.012, 0.045, fall) * m;
        // no ripple on a waterfall: its painted stripes are straight and it made them wobble
        vec2 rip = pr * sin(along * 55.0 - uTime * 6.0 + vnoise(vec2(across * 9.0, along * 9.0)) * 6.283)
                 * 0.0012 * (1.0 - fall) * m;
        // near the shore the ripple would reach onto the bank and wobble its
        // color into the water: switch it off unless twice its reach is still water
        rip *= smoothstep(0.6, 0.95, texture2D(uWater, vUv + 2.0 * rip).r) * smoothstep(0.6, 0.95, texture2D(uWater, vUv - 2.0 * rip).r);
        vec3 base = texture2D(uColor, vUv + rip).rgb;
        vec3 acc = vec3(0.0); float wsum = 0.0;
        for (int k = 0; k < 3; k++) {
          float ph = fract(clock + float(k) / 3.0);
          float wk = 1.0 - abs(1.0 - 2.0 * ph); wk = wk * wk * (3.0 - 2.0 * wk);
          vec2 u = vUv + rip - fl * amp * (ph - 0.5);
          // only pull color from places that are water too, otherwise a
          // swimmer's arm gets dragged across the river as a ghost
          float ok = smoothstep(0.7, 0.95, texture2D(uWater, u).r);
          acc += wk * mix(base, texture2D(uColor, u).rgb, ok); wsum += wk;
        }
        col = acc / wsum;
        // a travelling glint; on a waterfall, also bright thin streaks of
        // falling water racing down and a little spray flicker
        col *= 1.0 + mix(0.10, 0.16, fall) * m * (vnoise(vec2(across * 70.0, along * 12.0 - uTime * mix(2.0, 11.0, fall))) - 0.5);
        float streak = vnoise(vec2(across * 180.0, along * 5.0 - uTime * 16.0)) * vnoise(vec2(across * 55.0, along * 2.5 - uTime * 9.0));
        // ... only on paint that is already light: the streaks run straight
        // down, and over a fall whose ribbons curve they crossed the dark
        // channels between the ribbons as straight pale lines
        float light = smoothstep(0.55, 0.8, dot(col, vec3(0.299, 0.587, 0.114)));
        col = mix(col, vec3(1.0), fall * m * 0.45 * smoothstep(0.42, 0.75, streak) * light);
      }
    } else {
      col = texture2D(uColor, uv).rgb;
    }
    if (max(vOut.x, vOut.y) > 0.0) {
      // past the page edge: the edge color, averaged along the edge so single
      // pixels do not drag out into stripes
      vec2 tan = vOut.x > 0.0 ? vec2(0.0, 1.0) : vec2(1.0, 0.0);
      vec2 c = clamp(vUv, 0.012, 0.988);
      col = vec3(0.0);
      for (int k = -5; k <= 5; k++) col += texture2D(uColor, clamp(c + tan * float(k) * 0.012, 0.0, 1.0), 5.0).rgb;   // bias 5: a blurred mip level
      col /= 11.0;
    }
    if (uDepthView > 0.5) col = inferno(vNear);
    // past the page edge (backdrop only): fade to the page color
    col = mix(col, vec3(0.114, 0.102, 0.086), smoothstep(0.75, 1.0, max(vOut.x, vOut.y)));
    // the figure plate (people and animals) is see-through outside their outlines
    float a = 1.0;
    if (uFigure > 0.5) { a = texture2D(uAlpha, vUv).r; if (a < 0.03) discard; }
    gl_FragColor = vec4(col, a);
  }`;

// one download per file: a click on a painting that is already downloading
// (its thumbnail was hovered) waits for that download instead of starting over
const inflight = new Map();    // url -> Promise<Blob>, only while downloading
function getBlob(url, priority, signal) {
  if (inflight.has(url)) return inflight.get(url);
  const p = fetch(url, { priority: priority || 'auto', signal }).then((r) => {
    if (!r.ok) throw new Error(`${r.status} ${url}`);
    return r.blob();
  });
  inflight.set(url, p);
  p.then(() => inflight.delete(url), () => inflight.delete(url));
  return p;
}

function loadTex(url, nearest) {
  return getBlob(url).then((blob) => new Promise((res, rej) => {
    const img = new Image(), src = URL.createObjectURL(blob);
    img.onload = () => {
      URL.revokeObjectURL(src);
      const t = new THREE.Texture(img);
      t.colorSpace = THREE.NoColorSpace;   // the shader passes colors straight through
      if (nearest) { t.minFilter = t.magFilter = THREE.NearestFilter; t.generateMipmaps = false; }
      else { t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; }
      t.needsUpdate = true;
      res(t);
    };
    img.onerror = () => { URL.revokeObjectURL(src); rej(new Error('bad image ' + url)); };
    img.src = src;
  }));
}

// some paintings use only part of the slider's relief (scene.json depth_scale)
function zEff(info) { return 1 + (state.zFar - 1) * ((info && info.depth_scale) || 1); }
let loadToken = 0;
const loadingEl = document.getElementById('loading');
const titles = new Map();      // id -> short title, for the loading label

function markThumb(id) {
  for (const im of document.querySelectorAll('#gallery img')) {
    const on = im.dataset.id === id;
    im.classList.toggle('on', on);
    if (on) im.scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'nearest' });
  }
}

// every image a scene needs, with the build stamp (a new build gets new URLs,
// so the browser never reuses old images)
function sceneFiles(info) {
  const v = '?v=' + (info.built || 0);
  const fs = info.water ? [info.water] : [];
  for (const p of info.plates) fs.push(p.color, p.depth);
  if (info.figures) fs.push(info.figures.color, info.figures.depth, info.figures.alpha);
  return fs.map((f) => f + v);
}

// download a painting before it is clicked (its thumbnail is hovered or
// touched, it is next in the strip, or, on a laptop, all of them one by one
// in the background), so the click itself is quick
const warmed = new Map();      // id -> Promise of true (downloaded) or false
function prefetch(id, priority, signal) {
  if (!id) return Promise.resolve(false);
  if (!warmed.has(id)) {
    const base = `./scenes/${id}/`;
    warmed.set(id, fetch(base + 'scene.json', { signal }).then((r) => r.json())
      .then((info) => Promise.all(sceneFiles(info).map((f) => getBlob(base + f, priority, signal))))
      .then(() => true, () => { warmed.delete(id); return false; }));
  }
  return warmed.get(id);
}
// one background download at a time; a click on another painting stops it,
// so it never slows down what the person asked for
let bg = null;                 // { id, ctrl }
function background(id) {
  if (warmed.has(id)) return warmed.get(id);
  const me = { id, ctrl: new AbortController() };
  bg = me;
  return prefetch(id, 'low', me.ctrl.signal).finally(() => { if (bg === me) bg = null; });
}
let busy = false;              // a painting is loading: background downloads wait
async function prefetchAll(ids) {
  if (navigator.connection && (navigator.connection.saveData || /2g|3g/.test(navigator.connection.effectiveType || ''))) return;
  const queue = [...ids], tries = new Map();
  while (queue.length) {
    while (busy || bg) await new Promise((r) => setTimeout(r, 250));
    const id = queue.shift();
    if (!(await background(id)) && (tries.get(id) || 0) < 2) { tries.set(id, (tries.get(id) || 0) + 1); queue.push(id); }
  }
}

async function loadScene(id) {
  const my = ++loadToken;      // a newer call makes this one stale
  busy = true;
  if (bg && bg.id !== id) bg.ctrl.abort();
  markThumb(id);               // show the click landed right away
  const later = setTimeout(() => {
    if (my !== loadToken) return;
    loadingEl.textContent = `Loading ${titles.get(id) || 'painting'}…`;
    loadingEl.classList.add('show');
  }, 150);
  try {
    await buildScene(id, my);
  } catch (e) {
    if (my !== loadToken) return;     // a newer click took over
    if (current) markThumb(current.id);
    throw e;
  } finally {
    clearTimeout(later);
    if (my === loadToken) { loadingEl.classList.remove('show'); busy = false; }
  }
}

async function buildScene(id, my) {
  const base = `./scenes/${id}/`;
  const info = await (await fetch(base + 'scene.json', { cache: 'no-store' })).json();
  const v = '?v=' + (info.built || 0);      // new build, new URLs: the browser must not reuse old images
  const aspect = info.width / info.height;
  // one vertex every ~2 image pixels (finer = smoother outlines, more triangles)
  const sx = Math.round(info.width / 2), sy = Math.round(info.height / 2);
  // all the images at once: one after another took 1 to 3 s per painting
  const f = info.figures;
  const [water, plateTex, figTex] = await Promise.all([
    info.water ? loadTex(base + info.water + v, false).catch(() => null) : null,
    Promise.all(info.plates.map((p) => Promise.all([loadTex(base + p.color + v, false), loadTex(base + p.depth + v, true)]))),
    f ? Promise.all([loadTex(base + f.color + v, false), loadTex(base + f.depth + v, true), loadTex(base + f.alpha + v, false)]) : null,
  ]);
  if (water) water.colorSpace = THREE.NoColorSpace;
  const geo = new THREE.PlaneGeometry(2, 2, sx, sy);
  const plates = [];
  for (let i = 0; i < info.plates.length; i++) {
    const [color, depth] = plateTex[i];
    const last = i === info.plates.length - 1;
    const mat = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG,
      uniforms: {
        uColor: { value: color }, uDepth: { value: depth }, uWater: { value: water },
        uHasWater: { value: water ? 1 : 0 }, uStreaks: { value: info.water_style === 'streaks' ? 1 : 0 }, uWaterOn: { value: 1 },
        uZFar: { value: zEff(info) }, uAspect: { value: aspect }, uT: { value: T },
        uTime: { value: 0 }, uDepthView: { value: 0 },
        uCutEdges: { value: last ? 0 : 1 },
        // a tall narrow scroll needs more paper to the sides, relative to its width
        uGrow: { value: last ? new THREE.Vector2(1.15 + 0.2 / Math.max(aspect, 0.25), 1.15 + 0.2 * Math.min(aspect, 2)) : new THREE.Vector2(1, 1) },
        uCells: { value: new THREE.Vector2(sx, sy) }, uEdgeTau: { value: info.edge_tau },
      },
    });
    mat.extensions = { derivatives: true };
    const mesh = new THREE.Mesh(geo, mat);
    mesh.frustumCulled = false;
    mesh.renderOrder = i;
    mesh.userData.last = last;
    plates.push(mesh);
  }
  if (info.figures) {
    // people and animals, cut out of the painting and built as their own
    // rounded shapes (pipeline/build_scene.py, figure_plate)
    const [color, depth, alpha] = figTex;
    const mat = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG, transparent: true,
      uniforms: {
        uColor: { value: color }, uDepth: { value: depth }, uAlpha: { value: alpha }, uFigure: { value: 1 },
        uWater: { value: null }, uHasWater: { value: 0 }, uStreaks: { value: 0 }, uWaterOn: { value: 0 },
        uZFar: { value: zEff(info) }, uAspect: { value: aspect }, uT: { value: T },
        uTime: { value: 0 }, uDepthView: { value: 0 }, uCutEdges: { value: 1 },
        uGrow: { value: new THREE.Vector2(1, 1) },
        uCells: { value: new THREE.Vector2(sx, sy) }, uEdgeTau: { value: info.edge_tau },
      },
    });
    mat.extensions = { derivatives: true };
    const mesh = new THREE.Mesh(geo, mat);
    mesh.frustumCulled = false;
    mesh.renderOrder = 50;
    mesh.userData.figure = true;
    plates.push(mesh);
  }
  if (my !== loadToken) {       // the user picked another painting while this one loaded
    for (const m of plates) { m.material.uniforms.uColor.value.dispose(); m.material.uniforms.uDepth.value.dispose(); if (m.material.uniforms.uAlpha) m.material.uniforms.uAlpha.value.dispose(); m.material.dispose(); }
    geo.dispose(); if (water) water.dispose();
    return;
  }
  if (current && current.water) current.water.dispose();
  if (current) for (const m of current.plates) {
    scene.remove(m); m.material.uniforms.uColor.value.dispose(); m.material.uniforms.uDepth.value.dispose(); if (m.material.uniforms.uAlpha) m.material.uniforms.uAlpha.value.dispose(); m.material.dispose();
  }
  if (current) current.plates[0].geometry.dispose();
  for (const m of plates) scene.add(m);
  current = { id, info, plates, aspect, water };
  setFrame(aspect);
  const m = info.meta || {};
  document.getElementById('title').textContent = (m.title || id).split(' (')[0];
  const sub = [m.artist, m.date, m.style].filter(Boolean).join(' · ');
  document.getElementById('sub').innerHTML = '';
  document.getElementById('sub').append(sub + (m.museum ? ' · ' : ''));
  if (m.museum) {
    const a = document.createElement('a'); a.href = m.object_url || '#'; a.target = '_blank'; a.rel = 'noopener';
    a.textContent = m.museum; document.getElementById('sub').append(a);
  }
  if (info.note) { const n = document.createElement('div'); n.textContent = info.note; n.style.marginTop = '6px'; document.getElementById('sub').append(n); }
  document.getElementById('bWater').style.display = water ? '' : 'none';
  resetView(); applyState(); resize();
  // on a phone or tablet (no background downloads) fetch just the next
  // painting in the strip, the likeliest next click
  const ims = [...document.querySelectorAll('#gallery img')];
  const k = ims.findIndex((im) => im.dataset.id === id);
  if (k >= 0 && !matchMedia('(pointer: fine)').matches) setTimeout(() => { if (!bg && !busy) background(ims[(k + 1) % ims.length].dataset.id); }, 800);
  history.replaceState(null, '', '#' + id);
}

// A mat with a window the shape of the painting, standing at the depth the
// camera turns around (so it barely moves on screen).  Near things bulge and far things slide at the page border when the
// camera moves; behind a fixed window the border stays a clean rectangle.
let frameMesh = null;
function setFrame(aspect) {
  if (frameMesh) { scene.remove(frameMesh); frameMesh.geometry.dispose(); frameMesh.material.dispose(); }
  const x1 = aspect * T * 0.985, y1 = T * 0.985, x0 = -x1, y0 = -y1, B = 40;
  const sh = new THREE.Shape([new THREE.Vector2(-B, -B), new THREE.Vector2(B, -B), new THREE.Vector2(B, B), new THREE.Vector2(-B, B)]);
  sh.holes.push(new THREE.Path([new THREE.Vector2(x0, y0), new THREE.Vector2(x0, y1), new THREE.Vector2(x1, y1), new THREE.Vector2(x1, y0)]));
  frameMesh = new THREE.Mesh(new THREE.ShapeGeometry(sh),
    new THREE.MeshBasicMaterial({ color: '#1d1a16', transparent: true, depthTest: false, depthWrite: false, side: THREE.DoubleSide }));
  frameMesh.renderOrder = 99; frameMesh.frustumCulled = false;
  scene.add(frameMesh);
}

function applyState() {
  if (!current) return;
  current.plates.forEach((m, i) => {
    const u = m.material.uniforms;
    u.uZFar.value = zEff(current.info); u.uDepthView.value = state.depthView ? 1 : 0;
    u.uWaterOn.value = state.water ? 1 : 0;
    m.material.wireframe = state.wire;
    m.visible = i === 0 || state.fill || !!m.userData.figure;
    // with "fill behind" off, plate 0 shows its holes (useful for the write-up)
    u.uCutEdges.value = (m.userData.last && state.fill) ? 0 : 1;
  });
  document.getElementById('depthVal').textContent = '×' + state.zFar.toFixed(1);
}

function resetView() { state.yaw = state.pitch = state.dolly = state.panX = state.panY = 0; }

function resize() {
  const w = stage.clientWidth, h = stage.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  // keep the whole painting in view at rest: widen the lens if the window is
  // narrower than the painting (the mesh itself always uses FOV)
  const a = current ? current.aspect : 1;
  const fit = Math.max(1, a / camera.aspect) * 1.04;
  camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(T * fit));
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);

function placeCamera() {
  // orbit around a pivot on the view axis, in the middle of the depth range
  const zf = zEff(current && current.info);
  const pivotZ = 2 * zf / (1 + zf);        // harmonic middle of 1..zFar
  const sway = state.sway ? 1 : 0;
  // Stepped in, the same turn uncovers more of what is behind things (they
  // are closer, so they slide further across the view), and the fill behind
  // them runs out.  So the turn shrinks with the step, to half at the closest.
  const lim = 1 - 0.5 * THREE.MathUtils.clamp(state.dolly / 0.6, 0, 1);
  const yaw = state.yaw * lim + sway * 0.06 * Math.sin(state.t * 0.45);
  const pitch = state.pitch * lim + sway * 0.03 * Math.sin(state.t * 0.31 + 1.0);
  const r = pivotZ - state.dolly;
  const pivot = new THREE.Vector3(state.panX, state.panY, -pivotZ);
  if (frameMesh) { frameMesh.position.z = -pivotZ; frameMesh.scale.set(pivotZ, pivotZ, 1); }
  camera.position.set(pivot.x + r * Math.sin(yaw) * Math.cos(pitch), pivot.y + r * Math.sin(pitch),
    pivot.z + r * Math.cos(yaw) * Math.cos(pitch));
  camera.lookAt(pivot);
}

// input
let drag = null;
const cv = renderer.domElement;
cv.addEventListener('pointerdown', (e) => { drag = { x: e.clientX, y: e.clientY, yaw: state.yaw, pitch: state.pitch }; cv.setPointerCapture(e.pointerId); });
cv.addEventListener('pointermove', (e) => {
  if (!drag) return;
  state.yaw = THREE.MathUtils.clamp(drag.yaw - (e.clientX - drag.x) * 0.0025, -0.2, 0.2);
  state.pitch = THREE.MathUtils.clamp(drag.pitch + (e.clientY - drag.y) * 0.0025, -0.14, 0.14);
});
cv.addEventListener('pointerup', () => { drag = null; });
cv.addEventListener('wheel', (e) => {
  e.preventDefault();
  state.dolly = THREE.MathUtils.clamp(state.dolly - e.deltaY * 0.0012, -0.6, 0.6);
}, { passive: false });
const keys = new Set();
window.addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.target.tagName === 'INPUT') return;
  keys.add(e.key.toLowerCase());
});
window.addEventListener('blur', () => keys.clear());
window.addEventListener('keyup', (e) => keys.delete(e.key.toLowerCase()));
function moveKeys(dt) {
  const s = 0.5 * dt;
  if (keys.has('w') || keys.has('arrowup')) state.dolly = Math.min(0.6, state.dolly + s);
  if (keys.has('s') || keys.has('arrowdown')) state.dolly = Math.max(-0.6, state.dolly - s);
  if (keys.has('a') || keys.has('arrowleft')) state.panX = Math.max(-0.5, state.panX - s);
  if (keys.has('d') || keys.has('arrowright')) state.panX = Math.min(0.5, state.panX + s);
  if (keys.has('q')) state.panY = Math.min(0.5, state.panY + s);
  if (keys.has('e')) state.panY = Math.max(-0.5, state.panY - s);
}

const toggle = (id, key) => {
  const b = document.getElementById(id);
  b.addEventListener('click', () => { state[key] = !state[key]; b.classList.toggle('on', state[key]); applyState(); });
};
toggle('bSway', 'sway'); toggle('bWater', 'water'); toggle('bDepth', 'depthView'); toggle('bWire', 'wire'); toggle('bFill', 'fill');
document.getElementById('bReset').addEventListener('click', resetView);

// Journey: walk through the paintings in the order pipeline/evaluate.py found
// (each one followed by its most similar neighbor), stepping slowly into each
// and cross-fading to the next.
let journey = null, jIndex = 0, jT = 0, jBusy = false;
function stopJourney() { journey = null; document.getElementById('bJourney').classList.remove('on'); }
const STAY = 9;      // seconds per painting
document.getElementById('bJourney').addEventListener('click', async (e) => {
  if (journey) { journey = null; e.target.classList.remove('on'); return; }
  journey = await (await fetch('./scenes/journey.json')).json();
  jIndex = Math.max(0, journey.findIndex((p) => p.id === current.info.id)); jT = 0;
  resetView(); e.target.classList.add('on');
});
async function journeyStep(dt) {
  if (!journey || jBusy) return;
  jT += dt;
  state.dolly = 0.45 * Math.min(1, jT / STAY);
  if (jT < STAY) return;
  jBusy = true;
  cv.style.transition = 'opacity 1.2s'; cv.style.opacity = 0;
  await new Promise((r) => setTimeout(r, 1200));
  try {
    if (journey) { jIndex = (jIndex + 1) % journey.length; await loadScene(journey[jIndex].id); }
  } catch (err) { console.error('journey: could not load', err); }
  finally { cv.style.opacity = 1; jT = 0; jBusy = false; }
}
document.getElementById('depth').addEventListener('input', (e) => { state.zFar = +e.target.value; applyState(); });
document.getElementById('speed').addEventListener('input', (e) => { state.speed = +e.target.value; });

let last = performance.now(), waterT = 0;
function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  state.t += dt; waterT += dt * state.speed * 0.35;
  moveKeys(dt); journeyStep(dt);
  if (current) {
    for (const m of current.plates) m.material.uniforms.uTime.value = waterT;
    placeCamera();
    renderer.render(scene, camera);
  }
  requestAnimationFrame(frame);
}

// for screenshots and tests: window.viewer.set({yaw: 0.3, sway: false})
window.viewer = { state, scene, set(o) { Object.assign(state, o); applyState(); }, loadScene, ready: false };

(async function start() {
  const index = await (await fetch('./scenes/index.json')).json();
  const gal = document.getElementById('gallery');
  // a mouse wheel scrolls the strip sideways when it is wider than the window
  gal.addEventListener('wheel', (e) => {
    if (gal.scrollWidth <= gal.clientWidth || Math.abs(e.deltaX) > Math.abs(e.deltaY)) return;
    gal.scrollLeft += e.deltaY; e.preventDefault();
  }, { passive: false });
  for (const p of index) {
    const im = document.createElement('img');
    im.src = `./scenes/${p.id}/thumb.jpg`; im.alt = p.title; im.title = p.title; im.dataset.id = p.id; im.loading = 'lazy';
    im.addEventListener('click', () => { stopJourney(); loadScene(p.id); });
    im.addEventListener('pointerenter', () => prefetch(p.id));
    im.addEventListener('touchstart', () => prefetch(p.id), { passive: true });
    titles.set(p.id, p.title.split(' (')[0].split(', from')[0]);
    gal.appendChild(im);
  }
  const want = location.hash.slice(1);
  const bg = new THREE.Color('#1d1a16'); scene.background = bg;
  const first = index.find((p) => p.id === want) ? want : index[0].id;
  await loadScene(first);
  window.viewer.ready = true;
  // with a mouse (a laptop, not a phone) fetch every other painting in the
  // background, in strip order from the one shown, so every click is quick
  if (matchMedia('(pointer: fine)').matches && !navigator.webdriver) {
    const k = index.findIndex((p) => p.id === first);
    setTimeout(() => prefetchAll([...index.slice(k + 1), ...index.slice(0, k)].map((p) => p.id)), 1500);
  }
  requestAnimationFrame(frame);
})();
