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

const state = { zFar: 1.8, mat: true, sway: true, water: true, depthView: false, wire: false, fill: true,
  speed: 1, yaw: 0, pitch: 0, dolly: 0, panX: 0, panY: 0, t: 0,
  // walk mode (see "Walking"): the camera at wx, wy, wz in the level world,
  // looking wyaw/wpitch, with a lens of wfov degrees
  walk: false, stage: true, wx: 0, wy: 0, wz: 0, wyaw: 0, wpitch: 0, wfov: 40 };
let current = null;      // { info, plates: [mesh], aspect }

const VERT = /* glsl */`
  uniform sampler2D uDepth;
  uniform float uZFar, uAspect, uT;
  uniform vec2 uGrow;
  uniform float uWalk, uLayer;
  uniform vec3 uGnd, uObl;
  uniform sampler2D uOff, uWalkMap;
  uniform float uHasMap;
  uniform vec3 uP0, uP1;
  uniform float uStage;
  varying vec2 vUv;
  varying vec2 vOut;
  varying vec2 vG;
  varying float vNear;
  varying float vDist;
  varying float vRow, vUp;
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
    vG = g;
    vOut = abs(g - vUv) / max(uGrow - 1.0, vec2(1e-4)) * 2.0;
    vNear = nearAt(vUv);
    float z = 1.0 / (vNear * (1.0 - 1.0 / uZFar) + 1.0 / uZFar);
    vec2 n = g * 2.0 - 1.0;
    vec3 p = vec3(n.x * z * uT * uAspect, n.y * z * uT, -z);
    vRow = 0.0; vUp = 0.0;
    if (uWalk > 0.5) {
      // the level world (see "Walking" in the script): the row of the ground at
      // this depth is the foot (the fitted plane's row, moved by the ground's
      // own offset from the plane around here); what is above it stands
      float foot;
      if (uStage > 1.5) {
        // the stage set's floor (pipeline/stage.py): everything lies flat
        foot = n.y;
      } else if (uStage > 0.5) {
        // the stage set's walls and cutouts: stage.png holds the foot row itself
        vec4 w = texture2D(uWalkMap, vUv);
        foot = (w.r * 255.0 * 256.0 + w.g * 255.0) / 65535.0 * 8.0 - 4.0;
      } else if (uHasMap > 0.5) {
        // pipeline/walk_geometry.py: the ground's row for this depth and
        // column, plus the offset it worked out (standing pieces: to the
        // piece's foot in this column; lying: to the pixel's own row)
        vec4 w = texture2D(uWalkMap, vUv);
        float off = (w.r * 255.0 * 256.0 + w.g * 255.0) / 65535.0 * 8.0 - 4.0;
        foot = uP0.x + uP0.y * vNear + uP0.z * vNear * vNear + uP1.x * n.x + uP1.y * n.x * vNear + off;
      } else {
        foot = (uGnd.x + uGnd.y * z + uGnd.z * p.x) / (z * uT) + texture2D(uOff, vUv).r;
      }
      float up = max(0.0, n.y - foot - uObl.z);
      float row = n.y - up;
      p = vec3(n.x * uT * uAspect, up * uT / uObl.y, -(row + 1.0) * uT / uObl.x);
      // Everything lying flat lies on the same plane, whatever its depth, so
      // the fill behind (the next plates) would lie exactly on the painting's
      // ground, and, drawn later, cover it with its blur.  Each plate behind
      // goes a hair lower.
      p.y -= uLayer * 0.0012;
      vRow = row; vUp = up;
    }
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    vDist = length(mv.xyz);
    gl_Position = projectionMatrix * mv;
  }`;

const FRAG = /* glsl */`
  uniform sampler2D uColor, uWater, uDepth, uAlpha;
  uniform float uStreaks, uFigure, uAspect;
  uniform float uTime, uHasWater, uDepthView, uCutEdges, uEdgeTau, uWaterOn;
  uniform vec2 uCells, uFade;
  uniform vec3 uEdgeCol;
  varying vec2 vUv;
  varying vec2 vOut;
  varying vec2 vG;
  varying float vNear;
  varying float vDist;
  varying float vRow, vUp;
  uniform float uWalk;
  uniform sampler2D uWalkMap;
  uniform float uStageMask;
  vec3 inferno(float t) {
    return clamp(vec3(1.6 * t + 0.5 * sin(3.14 * t) * 0.3, 1.25 * t * t, 0.55 * sin(3.14 * t) + t * t * t * 0.6), 0.0, 1.0);
  }
  float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
  }
  void main() {
    // The stage set: plate 0 keeps only what stands (stage.png B: 128 a
    // cutout, 255 a wall), the floor drops the walls (behind them is nothing)
    if (uStageMask > 0.5) {
      float cls = texture2D(uWalkMap, vUv).b;
      if (uStageMask < 1.5 ? cls < 0.25 : cls > 0.75) discard;
    }
    // Walking: whatever comes within uFade.y of the camera thins out (a
    // screen-door dither, so no sorting of see-through layers) and is gone
    // by uFade.x, so you pass through a tree instead of filling the screen with it.
    if (uFade.y > 0.0) {
      float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
      if (ign >= smoothstep(uFade.x, uFade.y, vDist)) discard;
    }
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
    if (uWalk > 0.5) {
      // the level world has jumps of its own: where a pixel that stands meets
      // one that lies, the two are far apart (its foot is some rows lower) and
      // the triangle between them is a long sheet.  Same test as above, on how
      // fast the row and the height change per grid cell.
      vec2 gx = dFdx(vUv), gy = dFdy(vUv);
      float det = gx.x * gy.y - gy.x * gx.y;
      if (abs(det) > 1e-12) {
        vec2 dr = vec2(dFdx(vRow) * gy.y - dFdy(vRow) * gx.y, dFdy(vRow) * gx.x - dFdx(vRow) * gy.x) / det;
        vec2 du = vec2(dFdx(vUp) * gy.y - dFdy(vUp) * gx.y, dFdy(vUp) * gx.x - dFdx(vUp) * gy.x) / det;
        if (max(length(dr / uCells), length(du / uCells)) > 12.0 / uCells.y) discard;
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
      // past the page edge: the picture mirrored at its edge, a little soft
      // (bias 1.5: a smaller mip level).  The edge color smeared outward
      // read as a blur; a mirror carries the painting's own texture on.
      col = texture2D(uColor, 1.0 - abs(1.0 - abs(vG)), 1.5).rgb;
    }
    if (uDepthView > 0.5) col = inferno(vNear);
    // past the page edge (backdrop only): fade to the page color
    col = mix(col, uEdgeCol, smoothstep(0.75, 1.0, max(vOut.x, vOut.y)));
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
  if (info.figures && info.figures.cards) fs.push(info.figures.ids, info.figures.rest_alpha);
  if (info.walk) fs.push(info.walk.map);
  if (info.stage) fs.push(info.stage.map, info.stage.floor);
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
    f ? Promise.all([loadTex(base + f.color + v, false), loadTex(base + f.depth + v, true), loadTex(base + f.alpha + v, false),
      f.cards ? loadTex(base + f.ids + v, true) : null, f.cards ? loadTex(base + f.rest_alpha + v, false) : null]) : null,
  ]);
  const walkMap = info.walk ? await loadTex(base + info.walk.map + v, true).catch(() => null) : null;
  // the stage set (pipeline/stage.py): where walls and cutouts stand, and the floor under the cutouts
  const stageTex = info.stage ? await Promise.all([loadTex(base + info.stage.map + v, true), loadTex(base + info.stage.floor + v, false)]).catch(() => null) : null;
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
        uCells: { value: new THREE.Vector2(sx, sy) }, uEdgeTau: { value: info.edge_tau }, uFade: { value: new THREE.Vector2(0, 0) }, uEdgeCol: { value: new THREE.Color(0.114, 0.102, 0.086) },
        uWalk: { value: 0 }, uGnd: { value: new THREE.Vector3() }, uObl: { value: new THREE.Vector3(Math.sin(ELEV), Math.cos(ELEV), 0) }, uOff: { value: null }, uWalkMap: { value: null }, uHasMap: { value: 0 }, uP0: { value: new THREE.Vector3() }, uP1: { value: new THREE.Vector3() }, uLayer: { value: i }, uStage: { value: 0 }, uStageMask: { value: 0 },
      },
    });
    mat.extensions = { derivatives: true };
    const mesh = new THREE.Mesh(geo, mat);
    mesh.frustumCulled = false;
    mesh.renderOrder = i;
    mesh.userData.last = last;
    mesh.userData.color = color; mesh.userData.grow = mat.uniforms.uGrow.value.clone();
    plates.push(mesh);
  }
  if (info.figures) {
    // people and animals, cut out of the painting and built as their own
    // rounded shapes (pipeline/build_scene.py, figure_plate)
    const [color, depth, alpha] = figTex;
    if (figTex[3]) { var cards = makeCards(info, color, figTex[3], alpha), restAlpha = figTex[4]; }
    const mat = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG, transparent: true,
      uniforms: {
        uColor: { value: color }, uDepth: { value: depth }, uAlpha: { value: alpha }, uFigure: { value: 1 },
        uWater: { value: null }, uHasWater: { value: 0 }, uStreaks: { value: 0 }, uWaterOn: { value: 0 },
        uZFar: { value: zEff(info) }, uAspect: { value: aspect }, uT: { value: T },
        uTime: { value: 0 }, uDepthView: { value: 0 }, uCutEdges: { value: 1 },
        uGrow: { value: new THREE.Vector2(1, 1) },
        uCells: { value: new THREE.Vector2(sx, sy) }, uEdgeTau: { value: info.edge_tau }, uFade: { value: new THREE.Vector2(0, 0) }, uEdgeCol: { value: new THREE.Color(0.114, 0.102, 0.086) },
        uWalk: { value: 0 }, uGnd: { value: new THREE.Vector3() }, uObl: { value: new THREE.Vector3(Math.sin(ELEV), Math.cos(ELEV), 0) }, uOff: { value: null }, uWalkMap: { value: null }, uHasMap: { value: 0 }, uP0: { value: new THREE.Vector3() }, uP1: { value: new THREE.Vector3() }, uLayer: { value: -0.5 }, uStage: { value: 0 }, uStageMask: { value: 0 },
      },
    });
    mat.extensions = { derivatives: true };
    const mesh = new THREE.Mesh(geo, mat);
    mesh.frustumCulled = false;
    mesh.renderOrder = 50;
    mesh.userData.figure = true;
    mesh.userData.alpha = alpha; mesh.userData.restAlpha = restAlpha || null;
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
  if (current && current.cards) for (const m of current.cards) { scene.remove(m); m.geometry.dispose(); m.material.dispose(); }
  if (current && current.sky) { scene.remove(current.sky); current.sky.geometry.dispose(); current.sky.material.dispose(); }
  if (current && current.restAlpha) current.restAlpha.dispose();
  if (current && current.ground.off) current.ground.off.tex.dispose();
  if (current && current.walkMap) current.walkMap.dispose();
  if (current && current.stage) { current.stage.map.dispose(); current.stage.floor.dispose(); }
  for (const m of plates) scene.add(m);
  const sky = makeSky(plateTex[0][0].image);
  scene.add(sky);
  if (typeof cards !== 'undefined' && cards) for (const m of cards) scene.add(m);
  current = { id, info, plates, aspect, water, walkMap, stage: stageTex ? { map: stageTex[0], floor: stageTex[1] } : null, ground: { ...groundSamples(plateTex[0][1].image), depthImg: plateTex[0][1].image, waterImg: water ? water.image : null }, sky,
    cards: (typeof cards !== 'undefined' && cards) || null, restAlpha: (typeof restAlpha !== 'undefined' && restAlpha) || null,
    idsCPU: figTex && figTex[3] ? imageSamples(figTex[3].image, 1024) : null };
  if (current.cards) {
    // a person's eye height: most of the height of a typical person, standing
    const hs = current.cards.filter((m) => /person|man|woman|boy|girl|figure/.test(m.userData.card.label))
      .map((m) => m.userData.height).sort((x, y) => x - y);
    EYE = hs.length ? THREE.MathUtils.clamp(0.85 * hs[Math.floor(hs.length / 2)], 0.02, 0.2) : 0.08;
  } else EYE = 0.08;
  setFrame();
  document.getElementById('bMat').style.display = info.window ? '' : 'none';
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
  document.getElementById('bStage').style.display = current.stage ? '' : 'none';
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
// A painting imagined wider (pipeline/expand.py) has the original's place in
// scene.json "window" (left top right bottom, fractions): the mat's window goes
// there, so at rest it looks like the painting and the imagined part slides
// into view behind the window as the camera turns.  "Window" off: the whole picture.
function windowRect() {
  return (current && current.info.window && state.mat) ? current.info.window : [0, 0, 1, 1];
}
let frameMesh = null;
function setFrame() {
  if (frameMesh) { scene.remove(frameMesh); frameMesh.geometry.dispose(); frameMesh.material.dispose(); }
  const a = current ? current.aspect : 1, [u0, v0, u1, v1] = windowRect();
  // window corners at unit depth, in the mesh's coordinates (image top = +y), pulled in 1.5% around its middle
  const cx = (u0 + u1 - 1) * a * T, cy = (1 - v0 - v1) * T, hx = (u1 - u0) * a * T * 0.985, hy = (v1 - v0) * T * 0.985;
  const x0 = cx - hx, x1 = cx + hx, y0 = cy - hy, y1 = cy + hy, B = 40;
  const sh = new THREE.Shape([new THREE.Vector2(-B, -B), new THREE.Vector2(B, -B), new THREE.Vector2(B, B), new THREE.Vector2(-B, B)]);
  sh.holes.push(new THREE.Path([new THREE.Vector2(x0, y0), new THREE.Vector2(x0, y1), new THREE.Vector2(x1, y1), new THREE.Vector2(x1, y0)]));
  frameMesh = new THREE.Mesh(new THREE.ShapeGeometry(sh),
    new THREE.MeshBasicMaterial({ color: '#1d1a16', transparent: true, depthTest: false, depthWrite: false, side: THREE.DoubleSide }));
  frameMesh.renderOrder = 99; frameMesh.frustumCulled = false;
  scene.add(frameMesh);
}

// Walking needs to know where the ground is.  Read plate 0's depth on a
// coarse grid (nearest pixel: the depth is packed into two bytes and must not
// be blended), and fit a plane  y = g0 + g1 * z + g2 * x  to the points.
// Trees, roofs and people stand up from the ground, so after the first fit
// only the points near or below the plane are kept, twice: the lower envelope.
function groundSamples(img) {
  const W = 96, H = Math.max(8, Math.round(96 * img.height / img.width));
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  const g = c.getContext('2d', { willReadFrequently: true }); g.imageSmoothingEnabled = false;
  g.drawImage(img, 0, 0, W, H);
  const d = g.getImageData(0, 0, W, H).data, out = [];
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    const k = 4 * (j * W + i);
    out.push([(i + 0.5) / W * 2 - 1, 1 - (j + 0.5) / H * 2, (d[k] * 256 + d[k + 1]) / 65535]);
  }
  return { pts: out, fit: null, zf: 0 };
}
function solve3(A, b) {      // 3x3 linear system, Cramer's rule
  const det = (m) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  const D = det(A);
  return [0, 1, 2].map((c) => det(A.map((row, r) => row.map((v, k) => (k === c ? b[r] : v)))) / D);
}
function groundFit() {
  const G = current.ground, zf = zEff(current.info);
  if (G.fit && G.zf === zf) return G.fit;
  const a = current.aspect;
  const P = G.pts.map(([nx, ny, near]) => {
    const z = 1 / (near * (1 - 1 / zf) + 1 / zf);
    return [nx * z * T * a, ny * z * T, z];
  });
  let keep = P, fit = [0, 0, 0];
  for (let it = 0; it < 3; it++) {
    const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], b = [0, 0, 0];
    for (const [x, y, z] of keep) {
      const r = [1, z, x];
      for (let i = 0; i < 3; i++) { b[i] += r[i] * y; for (let k = 0; k < 3; k++) A[i][k] += r[i] * r[k]; }
    }
    fit = solve3(A, b);
    const res = P.map(([x, y, z]) => y - (fit[0] + fit[1] * z + fit[2] * x));
    const sd = Math.sqrt(res.reduce((s, r) => s + r * r, 0) / res.length);
    keep = P.filter((_, i) => res[i] < 0.3 * sd);
  }
  G.fit = fit; G.zf = zf;
  return fit;
}
const groundY = (f, x, z) => f[0] + f[1] * z + f[2] * x;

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
    // walking: things thin out from 0.22 away and are gone at 0.07 (the
    // painting starts 1 away; the backdrop never fades, so there is no hole)
    u.uFade.value.set(0.6 * EYE, (state.walk && !m.userData.last) ? 1.8 * EYE : 0);
    u.uWalk.value = state.walk ? 1 : 0;
    if (state.walk && current.walkMap) {
      const c = current.info.walk.ground;
      u.uHasMap.value = 1; u.uWalkMap.value = current.walkMap; u.uP0.value.set(c[0], c[1], c[2]); u.uP1.value.set(c[3], c[4], 0); u.uObl.value.z = 0.004;
    } else if (state.walk) { const wg = walkGround(), off = walkOffsets(); u.uHasMap.value = 0; u.uGnd.value.set(...wg.g); u.uObl.value.z = OFF_EPS; u.uOff.value = off.tex; }
    u.uEdgeCol.value.set(0.114, 0.102, 0.086);
    if (state.walk && current.sky) u.uEdgeCol.value.setRGB(...current.sky.userData.haze.toArray());
    // walking, the figures that are cards stand up by themselves: the plate keeps the rest
    if (m.userData.figure && m.userData.restAlpha) u.uAlpha.value = state.walk ? m.userData.restAlpha : m.userData.alpha;
    // the stage set: plate 0 is the walls and cutouts, the backdrop plate is
    // the floor (with the cutouts repainted), the fill plates are not needed
    // (no surface is torn open), and the figures left in the plate lie flat
    u.uStage.value = 0; u.uStageMask.value = 0;
    if (!m.userData.figure) { u.uColor.value = m.userData.color; u.uGrow.value.copy(m.userData.grow); }
    if (stageOn()) {
      u.uObl.value.z = 0.004; u.uCutEdges.value = 0;
      if (m.userData.figure) u.uStage.value = 2;
      else if (i === 0) { u.uStage.value = 1; u.uStageMask.value = 1; u.uWalkMap.value = current.stage.map; }
      else if (m.userData.last) { u.uStage.value = 2; u.uStageMask.value = 2; u.uWalkMap.value = current.stage.map; u.uColor.value = current.stage.floor; }
      else m.visible = false;
    }
  });
  if (current.cards) for (const m of current.cards) { m.visible = state.walk; m.material.uniforms.uFade.value.set(0.6 * EYE, 1.8 * EYE); }
  if (current.sky) current.sky.visible = state.walk;
  if (frameMesh) frameMesh.visible = !state.walk;
  document.getElementById('depthVal').textContent = '×' + state.zFar.toFixed(1);
}

function resetView() { state.yaw = state.pitch = state.dolly = state.panX = state.panY = 0; glide = null; if (state.walk && current) { Object.assign(state, (({ x, y, z, yaw, pitch, fov }) => ({ wx: x, wy: y, wz: z, wyaw: yaw, wpitch: pitch, wfov: fov }))(paintingPose())); glideTo(standPose(), 2.6, 0.8); } }

function resize() {
  const w = stage.clientWidth, h = stage.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  // keep the whole painting in view at rest: widen the lens if the window is
  // narrower than the painting (the mesh itself always uses FOV).  For an
  // imagined-wider painting "the painting" is the mat's window (it is centered).
  // walking: always the original painting's framing (the mat is off, the
  // imagined part is around you, and you turn to see it)
  const [u0, v0, u1, v1] = state.walk ? ((current && current.info.window) || [0, 0, 1, 1]) : windowRect();
  const a = (current ? current.aspect : 1) * (u1 - u0) / (v1 - v0);
  const fit = Math.max(1, a / camera.aspect) * 1.04;
  let tv = T * (v1 - v0) * fit;
  if (!state.walk) camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(tv));
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);

// Walking, Street View style.
//
// The orbit view keeps the painting a relief: every pixel at its depth along
// its line of sight from where it was painted.  Seen from a person's height
// that relief is a wall in front of you, not a world with a floor.  These
// paintings are drawn in oblique parallel projection, the old convention
// where higher on the page is farther away and nothing shrinks with distance.
// So walking happens in a level world rebuilt that way (Tour Into the Picture,
// Horry et al. 1997, with the depth deciding what stands up):
//   - the ground is the plane Y = 0.  A pixel on the ground lies at forward
//     distance D = (row + 1) T / sin(ELEV): higher on the page, farther.
//   - a pixel that stands (a tree, a roof, the far hills and the sky) is at
//     the depth of the ground some rows lower: that row is its foot.  It
//     stands there, (its row - foot row) T / cos(ELEV) tall.  The foot row
//     comes from a plane fitted to the relief (walkGround): the ground's row
//     at the pixel's depth.
//   - figures (pipeline/figure_cards.py) are upright cards at their feet,
//     their painted height / cos(ELEV) tall, facing you.
// Seen from far away, looking down at ELEV with a long lens, that world looks
// exactly like the painting.  Walking starts there and glides down to stand
// at a person's height (EYE).  Click a figure to go and stand in front of it,
// the ground to go there.  W/S A/D walk, Q/E rise and sink, drag to look.
const ELEV = THREE.MathUtils.degToRad(35);      // how high the painter looked down from
// the walk is a stage set (pipeline/stage.py) when the scene has one and "Stage" is on
function stageOn() { return !!(state.walk && state.stage && current && current.stage); }
// where a figure card stands: on the floor at its feet, or, in the stage set,
// on the wall its feet are on (lifted to where it is painted on that wall)
function cardFoot(m) { return (stageOn() && m.userData.footStage) || m.userData.foot; }
let EYE = 0.08;
// the ground in the relief: y = g0 + g1 z + g2 x, fitted through the middle of
// the points (not their lower envelope, or everything stands), weighted so the
// residual is in image units; sd = how far ground pixels scatter around it
function walkGround() {
  const G = current.ground, zf = zEff(current.info);
  if (G.wg && G.wg.zf === zf) return G.wg;
  const a = current.aspect;
  const P = G.pts.map(([nx, ny, near]) => { const z = 1 / (near * (1 - 1 / zf) + 1 / zf); return [nx * z * T * a, ny * z * T, z]; });
  let keep = P, fit = [0, 0, 0], sd = 1;
  for (let it = 0; it < 4; it++) {
    const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], b = [0, 0, 0];
    for (const [x, y, z] of keep) {
      const r = [1, z, x], w = 1 / (z * z);
      for (let i = 0; i < 3; i++) { b[i] += w * r[i] * y; for (let k = 0; k < 3; k++) A[i][k] += w * r[i] * r[k]; }
    }
    fit = solve3(A, b);
    const res = P.map(([x, y, z]) => (y - (fit[0] + fit[1] * z + fit[2] * x)) / (z * T));
    const kept = keep === P ? res : res.filter((_, i) => keepIdx.has(i));
    sd = Math.sqrt(kept.reduce((s, r) => s + r * r, 0) / kept.length);
    var keepIdx = new Set(res.map((r, i) => (Math.abs(r) < 1.5 * sd ? i : -1)).filter((i) => i >= 0));
    keep = P.filter((_, i) => keepIdx.has(i));
  }
  G.wg = { zf, g: fit, eps: 1.2 * sd };
  return G.wg;
}
// The plane is only the ground on average.  Around each pixel, the ground's
// own offset from it (in rows): a low percentile (OFF_P) of how far the
// pixels there are above the plane's row for their depth, so a pixel stands
// only if it is above the ground around it (a clump of trees on a rise, a
// bush on a bank) and a hill that the plane cuts through is ground.  Going
// up the page the offset may climb only OFF_SLOPE rows per row: what climbs
// faster (the face of a tree, a cliff) is not ground and stands.  A
// waterfall (water.png) does not climb at all: the model reads a fall as a
// slope going away, and it stands from its foot instead.
const OFF_P = 0.3, OFF_SLOPE = 0.35, OFF_EPS = 0.02;
// the same for the stage set: stage.png has the foot row itself
function stageStand() {
  const G = current.ground;
  if (G.stageStand) return G.stageStand;
  const a = current.aspect, W = a >= 1 ? 200 : Math.max(16, Math.round(300 * a));
  const M = imageSamples(current.stage.map.image, W), out = [];
  for (let j = 0; j < M.H; j++) for (let i = 0; i < W; i++) {
    const k = 4 * (j * W + i);
    if (M.data[k + 2] < 64) continue;
    const foot = (M.data[k] * 256 + M.data[k + 1]) / 65535 * 8 - 4;
    const nx = (i + 0.5) / W * 2 - 1, ny = 1 - (j + 0.5) / M.H * 2, up = ny - foot;
    if (up > 0.004) out.push(nx * T * a, up * T / C, -(foot + 1) * T / S);
  }
  return (G.stageStand = out);
}
// where the standing pixels end up (as the vertex shader places them),
// coarse, for clicks: from walk.png when the scene has one
function walkStand() {
  if (stageOn()) return stageStand();
  if (!current.walkMap) return walkOffsets().stand;
  const G = current.ground;
  if (G.mapStand) return G.mapStand;
  const a = current.aspect, c = current.info.walk.ground, W = a >= 1 ? 200 : Math.max(16, Math.round(300 * a));
  const M = imageSamples(current.walkMap.image, W), D = imageSamples(G.depthImg, W), H = Math.min(M.H, D.H), out = [];
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    const k = 4 * (j * W + i);
    const off = (M.data[k] * 256 + M.data[k + 1]) / 65535 * 8 - 4, n = (D.data[k] * 256 + D.data[k + 1]) / 65535;
    const nx = (i + 0.5) / W * 2 - 1, ny = 1 - (j + 0.5) / H * 2;
    const up = ny - (c[0] + c[1] * n + c[2] * n * n + c[3] * nx + c[4] * nx * n + off);
    if (up > 0.004) out.push(nx * T * a, up * T / C, -(ny - up + 1) * T / S);
  }
  G.mapStand = new Float32Array(out);
  return G.mapStand;
}
function walkOffsets() {
  const G = current.ground, wg = walkGround();
  if (G.off && G.off.wg === wg) return G.off;
  if (G.off) G.off.tex.dispose();
  const a = current.aspect, zf = wg.zf, [g0, g1, g2] = wg.g;
  const W = a >= 1 ? 160 : Math.max(16, Math.round(240 * a));
  const D = imageSamples(G.depthImg, W), H = D.H;
  const Wt = G.waterImg ? imageSamples(G.waterImg, W) : null;
  const ss = (e0, e1, x) => { const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0))); return t * t * (3 - 2 * t); };
  const r = new Float32Array(W * H);
  let fall = new Float32Array(W * H);
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    const k = j * W + i, near = (D.data[4 * k] * 256 + D.data[4 * k + 1]) / 65535;
    const z = 1 / (near * (1 - 1 / zf) + 1 / zf), nx = (i + 0.5) / W * 2 - 1, ny = 1 - (j + 0.5) / H * 2;
    r[k] = ny - (g0 + g1 * z + g2 * nx * z * T * a) / (z * T);
    if (Wt) {
      const fx = Wt.data[4 * k + 1] / 255 * 2 - 1, fy = Wt.data[4 * k + 2] / 255 * 2 - 1;
      fall[k] = ss(0.45, 0.85, Wt.data[4 * k] / 255) * ss(0.6, 0.9, Math.hypot(fx, fy)) > 0.5 ? 1 : 0;
    }
  }
  // the low percentile around each pixel
  const ry = Math.max(1, Math.floor(0.03 * H)), rx = Math.max(1, Math.floor(0.04 * W));
  let o = new Float32Array(W * H);
  const win = new Float32Array((2 * ry + 1) * (2 * rx + 1));
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    let n = 0;
    for (let y = Math.max(0, j - ry); y <= Math.min(H - 1, j + ry); y++)
      for (let x = Math.max(0, i - rx); x <= Math.min(W - 1, i + rx); x++) win[n++] = r[y * W + x];
    const v = win.subarray(0, n).sort();
    o[j * W + i] = v[Math.floor(OFF_P * (n - 1))];
  }
  o = blur2(o, W, H, 2, 1.5);
  // The waterfall: water.png marks the light ribbons of a fall, not the dark
  // between them, so the mask is softened, and its gaps up a column closed
  // (else the fall restarts its foot partway up, in stripes).  Each column
  // of it stands from one foot, the fall's lowest row there (smoothed across
  // columns, or the wall's foot is ragged in depth), whatever its depth says.
  fall = blur2(fall, W, H, 2.5, 2.5);
  const isF = new Uint8Array(W * H);
  for (let k = 0; k < W * H; k++) isF[k] = fall[k] > 0.25 ? 1 : 0;
  const h = Math.max(1, Math.floor(0.1 * H)), grown = new Uint8Array(W * H), closed = new Uint8Array(W * H);
  for (let i = 0; i < W; i++) for (let j = 0; j < H; j++) {
    let any = 0;
    for (let y = Math.max(0, j - h); y <= Math.min(H - 1, j + h) && !any; y++) any = isF[y * W + i];
    grown[j * W + i] = any;
  }
  for (let i = 0; i < W; i++) for (let j = 0; j < H; j++) {
    let all = 1;
    for (let y = j - h; y <= j + h && all; y++) if (y >= 0 && y < H) all = grown[y * W + i];
    closed[j * W + i] = all;
  }
  const base = new Float32Array(W).fill(-1);
  for (let i = 0; i < W; i++) for (let j = H - 1; j >= 0; j--) if (closed[j * W + i]) { base[i] = j; break; }
  // a median over 11 columns, then a Gaussian over the fall's columns
  const med = new Float32Array(W).fill(-1), footRow = new Float32Array(W).fill(-1);
  for (let i = 0; i < W; i++) {
    if (base[i] < 0) continue;
    const nb = [];
    for (let x = Math.max(0, i - 5); x <= Math.min(W - 1, i + 5); x++) if (base[x] >= 0) nb.push(base[x]);
    nb.sort((p, q) => p - q);
    med[i] = nb[nb.length >> 1];
  }
  for (let i = 0; i < W; i++) {
    if (base[i] < 0) continue;
    let acc = 0, tot = 0;
    for (let x = Math.max(0, i - 12); x <= Math.min(W - 1, i + 12); x++) if (med[x] >= 0) { const w = Math.exp(-((x - i) ** 2) / 32); acc += w * med[x]; tot += w; }
    footRow[i] = acc / tot;
  }
  // climbing only so fast going up; in a fall, up is the height above its foot
  const dr = 2 / H;
  let nFall = 0;
  for (let j = H - 1; j >= 0; j--) for (let i = 0; i < W; i++) {
    const k = j * W + i, ny = 1 - (j + 0.5) / H * 2;
    if (closed[k] && footRow[i] >= 0 && j <= footRow[i]) {
      o[k] = r[k] - (ny - (1 - (footRow[i] + 0.5) / H * 2)); nFall++;
    } else if (j < H - 1) o[k] = Math.min(o[k], o[k + W] + OFF_SLOPE * dr);
  }
  const half = new Uint16Array(W * H);         // texture row 0 is the picture's bottom
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) half[(H - 1 - j) * W + i] = THREE.DataUtils.toHalfFloat(o[j * W + i]);
  const tex = new THREE.DataTexture(half, W, H, THREE.RedFormat, THREE.HalfFloatType);
  tex.minFilter = tex.magFilter = THREE.LinearFilter; tex.generateMipmaps = false; tex.needsUpdate = true;
  // where the standing pixels end up (as in the vertex shader), for clicks
  const stand = [];
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    const k = j * W + i, up = r[k] - o[k] - OFF_EPS;
    if (up <= 0) continue;
    const ny = 1 - (j + 0.5) / H * 2;
    stand.push(((i + 0.5) / W * 2 - 1) * T * a, up * T / C, -(ny - up + 1) * T / S);
  }
  G.off = { wg, tex, W, H, o, fall: nFall, stand: new Float32Array(stand) };
  return G.off;
}
function blur2(src, W, H, sx, sy) {           // separable Gaussian, clamped at the edges
  const pass = (a, s, horiz) => {
    const R = Math.ceil(2.5 * s), w = []; let tot = 0;
    for (let d = -R; d <= R; d++) { const v = Math.exp(-d * d / (2 * s * s)); w.push(v); tot += v; }
    const out = new Float32Array(W * H);
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
      let acc = 0;
      for (let d = -R; d <= R; d++) {
        const x = horiz ? Math.min(W - 1, Math.max(0, i + d)) : i, y = horiz ? j : Math.min(H - 1, Math.max(0, j + d));
        acc += w[d + R] * a[y * W + x];
      }
      out[j * W + i] = acc / tot;
    }
    return out;
  };
  return pass(pass(src, sx, true), sy, false);
}
const S = Math.sin(ELEV), C = Math.cos(ELEV);
const groundD = (row) => (row + 1) * T / S;               // row: -1 bottom .. 1 top
function walkDepthMax() { return groundD(1); }

function placeWalk() {
  camera.position.set(state.wx, state.wy, state.wz);
  camera.rotation.set(state.wpitch, state.wyaw, 0, 'YXZ');
  if (Math.abs(camera.fov - state.wfov) > 0.01) { camera.fov = state.wfov; camera.updateProjectionMatrix(); }
  placeCards();
  if (current.sky) current.sky.position.copy(camera.position);
}
// the painting's view: far off along the painter's line of sight, a long lens
function paintingPose() {
  const L = 7, fit = Math.max(1, current.aspect / camera.aspect) * 1.02;
  const c = new THREE.Vector3(0, 0, -T / S);                 // on the ground under the picture's middle
  return { x: c.x, y: c.y + L * S, z: c.z + L * C, yaw: 0, pitch: -ELEV,
    fov: THREE.MathUtils.radToDeg(2 * Math.atan(T * fit / L)) };
}
// standing at the bottom edge of the picture, looking in
function standPose() {
  return { x: 0, y: EYE, z: stageOn() ? stageFront() : -groundD(-0.85), yaw: 0, pitch: -0.08, fov: 62 };
}
// in the stage set: stand at the bottom edge, or further out (on the floor's
// apron past the edge) when the nearest wall is closer than 4 eye heights
// (Kirifuri: the people are painted tall, and the fall is right behind them)
function stageFront() {
  const st = current.info.stage, zWall = -groundD(st.wall_row !== undefined ? st.wall_row : 1);
  return Math.max(-groundD(-0.85), Math.min(zWall + 4 * EYE, 0.45));
}
let glide = null;
function glideTo(p, dur, hold) {
  let dyaw = p.yaw - state.wyaw; dyaw = Math.atan2(Math.sin(dyaw), Math.cos(dyaw));
  glide = { t: -(hold || 0), dur, from: [state.wx, state.wy, state.wz, state.wyaw, state.wpitch, state.wfov],
    to: [p.x, p.y, p.z, state.wyaw + dyaw, p.pitch, p.fov] };
}
function walkTick(dt) {
  if (!glide) return;
  glide.t += dt;
  const s = THREE.MathUtils.clamp(glide.t / glide.dur, 0, 1), e = s * s * (3 - 2 * s);
  // the lens: through its tangent, so the zoom feels even
  const [x, y, z, yaw, pitch] = glide.from.map((v, i) => v + (glide.to[i] - v) * e);
  const tf = Math.tan(glide.from[5] * Math.PI / 360), tt = Math.tan(glide.to[5] * Math.PI / 360);
  // the camera comes down along a curve: mostly forward first, then down
  Object.assign(state, { wx: x, wy: y, wz: z, wyaw: yaw, wpitch: pitch, wfov: 360 / Math.PI * Math.atan(tf + (tt - tf) * e) });
  if (s >= 1) glide = null;
}

function placeCards() {
  if (!current.cards) return;
  const cam = camera.position;
  for (const m of current.cards) {
    const f = cardFoot(m);
    // upright, turned about the vertical to face the camera
    const ang = Math.atan2(cam.x - f.x, cam.z - f.z);
    m.matrix.makeRotationY(ang).setPosition(f);
    m.matrixWorldNeedsUpdate = true;
  }
}
// one card per figure, built in walking-world units: foot at the local origin
const CARD_VERT = /* glsl */`
  varying vec2 vUv; varying float vDist;
  void main() { vUv = uv; vec4 mv = modelViewMatrix * vec4(position, 1.0); vDist = length(mv.xyz); gl_Position = projectionMatrix * mv; }`;
const CARD_FRAG = /* glsl */`
  uniform sampler2D uColor, uIds, uAlpha; uniform float uK; uniform vec2 uFade;
  varying vec2 vUv; varying float vDist;
  void main() {
    if (uFade.y > 0.0) {
      float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
      if (ign >= smoothstep(uFade.x, uFade.y, vDist)) discard;
    }
    // only this figure's pixels: a box also holds bits of its neighbors
    if (abs(floor(texture2D(uIds, vUv).r * 255.0 + 0.5) - uK) > 0.5 || texture2D(uAlpha, vUv).r < 0.5) discard;
    gl_FragColor = vec4(texture2D(uColor, vUv).rgb, 1.0);
  }`;
function makeCards(info, color, ids, alpha) {
  const a = info.width / info.height, out = [];
  for (const c of info.figures.cards) {
    const [u0, v0, u1, v1] = c.box, [fu, fv] = c.foot;
    const x0 = (u0 - fu) * 2 * T * a, x1 = (u1 - fu) * 2 * T * a, y1 = (fv - v0) * 2 * T / C, y0 = (fv - v1) * 2 * T / C;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute([x0, y0, 0, x1, y0, 0, x0, y1, 0, x1, y1, 0], 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute([u0, 1 - v1, u1, 1 - v1, u0, 1 - v0, u1, 1 - v0], 2));
    g.setIndex([0, 1, 2, 2, 1, 3]);
    const m = new THREE.Mesh(g, new THREE.ShaderMaterial({
      vertexShader: CARD_VERT, fragmentShader: CARD_FRAG, side: THREE.DoubleSide,
      uniforms: { uColor: { value: color }, uIds: { value: ids }, uAlpha: { value: alpha }, uK: { value: c.k }, uFade: { value: new THREE.Vector2(0, 0) } },
    }));
    m.matrixAutoUpdate = false; m.frustumCulled = false; m.renderOrder = 50; m.visible = false;
    m.userData.card = c;
    m.userData.foot = new THREE.Vector3((2 * fu - 1) * T * a, 0, -groundD(1 - 2 * fv));
    m.userData.height = (v1 - v0) * 2 * T / C;
    const lift = info.stage && info.stage.lift && info.stage.lift[c.k];
    // (a hair in front of the wall, or the wall's own pixels hide it)
    if (lift) m.userData.footStage = new THREE.Vector3((2 * fu - 1) * T * a, (lift[0] - lift[1]) * T / C, -groundD(lift[1]) + 0.006);
    out.push(m);
  }
  return out;
}
// a sky and a haze, so that looking up past the painting's top, or out past
// its sides, is the painting's own air and not the page
const SKY_VERT = /* glsl */`varying vec3 vDir; void main() { vDir = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
const SKY_FRAG = /* glsl */`
  uniform vec3 uSky, uHaze; varying vec3 vDir;
  void main() {
    float e = normalize(vDir).y;
    vec3 c = mix(uHaze, uSky, smoothstep(-0.05, 0.35, e));
    c = mix(c, mix(uSky, vec3(1.0), 0.35), 0.5 * exp(-abs(e - 0.02) * 14.0));   // a pale band at the horizon
    gl_FragColor = vec4(c, 1.0);
  }`;
function makeSky(colorImg) {
  const s = imageSamples(colorImg, 64), avg = (r0, r1) => {
    const c = [0, 0, 0]; let n = 0;
    for (let j = Math.floor(r0 * s.H); j < Math.ceil(r1 * s.H); j++) for (let i = 0; i < s.W; i++) {
      const k = 4 * (j * s.W + i); c[0] += s.data[k]; c[1] += s.data[k + 1]; c[2] += s.data[k + 2]; n++;
    }
    return new THREE.Vector3(c[0] / n / 255, c[1] / n / 255, c[2] / n / 255);
  };
  const sky = avg(0, 0.08), ground = avg(0.55, 1), haze = ground.clone().lerp(sky, 0.45);
  const m = new THREE.Mesh(new THREE.SphereGeometry(40, 32, 16), new THREE.ShaderMaterial({
    vertexShader: SKY_VERT, fragmentShader: SKY_FRAG, side: THREE.BackSide, depthWrite: false, depthTest: false,
    uniforms: { uSky: { value: sky }, uHaze: { value: haze } },
  }));
  m.renderOrder = -10; m.frustumCulled = false; m.visible = false;
  m.userData.haze = haze;
  return m;
}
function imageSamples(img, W) {      // a small copy of an image's pixels (RGBA, nearest)
  const H = Math.max(4, Math.round(W * img.height / img.width));
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  const g = c.getContext('2d', { willReadFrequently: true }); g.imageSmoothingEnabled = false;
  g.drawImage(img, 0, 0, W, H);
  return { W, H, data: g.getImageData(0, 0, W, H).data };
}

// where the camera may stand: over the picture's ground, short of its far end
function walkBounds(x, z) {
  const X = T * current.aspect * 0.97, Dm = walkDepthMax();
  // the stage set holds up only near the painter's line of sight: in as far
  // as stage.py allows (short of the nearest wall, at most 60% of the depth),
  // and not out to the sides
  if (stageOn()) {
    const st = current.info.stage, front = Math.max(stageFront(), 0.3);
    const inner = Math.min(front, Math.max(-groundD(st.limit_row), -groundD(st.wall_row !== undefined ? st.wall_row : 1) + 2.5 * EYE));
    return [THREE.MathUtils.clamp(x, -0.75 * X, 0.75 * X), THREE.MathUtils.clamp(z, inner, front)];
  }
  return [THREE.MathUtils.clamp(x, -X, X), THREE.MathUtils.clamp(z, -0.92 * Dm, 0.3)];
}
// click to go: a figure, to stand in front of it facing it; the ground, to stand there
function walkClick(clientX, clientY) {
  const r = cv.getBoundingClientRect(), ray = new THREE.Raycaster();
  ray.setFromCamera(new THREE.Vector2(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1), camera);
  scene.updateMatrixWorld();
  let card = null;
  if (current.cards) {
    for (const h of ray.intersectObjects(current.cards, false)) {
      const I = current.idsCPU, i = Math.min(I.W - 1, Math.floor(h.uv.x * I.W)), j = Math.min(I.H - 1, Math.floor((1 - h.uv.y) * I.H));
      if (I.data[4 * (j * I.W + i)] === h.object.userData.card.k) { card = h.object; break; }
    }
  }
  const cam = camera.position, d = ray.ray.direction;
  let tx, tz, look = null, stand, t;
  if (card) {
    const cf = cardFoot(card); tx = cf.x; tz = cf.z;
    stand = Math.max(5 * EYE, 2.2 * card.userData.height); look = 0.55 * card.userData.height;
  } else {
    // the ground: where the ray comes down to Y = 0 (looking up: as far as the picture goes)
    t = d.y < -1e-4 ? -cam.y / d.y : Infinity;
    const far = walkDepthMax() * 0.9;
    if (isFinite(t) && -(cam.z + d.z * t) < far) { tx = cam.x + d.x * t; tz = cam.z + d.z * t; }
    else { const k = (-far - cam.z) / Math.min(d.z, -1e-3); tx = cam.x + d.x * k; tz = -far; t = k; }
    stand = 2 * EYE;
    // ... unless something standing is in the way (a tree, a cliff, the
    // far wall): then go to it.  The standing pixels, coarse, as the vertex
    // shader places them; the nearest within a few pixels of the click.
    const P = walkStand(), q = new THREE.Vector3(), tol = 0.012 * Math.max(r.width, r.height);
    const cx = clientX - r.left, cy = clientY - r.top;
    let best = t;
    for (let k = 0; k < P.length; k += 3) {
      q.set(P[k], P[k + 1], P[k + 2]);
      const dist = q.distanceTo(cam);
      if (dist >= best || dist < 2 * EYE) continue;
      q.project(camera);
      if (q.z > 1 || Math.hypot((q.x + 1) / 2 * r.width - cx, (1 - q.y) / 2 * r.height - cy) > tol) continue;
      best = dist; tx = P[k]; tz = P[k + 2];
    }
  }
  let dx = tx - cam.x, dz = tz - cam.z, len = Math.hypot(dx, dz);
  if (len < 1e-6) { dx = 0; dz = -1; len = 1; }
  dx /= len; dz /= len;
  const go = Math.max(0, len - stand);
  const [x, z] = walkBounds(cam.x + dx * go, cam.z + dz * go);
  const yaw = Math.atan2(-dx, -dz);
  const pitch = look === null ? -0.08 : Math.atan2(look - EYE, Math.hypot(tx - x, tz - z));
  glideTo({ x, y: EYE, z, yaw, pitch, fov: 62 }, THREE.MathUtils.clamp(0.7 + 2 * Math.hypot(x - cam.x, z - cam.z, EYE - cam.y), 0.8, 2.5));
  return card ? 'figure ' + card.userData.card.k : 'ground';
}
// walk along the ground the way you face, step sideways, rise and sink
function step(fwd, side, up) {
  glide = null;
  const c = Math.cos(state.wyaw), s = Math.sin(state.wyaw), k = EYE * 6 * Math.max(1, state.wy / (3 * EYE));
  [state.wx, state.wz] = walkBounds(state.wx + (-s * fwd + c * side) * k, state.wz + (-c * fwd + s * side) * k);
  if (up) state.wy = THREE.MathUtils.clamp(state.wy + up * k, 0.4 * EYE, 2);
}
function walkLook(yaw, pitch) {
  glide = null;
  // the stage set: no further round than 50 degrees (its pieces are flats facing the painter)
  state.wyaw = stageOn() ? THREE.MathUtils.clamp(yaw, -0.87, 0.87) : yaw;
  state.wpitch = stageOn() ? THREE.MathUtils.clamp(pitch, -0.7, 0.5) : THREE.MathUtils.clamp(pitch, -1.4, 1.0);
}

function placeCamera() {
  if (state.walk) return placeWalk();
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
  if (frameMesh) { frameMesh.position.z = -pivotZ; frameMesh.scale.set(pivotZ, pivotZ, 1); }
  const at = (k) => {        // the camera with the turn and the sideways move scaled by k
    const px = state.panX * k, py = state.panY * k, yw = yaw * k, pt = pitch * k;
    return new THREE.Vector3(px + r * Math.sin(yw) * Math.cos(pt), py + r * Math.sin(pt), -pivotZ + r * Math.cos(yw) * Math.cos(pt));
  };
  // An imagined-wider painting: behind the mat's window there is only so much
  // picture.  Turn no further than keeps every line of sight through the
  // window on it, at the nearest depth and at the farthest (past it the
  // backdrop's smeared edge showed, "blurry edges" at a far turn).
  let k = 1;
  if (current && current.info.window && state.mat && !seesPicture(at(1), pivotZ, zf)) {
    let lo = 0, hi = 1;
    for (let i = 0; i < 12; i++) { const m = (lo + hi) / 2; if (seesPicture(at(m), pivotZ, zf)) lo = m; else hi = m; }
    k = lo;
  }
  camera.position.copy(at(k));
  camera.lookAt(state.panX * k, state.panY * k, -pivotZ);
}
// do the lines of sight from c through the window's corners (the mat at
// depth p) land on the picture at depth 1 and at depth zf?
function seesPicture(c, p, zf) {
  const [u0, v0, u1, v1] = windowRect(), a = current.aspect;
  const X = T * a * 0.995, Y = T * 0.995;
  for (const xs of [-1, 1]) for (const ys of [-1, 1]) {
    // the hole's corner, as in setFrame
    const wx = ((u0 + u1 - 1) + xs * (u1 - u0) * 0.985) * a * T * p, wy = ((1 - v0 - v1) + ys * (v1 - v0) * 0.985) * T * p;
    for (const z of [1, zf]) {
      const t = (-z - c.z) / (-p - c.z);
      const x = c.x + (wx - c.x) * t, y = c.y + (wy - c.y) * t;
      if (Math.abs(x / z) > X || Math.abs(y / z) > Y) return false;
    }
  }
  return true;
}

// input
let drag = null;
const cv = renderer.domElement;
cv.addEventListener('pointerdown', (e) => { drag = { x: e.clientX, y: e.clientY, yaw: state.yaw, pitch: state.pitch, wyaw: state.wyaw, wpitch: state.wpitch, t: performance.now(), moved: 0 }; cv.setPointerCapture(e.pointerId); });
cv.addEventListener('pointermove', (e) => {
  if (!drag) return;
  if (state.walk) {
    // grab the world: drag right and it follows the pointer (you turn left)
    const k = camera.fov * Math.PI / 180 / stage.clientHeight;
    drag.moved = Math.max(drag.moved, Math.hypot(e.clientX - drag.x, e.clientY - drag.y));
    if (drag.moved > 4) walkLook(drag.wyaw + (e.clientX - drag.x) * k, drag.wpitch + (e.clientY - drag.y) * k);
    return;
  }
  // an imagined-wider painting has something past its edge, so it may turn further (scene.json "limits")
  const lim = (current && current.info.limits) || { yaw: 0.2, pitch: 0.14 };
  state.yaw = THREE.MathUtils.clamp(drag.yaw - (e.clientX - drag.x) * 0.0025, -lim.yaw, lim.yaw);
  state.pitch = THREE.MathUtils.clamp(drag.pitch + (e.clientY - drag.y) * 0.0025, -lim.pitch, lim.pitch);
});
cv.addEventListener('pointerup', (e) => {
  // a click, not a drag: go there
  if (drag && state.walk && current && drag.moved <= 4 && performance.now() - drag.t < 500) walkClick(e.clientX, e.clientY);
  drag = null;
});
cv.addEventListener('wheel', (e) => {
  e.preventDefault();
  if (state.walk) return step(-e.deltaY * 0.0004, 0);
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
  if (state.walk) {
    const f = (keys.has('w') || keys.has('arrowup') ? 1 : 0) - (keys.has('s') || keys.has('arrowdown') ? 1 : 0);
    const r = (keys.has('d') || keys.has('arrowright') ? 1 : 0) - (keys.has('a') || keys.has('arrowleft') ? 1 : 0);
    const u = (keys.has('q') ? 1 : 0) - (keys.has('e') ? 1 : 0);
    if (f || r || u) step(1.2 * dt * f, 0.8 * dt * r, 0.6 * dt * u);
    return;
  }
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
toggle('bStage', 'stage'); document.getElementById('bStage').addEventListener('click', () => { if (state.walk) resetView(); });
toggle('bMat', 'mat'); document.getElementById('bMat').addEventListener('click', () => { setFrame(); resize(); });
document.getElementById('bReset').addEventListener('click', resetView);
const HINT = document.getElementById('hint').textContent, WALK_DEPTH = 3;
// walking needs room: the painting's world is made deeper (x3) while walking
let zFarBefore = null;
function setWalk(on) {
  if (on === state.walk) return;
  state.walk = on; resetView();
  if (on) { stopJourney(); zFarBefore = state.zFar; state.zFar = Math.max(state.zFar, WALK_DEPTH); }
  else if (zFarBefore !== null) { state.zFar = zFarBefore; zFarBefore = null; }
  document.getElementById('depth').value = state.zFar;
  document.getElementById('bWalk').classList.toggle('on', on);
  document.getElementById('hint').textContent = on
    ? 'Walking. Click a figure or a spot to go there. Drag to look around. W/S or scroll to walk, A/D to step sideways, Q/E to rise and sink.' : HINT;
  applyState(); resize();
}
document.getElementById('bWalk').addEventListener('click', () => setWalk(!state.walk));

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
  if (state.walk) setWalk(false);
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
  moveKeys(dt); journeyStep(dt); if (state.walk) walkTick(dt);
  if (current) {
    for (const m of current.plates) m.material.uniforms.uTime.value = waterT;
    placeCamera();
    renderer.render(scene, camera);
  }
  requestAnimationFrame(frame);
}

// for screenshots and tests: window.viewer.set({yaw: 0.3, sway: false})
window.viewer = { state, scene, camera, set(o) { Object.assign(state, o); applyState(); resize(); }, setWalk, step: (f, s, u) => step(f, s, u), look: (y, p) => walkLook(y, p), groundFit: () => groundFit(),
  click: (x, y) => walkClick(x, y), gliding: () => !!glide, eye: () => EYE, walkGround: () => walkGround(), offsets: () => { const o = walkOffsets(); return { W: o.W, H: o.H, fall: o.fall }; }, loadScene, ready: false };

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
    // the imagined-wider versions are left out: they double the download and load fast enough on hover or click
    setTimeout(() => prefetchAll([...index.slice(k + 1), ...index.slice(0, k)].map((p) => p.id).filter((id) => !id.endsWith('_wide'))), 1500);
  }
  requestAnimationFrame(frame);
})();
