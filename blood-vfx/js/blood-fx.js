// blood-fx.js - engine-independent blood VFX (no dependencies). Units: metres, Y is up.
// The system owns timing, particles, pooling and billboard math. The engine only draws one
// dynamic quad list with one texture (blood_atlas.png). See README.md.

export const BLOOD_DEFAULTS = {
  // height = world height of the frame box; rise = m/s; grow = [start, end] size factor;
// bias = metres pulled toward the camera so a sprite at a wound is not cut in half by the body
  slash:             { height: 1.15, fps: 24, speed: 1, opacity: 1.0, rotation: 0, variation: 0.08, hold: 0.04, fade: 0.12, grow: [0.92, 1.08], rise: 0,    bias: 0.20, mode: 'swing' },
  impact:            { height: 0.90, fps: 24, speed: 1, opacity: 1.0, rotation: 0, variation: 0.12, hold: 0.06, fade: 0.20, grow: [0.85, 1.10], rise: 0,    bias: 0.18, mode: 'billboard', randomRoll: true },
  directional_spray: { height: 0.72, fps: 20, speed: 1, opacity: 1.0, rotation: 0, variation: 0.10, hold: 0.04, fade: 0.16, grow: [0.90, 1.12], rise: 0,    bias: 0.10, mode: 'axis' },
  dripping:          { height: 0.62, fps: 12, speed: 1, opacity: 1.0, rotation: 0, variation: 0.10, hold: 0.10, fade: 0.45, grow: [1.00, 1.00], rise: 0,    bias: 0, mode: 'upright' },
  mist:              { height: 1.05, fps: 12, speed: 1, opacity: 0.95, rotation: 0, variation: 0.15, hold: 0.00, fade: 0.35, grow: [0.80, 1.35], rise: 0.22, bias: 0.28, mode: 'billboard', randomRoll: true },
};

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const norm = (v) => { const l = Math.hypot(v[0], v[1], v[2]); return l > 1e-6 ? [v[0] / l, v[1] / l, v[2] / l] : [1, 0, 0]; };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

class Pool {
  constructor(size) { this.items = Array.from({ length: size }, () => ({ active: false, serial: 0 })); this.serial = 0; }
  take() {
    let pick = null;
    for (const it of this.items) {
      if (!it.active) { pick = it; break; }
      if (!pick || it.serial < pick.serial) pick = it;      // full: recycle the oldest
    }
    pick.active = true; pick.serial = ++this.serial;
    return pick;
  }
  count() { let n = 0; for (const it of this.items) if (it.active) n++; return n; }
  clear() { for (const it of this.items) it.active = false; }
}

export class BloodFX {
  constructor(meta, opts = {}) {
    this.meta = meta;
    this.rng = opts.rng || Math.random;
    this.gravity = opts.gravity ?? 9.8;
    this.groundY = opts.groundY ?? 0;
    this.groundHeightAt = opts.groundHeightAt || null;       // (x, z) => y, for uneven floors
    this.timeScale = 1; this.sizeScale = 1; this.opacityScale = 1;
    this.variationOverride = null;
    this.clips = {};
    for (const k in BLOOD_DEFAULTS) this.clips[k] = { ...BLOOD_DEFAULTS[k], ...(opts.clips?.[k] || {}) };
    this.sprites = new Pool(opts.maxSprites ?? 64);
    this.drops = new Pool(opts.maxDrops ?? 256);
    this.decals = new Pool(opts.maxDecals ?? 64);
    this.bleeds = new Pool(opts.maxBleeds ?? 8);
    this.maxQuads = this.sprites.items.length + this.drops.items.length + this.decals.items.length;
    this.dropNames = Object.keys(meta.particles);
    this._order = [];
  }

  _vary(amount) { return 1 + (this.rng() * 2 - 1) * (this.variationOverride ?? amount); }
  _floor(x, z) { return this.groundHeightAt ? this.groundHeightAt(x, z) : this.groundY; }

  /** Play one of the five clips. Every option is optional except position. */
  spawn(name, o) {
    const cfg = this.clips[name], anim = this.meta.animations[name];
    if (!cfg) throw new Error('unknown blood clip: ' + name);
    const s = this.sprites.take();
    const p = o.position, v = o.variation ?? cfg.variation;
    s.clip = name; s.mode = o.mode || cfg.mode;
    s.x = p[0]; s.y = p[1]; s.z = p[2];
    s.dir = norm(o.direction || [1, 0, 0]);
    s.height = cfg.height * (o.scale ?? 1) * this._vary(v);
    s.fps = (o.fps ?? cfg.fps) * (o.speed ?? cfg.speed) * this._vary(v * 0.5);
    s.opacity = o.opacity ?? cfg.opacity;
    s.roll = (o.rotation ?? cfg.rotation) + (cfg.randomRoll && o.rotation === undefined ? this.rng() * Math.PI * 2 : (this.rng() * 2 - 1) * v);
    s.start = clamp(o.startFrame ?? 0, 0, anim.frameCount - 1);
    s.end = anim.frameCount - 1;
    s.fade = o.fade ?? cfg.fade;
    s.life = o.lifetime ?? (s.end - s.start + 1) / s.fps + (o.hold ?? cfg.hold) + s.fade;
    s.age = -(o.delay ?? 0);                                  // negative age = waiting
    return s;
  }

  droplets({ position, direction = [1, 0, 0], count = 8, speed = 2.5, spread = 0.45, size = 0.095, delay = 0 }) {
    const d = norm(direction);
    for (let i = 0; i < count; i++) {
      const q = this.drops.take(), r = () => (this.rng() * 2 - 1) * spread;
      const u = norm([d[0] + r(), d[1] + r() + 0.25, d[2] + r()]), sp = speed * (0.45 + this.rng() * 0.9);
      q.x = position[0]; q.y = position[1]; q.z = position[2];
      q.vx = u[0] * sp; q.vy = u[1] * sp; q.vz = u[2] * sp;
      q.size = size * (0.6 + this.rng() * 0.9);
      q.tex = this.dropNames[(this.rng() * this.dropNames.length) | 0];
      q.age = -delay; q.life = 4;
    }
  }

  decal(x, z, size, frame = 0, opacity = 0.92) {
    const d = this.decals.take();
    d.x = x; d.z = z; d.y = this._floor(x, z) + 0.004 + (d.serial % 16) * 0.0002;
    d.size = size; d.frame = frame; d.opacity = opacity;
    d.yaw = this.rng() * Math.PI * 2; d.age = 0; d.life = 9; d.fade = 2;
  }

  /** Wound that keeps dripping. position may be an array or a function returning one. */
  bleed({ position, duration = 1.5, rate = 9, delay = 0 }) {
    const b = this.bleeds.take();
    b.position = position; b.age = -delay; b.duration = duration; b.rate = rate; b.acc = 0;
  }

  /** Weapon arc. Call when a swing should read as bloody. */
  swing({ position, direction, intensity = 0.5, delay = 0 }) {
    return this.spawn('slash', { position, direction, delay, scale: 0.75 + 0.55 * clamp(intensity, 0, 1) });
  }

  /** A connected attack. type: 'slash' | 'stab' | 'blunt'. intensity: 0..1 (>= 0.85 is a finisher). */
  hit({ position, direction = [1, 0, 0], type = 'slash', intensity = 0.5, arc = true }) {
    const k = clamp(intensity, 0, 1), d = norm(direction), big = 0.75 + 0.5 * k, finisher = k >= 0.85;
    if (type === 'slash') {
      if (arc) this.swing({ position, direction: d, intensity: k });   // arc: false if swing() already played
      this.spawn('impact', { position, scale: 0.55 + 0.45 * k, delay: 0.05 });
      if (k >= 0.45) this.spawn('directional_spray', { position, direction: d, scale: big, delay: 0.07 });
    } else if (type === 'stab') {
      this.spawn('impact', { position, scale: 0.45 + 0.35 * k });
      this.spawn('directional_spray', { position, direction: d, scale: big * 1.15, delay: 0.03 });
    } else {
      this.spawn('impact', { position, scale: 0.7 + 0.5 * k });
      if (k >= 0.35) this.spawn('mist', { position, scale: 0.55 + 0.4 * k, delay: 0.05 });
    }
    if (finisher) {
      if (type !== 'blunt') this.spawn('mist', { position, scale: 1.15, delay: 0.1 });
      this.bleed({ position: position.slice(), duration: 1.6, rate: 11, delay: 0.3 });
    }
    this.droplets({ position, direction: d, count: Math.round(4 + 20 * k), speed: 1.4 + 2.2 * k,
      spread: type === 'blunt' ? 0.9 : type === 'stab' ? 0.22 : 0.45, delay: 0.04 });
  }

  update(dt) {
    dt *= this.timeScale;
    for (const s of this.sprites.items) {
      if (!s.active) continue;
      s.age += dt;
      if (s.age > 0) s.y += this.clips[s.clip].rise * dt;
      if (s.age >= s.life) s.active = false;
    }
    for (const b of this.bleeds.items) {
      if (!b.active) continue;
      b.age += dt;
      if (b.age < 0) continue;
      if (b.age >= b.duration) { b.active = false; continue; }
      for (b.acc += dt * b.rate; b.acc >= 1; b.acc--) {
        const p = typeof b.position === 'function' ? b.position() : b.position;
        this.droplets({ position: p, direction: [0, -1, 0], count: 1, speed: 0.35, spread: 0.2 });
      }
    }
    for (const q of this.drops.items) {
      if (!q.active) continue;
      q.age += dt;
      if (q.age < 0) continue;
      q.vy -= this.gravity * dt;
      q.x += q.vx * dt; q.y += q.vy * dt; q.z += q.vz * dt;
      const floor = this._floor(q.x, q.z);
      if (q.y <= floor) {
        q.active = false;
        this.decal(q.x, q.z, q.size * (1.6 + this.rng() * 1.8), this.rng() < 0.7 ? 0 : 5);
        if (this.rng() < 0.12) this.spawn('dripping', { position: [q.x, floor, q.z], startFrame: 2, scale: 0.45, fps: 18 });
      } else if (q.age >= q.life) q.active = false;
    }
    for (const d of this.decals.items) {
      if (!d.active) continue;
      d.age += dt;
      if (d.age >= d.life) d.active = false;
    }
  }

  /**
   * Fill typed arrays with world-space quads, back to front. Returns the quad count.
   * camera = { position, right, up } (unit vectors). positions: maxQuads*12, uvs: maxQuads*8,
   * alphas: maxQuads*4. Vertex order BL, BR, TR, TL. UV origin is the atlas' top-left corner.
   */
  write(camera, positions, uvs, alphas) {
    const order = this._order; order.length = 0;
    const eye = camera.position;
    const push = (item, kind) => {
      const dx = item.x - eye[0], dy = item.y - eye[1], dz = item.z - eye[2];
      order.push({ item, kind, dist: dx * dx + dy * dy + dz * dz });
    };
    for (const d of this.decals.items) if (d.active) push(d, 0);
    for (const s of this.sprites.items) if (s.active && s.age >= 0) push(s, 1);
    for (const q of this.drops.items) if (q.active && q.age >= 0) push(q, 2);
    // ground decals first, everything else back to front
    order.sort((a, b) => (a.kind === 0) !== (b.kind === 0) ? a.kind - b.kind : b.dist - a.dist);

    const AW = this.meta.atlas.width, AH = this.meta.atlas.height;
    let n = 0;
    for (const { item: it, kind } of order) {
      let rect, R, U, left, right, top, bottom, alpha;
      let p = [it.x, it.y, it.z];
      const toCam = norm([eye[0] - p[0], eye[1] - p[1], eye[2] - p[2]]);
      const rolled = (a) => {
        const c = Math.cos(a), s = Math.sin(a), r = camera.right, u = camera.up;
        R = [r[0] * c + u[0] * s, r[1] * c + u[1] * s, r[2] * c + u[2] * s];
        U = [u[0] * c - r[0] * s, u[1] * c - r[1] * s, u[2] * c - r[2] * s];
      };
      if (kind === 0) {                                                   // decal flat on the floor
        rect = this.meta.animations.impact.atlasRects[it.frame];
        const c = Math.cos(it.yaw), s = Math.sin(it.yaw), h = it.size / 2, w = h * rect[2] / rect[3];
        R = [c, 0, s]; U = [s, 0, -c]; left = -w; right = w; bottom = -h; top = h;
        alpha = it.opacity * Math.min(1, (it.life - it.age) / it.fade);
      } else if (kind === 2) {                                            // droplet, stretched along velocity
        rect = this.meta.particles[it.tex].atlasRect;
        const v = norm([it.vx, it.vy, it.vz]);
        U = [-v[0], -v[1], -v[2]];
        const side = cross(U, toCam);
        R = Math.hypot(...side) > 1e-4 ? norm(side) : camera.right;
        const h = it.size * this.sizeScale, w = h * rect[2] / rect[3];
        left = -w / 2; right = w / 2; bottom = -h / 2; top = h / 2; alpha = 1;
      } else {
        const anim = this.meta.animations[it.clip], cfg = this.clips[it.clip];
        const frame = Math.min(it.end, it.start + Math.floor(it.age * it.fps));
        rect = anim.atlasRects[frame];
        const t = clamp(it.age / it.life, 0, 1), ease = 1 - (1 - t) * (1 - t);
        p = [p[0] + toCam[0] * cfg.bias, p[1] + toCam[1] * cfg.bias, p[2] + toCam[2] * cfg.bias];
        const h = it.height * this.sizeScale * (cfg.grow[0] + (cfg.grow[1] - cfg.grow[0]) * ease);
        const unit = h / anim.frameHeight;
        let ax = anim.pivot.x, ay = anim.pivot.y;
        if (it.clip === 'slash') { ax = anim.frameWidth / 2; ay = anim.frameHeight / 2; }
        if (it.clip === 'dripping') ay = anim.frameHeight - 4;           // stand on the lowest pixel
        left = -ax * unit; right = (anim.frameWidth - ax) * unit; top = ay * unit; bottom = -(anim.frameHeight - ay) * unit;
        if (it.mode === 'swing') {                                        // face camera, follow swing on screen
          const dx = dot(it.dir, camera.right), dy = dot(it.dir, camera.up), flip = dx < 0;
          rolled(Math.atan2(flip ? -dy : dy, flip ? -dx : dx) + it.roll);
          if (flip) R = [-R[0], -R[1], -R[2]];
        } else if (it.mode === 'axis') {                                  // X follows the 3D attack direction
          R = it.dir;
          if (Math.abs(dot(R, toCam)) > 0.9) R = norm([R[0] + camera.right[0] * 0.6, R[1] + camera.right[1] * 0.6, R[2] + camera.right[2] * 0.6]);
          U = norm(cross(toCam, R));
          if (dot(U, camera.up) < 0) U = [-U[0], -U[1], -U[2]];
        } else if (it.mode === 'upright') {
          R = norm(cross([0, 1, 0], toCam)); U = [0, 1, 0];
        } else rolled(it.roll);
        const fadeIn = it.clip === 'mist' ? Math.min(1, it.age / 0.08) : 1;
        alpha = it.opacity * fadeIn * clamp((it.life - it.age) / Math.max(it.fade, 1e-3), 0, 1);
      }
      alpha *= this.opacityScale;
      const corner = [[left, bottom], [right, bottom], [right, top], [left, top]];
      for (let i = 0; i < 4; i++) {
        const [a, b] = corner[i], o = n * 12 + i * 3;
        positions[o] = p[0] + R[0] * a + U[0] * b;
        positions[o + 1] = p[1] + R[1] * a + U[1] * b;
        positions[o + 2] = p[2] + R[2] * a + U[2] * b;
        alphas[n * 4 + i] = alpha;
      }
      const u0 = rect[0] / AW, v0 = rect[1] / AH, u1 = (rect[0] + rect[2]) / AW, v1 = (rect[1] + rect[3]) / AH;
      uvs.set([u0, v1, u1, v1, u1, v0, u0, v0], n * 8);
      n++;
    }
    return n;
  }

  stats() { return { sprites: this.sprites.count(), drops: this.drops.count(), decals: this.decals.count() }; }
  clear() { this.sprites.clear(); this.drops.clear(); this.decals.clear(); this.bleeds.clear(); }
}
