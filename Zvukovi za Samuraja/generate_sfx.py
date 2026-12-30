#!/usr/bin/env python3
"""SLASHPOINT: Endless Rampage - procedural SFX pack generator.

    python3 generate_sfx.py [--out public/assets/audio]

Requires numpy and scipy only. Output is deterministic (seeded per file name).
All layers are synthesised: modal resonators, filtered noise, stick-slip and
grain clouds, Minnaert bubbles, synthetic-IR convolution reverb, soft saturation.
"""
import argparse
import json
import zlib
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import butter, fftconvolve, lfilter, resample_poly, sosfilt

SR = 48000
ON = 0.005                              # onset offset, so the 5 ms fade-in spares transients
PEAK = 29203 / 32767                    # just under -1.0 dBFS after quantisation
TAU = 2 * np.pi


# --------------------------------------------------------------------------- basics
def ns(sec):
    return int(round(sec * SR))


def times(n):
    return np.arange(n) / SR


def unit(x):
    p = np.max(np.abs(x))
    return x / p if p > 1e-12 else x


def place(buf, sig, at, gain=1.0):
    i = ns(at)
    m = min(len(sig), buf.shape[-1] - i)
    if m > 0:
        buf[..., i:i + m] += gain * sig[:m]
    return buf


def mix(n, *layers):
    """layers: (signal, gain) pairs."""
    out = np.zeros(n)
    for sig, gain in layers:
        out[:len(sig)] += gain * sig[:n]
    return out


# --------------------------------------------------------------------------- noise, filters
def colored(rng, n, alpha):
    """1/f^alpha noise: 0 white, 1 pink, 2 brown."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1]
    spec *= np.maximum(f, 25.0) ** (-alpha / 2)
    spec[0] = 0
    return unit(np.fft.irfft(spec, n))


def _sos(kind, freq, order):
    return butter(order, freq, kind, fs=SR, output="sos")


def lp(x, f, order=2):
    return sosfilt(_sos("lowpass", f, order), x)


def hp(x, f, order=2):
    return sosfilt(_sos("highpass", f, order), x)


def bp(x, lo, hi, order=2):
    return sosfilt(_sos("bandpass", [lo, min(hi, SR * 0.47)], order), x)


def svf(x, fc, q, mode="band"):
    """Time-varying TPT state-variable filter (fc is a per-sample array)."""
    fc = np.clip(np.broadcast_to(fc, x.shape), 20, SR * 0.45)
    g = np.tan(np.pi * fc / SR)
    k = 1.0 / q
    a1 = 1 / (1 + g * (g + k))
    a2 = g * a1
    a3 = g * a2
    out = np.empty_like(x)
    ic1 = ic2 = 0.0
    xs, b1, b2, b3 = x.tolist(), a1.tolist(), a2.tolist(), a3.tolist()
    for i, v0 in enumerate(xs):
        v3 = v0 - ic2
        v1 = b1[i] * ic1 + b2[i] * v3
        v2 = ic2 + b2[i] * ic1 + b3[i] * v3
        ic1 = 2 * v1 - ic1
        ic2 = 2 * v2 - ic2
        out[i] = k * v1 if mode == "band" else v2
    return out


# --------------------------------------------------------------------------- envelopes, sources
def hump(n, peak, rise, fall, at=0.0):
    """Asymmetric gaussian swell: the shape of an object passing the ear."""
    t = times(n) - at
    w = np.where(t < peak, rise, fall)
    return np.exp(-((t - peak) / w) ** 2) * (t >= 0)


def decay(n, t60, at=0.0, attack=0.0004):
    t = times(n) - at
    tp = np.maximum(t, 0)
    return (t >= 0) * np.exp(-6.91 * tp / t60) * (1 - np.exp(-tp / attack))


def burst(rng, n, at, t60, lo, hi, attack=0.0003, alpha=0.0):
    """Band-limited noise transient."""
    return unit(bp(colored(rng, n, alpha), lo, hi) * decay(n, t60, at, attack))


def modes(n, at, freqs, t60s, amps, attack=0.0002):
    """Bank of exponentially decaying partials (modal resonator)."""
    out = np.zeros(n)
    i = ns(at)
    t = times(n - i)
    for f, d, a in zip(freqs, t60s, amps):
        if 20 < f < SR * 0.45:
            out[i:] += a * np.sin(TAU * f * t) * np.exp(-6.91 * t / d)
    out[i:] *= 1 - np.exp(-t / attack)
    return unit(out)


def drop(n, at, f0, f1, glide, t60, attack=0.0015, drive=1.0):
    """Pitch-falling low body (impacts, sub drops)."""
    out = np.zeros(n)
    i = ns(at)
    t = times(n - i)
    f = f1 + (f0 - f1) * np.exp(-t / glide)
    ph = TAU * np.cumsum(f) / SR
    y = np.sin(ph) * np.exp(-6.91 * t / t60) * (1 - np.exp(-t / attack))
    out[i:] = np.tanh(drive * y)
    return unit(out)


def clicks(rng, n, t0, t1, count, lo, hi, dlo=0.001, dhi=0.006, fall=1.0, skew=1.0):
    """Grain cloud of tiny resonant impacts (crackle, splinters, grit, debris)."""
    out = np.zeros(n)
    for _ in range(count):
        u = rng.random() ** skew
        at = t0 + u * (t1 - t0)
        d = rng.uniform(dlo, dhi)
        m = ns(d * 1.5) + 8
        t = times(m)
        f = np.exp(rng.uniform(np.log(lo), np.log(hi)))
        g = (np.sin(TAU * f * t) + 0.7 * rng.standard_normal(m)) * np.exp(-6.91 * t / d)
        g *= np.minimum(1, t / 0.00015)
        place(out, g, at, rng.uniform(0.25, 1.0) * (1 - u * (1 - 1 / (1 + 3 * fall))))
    return unit(bp(out, lo * 0.6, hi * 1.5, 1))


def bubbles(rng, n, t0, t1, count, lo, hi, tau_lo=0.004, tau_hi=0.018, rise=0.35):
    """Minnaert bubbles: short sines whose pitch rises as they surface."""
    out = np.zeros(n)
    for _ in range(count):
        tau = rng.uniform(tau_lo, tau_hi)
        m = ns(tau * 6)
        t = times(m)
        f0 = np.exp(rng.uniform(np.log(lo), np.log(hi)))
        ph = TAU * np.cumsum(f0 * (1 + rise * t / (tau * 4))) / SR
        g = np.sin(ph) * np.exp(-t / tau) * (1 - np.exp(-t / 0.0007))
        place(out, g, rng.uniform(t0, t1), rng.uniform(0.2, 1.0))
    return unit(out)


def lumps(rng, n, rate):
    """Irregular 0..1 modulator, for wet squelch and friction."""
    k = max(int(n / SR * rate) + 3, 4)
    v = rng.random(k) ** 2
    return np.interp(np.linspace(0, k - 1, n), np.arange(k), v)


def sat(x, drive):
    return np.tanh(drive * unit(x)) / np.tanh(drive)


# --------------------------------------------------------------------------- reverb
def make_ir(rng, rt60, predelay, bright):
    m = ns(rt60)
    t = times(m)
    w = rng.standard_normal(m)
    low = lp(w, bright)
    ir = low * np.exp(-6.91 * t / rt60) + (w - low) * np.exp(-6.91 * t / (rt60 * 0.35))
    ir *= np.minimum(1, t / 0.004)
    for _ in range(7):                                   # early reflections
        j = rng.integers(ns(0.003), max(ns(0.04), ns(0.003) + 1))
        if j < m:
            ir[j] += rng.choice([-1, 1]) * rng.uniform(1.5, 4)
    ir = np.concatenate([np.zeros(ns(predelay)), ir])
    return ir / np.sqrt(np.sum(ir ** 2))


def reverb(x, rng, rt60, wet, predelay=0.006, bright=5000):
    return x + wet * fftconvolve(x, make_ir(rng, rt60, predelay, bright))[:len(x)]


def reverb_st(x, rng, rt60, wet, predelay=0.012, bright=4500):
    """Mono or (2, n) in, decorrelated stereo out."""
    x2 = np.vstack([x, x]) if x.ndim == 1 else x
    n = x2.shape[1]
    wets = [fftconvolve(x2[c], make_ir(rng, rt60, predelay + 0.003 * c, bright))[:n]
            for c in range(2)]
    return x2 + wet * np.vstack(wets)


def widen(x, rng, amount):
    """Mid/side widening of a mono source; lows stay centred, mono sum is unchanged."""
    side = np.zeros_like(x)
    for delay, g in ((0.0071, 0.8), (0.0133, -0.6), (0.0197, 0.4)):
        d = ns(delay * rng.uniform(0.9, 1.1))
        side[d:] += g * x[:-d]
    side = hp(side, 250)
    return np.vstack([x + amount * side, x - amount * side])


# --------------------------------------------------------------------------- shared gestures
def whoosh(rng, n, f_lo, f_hi, peak, rise, fall, q=1.6, alpha=0.5):
    env = hump(n, peak, rise, fall)
    fc = f_lo + (f_hi - f_lo) * env ** 1.5
    return unit(svf(colored(rng, n, alpha), fc, q) * env)


def blade_air(rng, n, dur, j, lo=600, hi=3600, whistle=6200, weight=0.35):
    pk = dur * 0.45
    air = whoosh(rng, n, lo * j, hi * j, pk, dur * 0.24, dur * 0.21, 1.7)
    body = whoosh(rng, n, 180 * j, 750 * j, pk - 0.008, dur * 0.26, dur * 0.22, 1.1, 1.0)
    env = hump(n, pk + 0.012, dur * 0.17, dur * 0.19)
    razor = unit(svf(colored(rng, n, 0.0), whistle * j * (0.85 + 0.25 * env), 28) * env)
    sheen = modes(n, pk - 0.02, np.array([4180, 6370, 9240]) * j, [0.11, 0.09, 0.06],
                  [1, .7, .4], attack=0.02) * hump(n, pk + 0.02, dur * 0.2, dur * 0.22)
    return mix(n, (air, 1.0), (body, weight), (razor, 0.42), (sheen, 0.10))


def steel(rng, n, at, f0, ring, jitter=0.015, attack=0.0002):
    """Struck katana: inharmonic partials, each a slightly detuned pair (shimmer)."""
    ratios = [1.0, 1.506, 1.984, 2.53, 3.11, 3.78, 4.62, 5.43, 6.68, 8.12]
    amps = [1.0, .85, .7, .75, .55, .5, .38, .3, .2, .12]
    f, d, a = [], [], []
    for k, (r, am) in enumerate(zip(ratios, amps)):
        fk = f0 * r * (1 + rng.uniform(-jitter, jitter))
        tk = ring / (1 + 0.22 * k) * rng.uniform(0.8, 1.15)
        f += [fk, fk + rng.uniform(2.5, 9.0)]
        d += [tk, tk * 0.9]
        g = am * rng.uniform(0.7, 1.15)
        a += [g, g * 0.65]
    return modes(n, at, f, d, a, attack)


def clang(rng, n, at, f0, ring):
    """Steel-on-steel contact: transient, micro-chatter, scrape and ring."""
    hit = burst(rng, n, at, 0.012, 2500, 14000, 0.00008)
    chatter = clicks(rng, n, at + 0.003, at + 0.03, 9, 2200, 9000, 0.002, 0.007)
    scrape = unit(burst(rng, n, at, 0.07, 3000, 9000, 0.003) * (0.3 + lumps(rng, n, 500)))
    return mix(n, (hit, 0.9), (chatter, 0.45), (scrape, 0.3),
               (steel(rng, n, at, f0, ring), 0.85))


def squelch(rng, n, at, t60, lo=350, hi=2800, rate=170):
    x = bp(colored(rng, n, 0.6), lo, hi) * (0.12 + lumps(rng, n, rate))
    wet = unit(x * decay(n, t60, at, 0.004))
    pops = bubbles(rng, n, at, at + t60 * 0.6, int(8 + t60 * 60), 250, 1300, 0.002, 0.008, 0.8)
    return mix(n, (wet, 1.0), (pops * decay(n, t60 * 1.3, at, 0.003), 0.4))


def slice_tx(rng, n, at, t60=0.04, f_from=7500, f_to=1800):
    t = times(n) - at
    fc = f_to + (f_from - f_to) * np.exp(-np.maximum(t, 0) / (t60 * 0.4))
    return unit(svf(colored(rng, n, 0.0), fc, 2.2) * decay(n, t60, at, 0.0006))


def thud(rng, n, at, f0, f1, t60, noise_hz=380):
    body = drop(n, at, f0, f1, t60 * 0.22, t60, drive=1.8)
    skin = burst(rng, n, at, t60 * 0.55, 45, noise_hz, 0.001, 0.5)
    return mix(n, (body, 1.0), (skin, 0.65))


def bone(rng, n, at, scale=1.0):
    """Dry snap: hard click, short high modes, then splinters."""
    f = np.array([1150, 2280, 3420, 4900]) * scale * rng.uniform(0.85, 1.15, 4)
    snap = modes(n, at, f, [0.035, 0.028, 0.02, 0.012], [1, .8, .55, .35], 0.0001)
    tick = burst(rng, n, at, 0.006, 1200, 9000, 0.00005)
    splinter = clicks(rng, n, at + 0.006, at + 0.075, 22, 900, 6500, 0.001, 0.006, 2.0, 1.7)
    return mix(n, (snap, 0.75), (tick, 1.0), (splinter, 0.55))


def cloth(rng, n, at, dur, lo=300, hi=4200, flutter=45):
    env = hump(n, dur * 0.4, dur * 0.3, dur * 0.35, at)
    return unit(bp(colored(rng, n, 0.7), lo, hi) * (0.25 + lumps(rng, n, flutter * 3)) * env)


def fire_layer(rng, n, dur):
    env = hump(n, dur * 0.4, dur * 0.26, dur * 0.42)
    roar = unit(svf(colored(rng, n, 1.2), 250 + 1900 * env, 0.9, "low") * env
                * (0.55 + lumps(rng, n, 38)))
    crack = clicks(rng, n, ON, dur * 0.88, 55, 1400, 8500, 0.0008, 0.005, 0.5)
    hiss = unit(hp(colored(rng, n, 0.0), 4500) * env * lumps(rng, n, 90))
    return mix(n, (roar, 1.0), (crack * np.sqrt(env), 0.55), (hiss, 0.2))


def arc_layer(rng, n, dur, env):
    """High-voltage arc: irregularly gated, mains-rate spitting noise and sparks."""
    gate = np.zeros(n)
    i = 0
    while i < n:
        m = int(rng.integers(ns(0.0008), ns(0.008)))
        gate[i:i + m] = rng.random() ** 2.5 * 1.6
        i += m
    gate = lp(gate, 2500, 1)
    f = 118 * (1 + 0.08 * (lumps(rng, n, 60) - 0.3))
    ph = np.cumsum(f) / SR
    pulses = np.exp(-((ph % 0.5) / 0.035))                # two discharges per cycle
    spit = unit(bp(colored(rng, n, 0.0), 1800, 11000) * (pulses + 0.25) * gate * env)
    buzz = unit(bp(np.tanh(6 * np.sin(TAU * ph) + 2 * colored(rng, n, 0.5)), 300, 3800) * gate * env)
    spark = clicks(rng, n, ON, dur * 0.85, 34, 2500, 11000, 0.0005, 0.003, 0.3)
    return mix(n, (spit, 1.0), (buzz, 0.4), (spark * env, 0.7))


def wood_hit(rng, n, at, freqs, t60, click_gain=0.5):
    f = np.array(freqs) * rng.uniform(0.97, 1.03, len(freqs))
    d = [t60 / (1 + 0.45 * k) for k in range(len(f))]
    a = [1 / (1 + 0.3 * k) for k in range(len(f))]
    return mix(n, (modes(n, at, f, d, a), 1.0),
               (burst(rng, n, at, 0.008, 900, 7000, 0.0001), click_gain))


def stick_slip(rng, n, at, dur, rate, freqs, t60):
    """Creak: irregular pulses exciting wooden/leather resonances."""
    exc = np.zeros(n)
    t = at
    while t < at + dur:
        place(exc, rng.standard_normal(24) * np.hanning(24), t, rng.uniform(0.4, 1))
        t += rng.uniform(0.7, 1.35) / rate
    res = modes(ns(t60 * 1.5), 0, freqs, [t60] * len(freqs), [1, .7, .5][:len(freqs)])
    return unit(fftconvolve(exc, res)[:n] * hump(n, dur * 0.55, dur * 0.4, dur * 0.35, at))


# --------------------------------------------------------------------------- combat
def swing_light(rng, n, d, v):
    j = [1.0, 1.09, 0.93][v]
    return sat(blade_air(rng, n, d, j, whistle=[6100, 6800, 5600][v]), 1.3)


def swing_heavy(rng, n, d, v):
    j = [1.0, 0.9][v]
    x = blade_air(rng, n, d, j, lo=280, hi=1900, whistle=3600, weight=0.8)
    low = whoosh(rng, n, 70 * j, 300 * j, d * 0.47, d * 0.22, d * 0.2, 1.0, 1.4)
    edge = whoosh(rng, n, 900 * j, 1500 * j, d * 0.5, d * 0.14, d * 0.14, 9, 0.3)
    return sat(mix(n, (x, 1.0), (low, 0.7), (edge, 0.35)), 1.6)


def swing_fire(rng, n, d, v):
    return sat(mix(n, (blade_air(rng, n, d, 0.95), 0.75), (fire_layer(rng, n, d), 0.9)), 1.6)


def swing_electric(rng, n, d, v):
    env = hump(n, d * 0.42, d * 0.3, d * 0.36)
    return sat(mix(n, (blade_air(rng, n, d, 1.05), 0.55), (arc_layer(rng, n, d, env), 0.9)), 1.7)


def swing_void(rng, n, d, v):
    env = hump(n, d * 0.55, d * 0.32, d * 0.19)
    t = times(n)
    sub = unit(np.tanh(2.2 * drop(n, ON, 95, 34, d * 0.35, d * 2.5)) * env)
    fc = 3200 * np.exp(-t / (d * 0.3)) + 130
    rip = unit(svf(colored(rng, n, 0.4), fc, 5.5) * env)
    delay = (0.0009 + 0.0035 * t / d) * SR                 # sweeping comb = "torn space"
    rip = unit(rip + 0.85 * np.interp(np.arange(n) - delay, np.arange(n), rip))
    tear = clicks(rng, n, d * 0.2, d * 0.7, 30, 300, 2200, 0.002, 0.01, 0.2)
    x = mix(n, (sub, 0.95), (rip, 0.85), (tear * env, 0.4),
            (blade_air(rng, n, d, 0.7, weight=0.6), 0.3))
    return reverb(sat(x, 1.5), rng, 0.3, 0.16, bright=1800)


def hit_flesh_light(rng, n, d, v):
    j = [1.0, 1.1, 0.9][v]
    x = mix(n, (slice_tx(rng, n, ON, 0.035, 8000 * j, 2000 * j), 0.95),
            (squelch(rng, n, ON + 0.008, d * 0.5, 450 * j, 3000 * j), 0.7),
            (thud(rng, n, ON + 0.004, 175 * j, 70, d * 0.5, 500), 0.75),
            (cloth(rng, n, ON, d * 0.55, 250, 1800), 0.35))
    return sat(x, 1.7)


def hit_flesh_heavy(rng, n, d, v):
    j = [1.0, 0.9][v]
    x = mix(n, (slice_tx(rng, n, ON, 0.055, 6000 * j, 900 * j), 0.85),
            (thud(rng, n, ON + 0.006, 150 * j, 42, d * 0.85, 650), 1.1),
            (squelch(rng, n, ON + 0.012, d * 0.65, 250 * j, 2400 * j, 140), 0.75),
            (bone(rng, n, ON + 0.014, 0.6 * j), 0.3))
    return sat(x, 2.2)


def hit_crit(rng, n, d, v):
    f0 = [2050, 2320][v]
    x = mix(n, (burst(rng, n, ON, 0.01, 3000, 15000, 0.00008), 0.8),
            (steel(rng, n, ON, f0, d * 1.3), 0.95),
            (thud(rng, n, ON + 0.003, 165, 48, d * 0.6, 700), 0.8),
            (slice_tx(rng, n, ON, 0.04), 0.5),
            (squelch(rng, n, ON + 0.015, d * 0.4), 0.35))
    return sat(x, 1.9)


def hit_fire(rng, n, d, v):
    env = decay(n, d * 0.85, ON, 0.012)
    whump = unit(svf(colored(rng, n, 1.0), 180 + 3800 * env ** 2, 0.8, "low") * env)
    sizzle = unit(hp(colored(rng, n, 0.0), 3500) * lumps(rng, n, 120) * decay(n, d, ON + 0.02, 0.01))
    x = mix(n, (thud(rng, n, ON, 140, 50, d * 0.55), 0.85), (whump, 1.0), (sizzle, 0.35),
            (clicks(rng, n, ON + 0.01, d * 0.85, 40, 1500, 8000, fall=1.5), 0.5))
    return sat(x, 1.8)


def hit_lightning(rng, n, d, v):
    env = decay(n, d * 0.95, ON, 0.001)
    crack = burst(rng, n, ON, 0.016, 900, 15000, 0.00006)
    x = mix(n, (crack, 1.0), (clicks(rng, n, ON, ON + 0.03, 14, 1800, 9000), 0.7),
            (arc_layer(rng, n, d, env), 0.85), (thud(rng, n, ON, 160, 55, d * 0.45), 0.65))
    return sat(x, 1.8)


def hit_void(rng, n, d, v):
    hit = 0.05
    t = times(n)
    suck = unit(bp(colored(rng, n, 0.8), 150, 1600) * np.where(t < hit, (t / hit) ** 3, 0))
    fc = 1800 * np.exp(-np.maximum(t - hit, 0) / 0.05) + 90
    warp = unit(svf(colored(rng, n, 0.5), fc, 6) * decay(n, d * 0.8, hit, 0.002))
    x = mix(n, (suck, 0.55), (drop(n, hit, 120, 30, 0.05, d * 0.9, drive=2.5), 1.0),
            (warp, 0.7), (burst(rng, n, hit, 0.02, 200, 4000), 0.5))
    return reverb(sat(x, 1.6), rng, 0.3, 0.2, bright=1500)


def parry_normal(rng, n, d, v):
    f0 = [1130, 1290][v]
    x = mix(n, (clang(rng, n, ON, f0, d * 1.3), 1.0), (thud(rng, n, ON, 200, 90, 0.06), 0.24))
    return reverb(sat(x, 1.5), rng, 0.25, 0.08, bright=8000)


def parry_perfect(rng, n, d, v):
    f0 = [1420, 1590][v]
    sing = steel(rng, n, ON + 0.002, f0, d * 2.6, 0.004, attack=0.006)
    high = modes(n, ON, [f0 * 4.02, f0 * 4.02 + 6, f0 * 5.99, f0 * 5.99 + 9],
                 [d, d * .9, d * .7, d * .6], [1, .8, .5, .4], 0.01)
    x = mix(n, (clang(rng, n, ON, f0 * 0.82, d * 0.6), 0.75), (sing, 1.05), (high, 0.34),
            (drop(n, ON, 110, 42, 0.03, 0.18, drive=2.0), 0.5))
    return reverb(sat(x, 1.3), rng, d * 0.85, 0.17, 0.012, 8000)


def blade_draw(rng, n, d, v):
    t = times(n)
    slide = np.interp(t, [0, 0.03, 0.17, 0.235, 0.265], [0, 0.45, 1.0, 0.75, 0])
    grain = 0.35 + lumps(rng, n, 420)
    src = colored(rng, n, 0.2) * grain
    res = sum(g * svf(src, f * (1 + 0.28 * np.clip(t / 0.25, 0, 1)), q)
              for f, q, g in ((2350, 18, 1.0), (3900, 24, .8), (6100, 26, .6), (8800, 20, .35)))
    scrape = unit(res * slide)
    hiss = unit(hp(src, 3000) * slide)
    saya = unit(sum(svf(src, np.full(n, f), 14) for f in (430.0, 760.0)) * slide)
    ring = steel(rng, n, 0.225, 2150, 0.2, 0.006, attack=0.004)
    x = mix(n, (scrape, 0.9), (hiss, 0.3), (saya, 0.3), (ring, 0.55),
            (clicks(rng, n, ON, 0.03, 5, 1500, 6000), 0.3))
    return reverb(x, rng, 0.2, 0.08, bright=8000)


def blade_sheath_click(rng, n, d, v):
    t = times(n)
    slide = unit(bp(colored(rng, n, 0.3), 2500, 8000) * np.clip(t / 0.04, 0, 1) * (t < 0.042))
    at = 0.045
    chink = modes(n, at, [2630, 2641, 4310, 4322, 6870, 9420], [.13, .12, .10, .09, .07, .045],
                  [1, .7, .8, .5, .45, .25], 0.0001)
    x = mix(n, (slide, 0.16), (chink, 0.9), (burst(rng, n, at, 0.007, 3000, 14000, 0.00005), 0.8),
            (wood_hit(rng, n, at, [590, 1320], 0.05, 0.0), 0.45))
    return reverb(x, rng, 0.14, 0.07, bright=9000)


def enemy_telegraph(rng, n, d, v):
    f = [5230, 5540, 7410, 7437, 9880, 11150]                 # minor-second rub = tension
    glint = modes(n, ON, f, [.3, .26, .24, .22, .15, .1], [1, .75, .65, .5, .35, .2], 0.006)
    glint *= 0.75 + 0.25 * np.sin(TAU * 31 * times(n))
    rise = hump(n, 0.085, 0.05, 0.11)
    whistle = unit(svf(colored(rng, n, 0.0), 3000 + 5200 * np.clip(times(n) / 0.11, 0, 1), 16) * rise)
    x = mix(n, (burst(rng, n, ON, 0.009, 4000, 14000), 0.55), (glint, 0.85), (whistle, 0.5),
            (steel(rng, n, ON, 1760, 0.22), 0.25))
    return reverb(x, rng, 0.22, 0.1, bright=9000)


# --------------------------------------------------------------------------- gore
def sever_limb(rng, n, d, v):
    j = [1.0, 0.91][v]
    x = mix(n, (slice_tx(rng, n, ON, 0.06, 7000 * j, 1100 * j), 0.8),
            (squelch(rng, n, ON + 0.01, d * 0.7, 300 * j, 3200 * j), 0.75),
            (bone(rng, n, 0.042 + 0.006 * v, 0.8 * j), 0.95),
            (thud(rng, n, 0.04, 140 * j, 45, d * 0.6, 800), 1.0))
    return sat(x, 2.1)


def sever_decap(rng, n, d, v):
    j = [0.88, 0.8][v]
    air = whoosh(rng, n, 350 * j, 2600 * j, 0.05, 0.035, 0.11, 4.5, 0.4)
    spurt_env = decay(n, d * 0.7, 0.085, 0.02) * (0.65 + 0.35 * np.sin(TAU * 13 * times(n)))
    spurt = unit(bp(colored(rng, n, 0.5), 700, 5200) * (0.35 + lumps(rng, n, 260)) * spurt_env)
    x = mix(n, (slice_tx(rng, n, ON, 0.075, 5200 * j, 700 * j), 0.85),
            (air, 0.6), (bone(rng, n, 0.038, 0.62 * j), 0.9),
            (thud(rng, n, 0.036, 118 * j, 36, d * 0.65, 700), 1.1),
            (squelch(rng, n, 0.03, d * 0.6, 220, 2000, 130), 0.7), (spurt, 0.6),
            (clicks(rng, n, 0.17, d * 0.9, 30, 600, 3800, fall=1.5), 0.25))
    return reverb(sat(x, 2.0), rng, 0.22, 0.09, bright=3500)


def blood_spray(rng, n, d, v):
    t = times(n)
    env = np.maximum(hump(n, 0.045, 0.025, d * 0.28), 0.55 * hump(n, d * 0.45, 0.04, d * 0.2))
    fc = (4200 - v * 700) * np.exp(-t / (d * 0.8)) + 700
    jet = unit(svf(colored(rng, n, 0.2), fc, 1.4) * env * (0.45 + lumps(rng, n, 230)))
    splat = clicks(rng, n, d * 0.18, d * 0.88, 75 + 20 * v, 500, 4200, 0.002, 0.009, 1.2, 1.3)
    drops = bubbles(rng, n, d * 0.25, d * 0.85, 26, 350, 1700, 0.002, 0.009, 0.6)
    x = mix(n, (jet, 1.0), (splat, 0.55), (drops, 0.3),
            (burst(rng, n, ON, 0.05, 150, 900, 0.004, 0.5), 0.4))
    return sat(x, 1.4)


def blood_drip(rng, n, d, v):
    f0 = [820, 1080, 650][v]
    t0 = 0.009
    drop_b = bubbles(rng, n, t0, t0, 1, f0, f0 * 1.001, 0.009, 0.0091, 0.45)
    splash = burst(rng, n, ON, 0.014, 900, 5200, 0.0004)
    after = bubbles(rng, n, d * 0.3, d * 0.62, 3, f0 * 1.4, f0 * 2.6, 0.002, 0.005, 0.5)
    x = mix(n, (drop_b, 0.65), (splash, 0.75), (after, 0.2),
            (wood_hit(rng, n, ON, [340, 910], 0.02, 0.0), 0.25))
    return reverb(x, rng, 0.09, 0.08, 0.004, 4000)


def bone_crack(rng, n, d, v):
    j = [1.0, 0.84, 1.17][v]
    second = [0.038, 0.052, 0.029][v]
    x = mix(n, (bone(rng, n, ON, j), 1.0), (bone(rng, n, second, j * 0.77), 0.7),
            (bone(rng, n, second + 0.035, j * 1.25), 0.35),
            (clicks(rng, n, 0.02, d * 0.75, 45, 700, 5000, 0.001, 0.007, 2.5, 1.5), 0.45),
            (thud(rng, n, ON, 220 * j, 90, 0.07, 700), 0.45))
    return sat(x, 1.8)


def bone_shatter_xray(rng, n, d, v):
    x = np.zeros(n)
    for at, sc, g in ((ON, 0.75, 1.0), (0.062, 0.95, 0.7), (0.115, 0.6, 0.85),
                      (0.19, 1.15, 0.5), (0.265, 0.7, 0.55), (0.34, 1.3, 0.3)):
        x += g * bone(rng, n, at, sc)
    crunch = unit(bp(colored(rng, n, 0.8), 180, 2600) * lumps(rng, n, 90) ** 2 * decay(n, 0.55, ON, 0.01))
    x = mix(n, (unit(x), 0.9), (crunch, 0.7),
            (clicks(rng, n, 0.03, 0.55, 110, 500, 5500, 0.001, 0.008, 2.0, 1.4), 0.45),
            (drop(n, ON, 95, 27, 0.14, 0.75, drive=2.4), 1.0),
            (thud(rng, n, 0.115, 130, 45, 0.2), 0.5))
    return reverb(sat(x, 1.8), rng, 0.55, 0.2, 0.015, 3000)


def impale_pierce(rng, n, d, v):
    plate = modes(n, ON, [640, 655, 1180, 1735, 2410, 3290, 4480],
                  [.13, .12, .10, .09, .075, .06, .04], [1, .8, .85, .7, .55, .4, .3], 0.0001)
    punch = burst(rng, n, ON, 0.018, 700, 9000, 0.00006)
    slide = unit(slice_tx(rng, n, 0.04, 0.16, 4200, 600) * (0.3 + lumps(rng, n, 200)))
    x = mix(n, (plate, 1.15), (punch, 1.1), (slide, 0.6),
            (squelch(rng, n, 0.055, 0.22, 250, 2200, 120), 0.8),
            (thud(rng, n, 0.05, 130, 46, 0.2, 600), 0.75))
    return sat(x, 1.9)


def impale_rip_out(rng, n, d, v):
    t = times(n)
    pull = np.interp(t, [0, 0.02, 0.13, 0.17, d], [0, 0.4, 1.0, 0.15, 0])
    fc = 450 + 2600 * np.clip(t / 0.16, 0, 1) ** 2
    suck = unit(svf(colored(rng, n, 0.5), fc, 3.2) * pull * (0.15 + lumps(rng, n, 150)))
    pop = drop(n, 0.155, 420, 110, 0.012, 0.07)
    x = mix(n, (suck, 1.0), (squelch(rng, n, ON, 0.2, 300, 1900), 0.55), (pop, 0.65),
            (slice_tx(rng, n, 0.15, 0.08, 6500, 1500), 0.65),
            (squelch(rng, n, 0.158, 0.16, 600, 4200, 240), 0.7),
            (clicks(rng, n, 0.18, 0.3, 22, 700, 3500), 0.3),
            (steel(rng, n, 0.16, 2480, 0.12), 0.12))
    return sat(x, 1.8)


def kick_heavy(rng, n, d, v):
    x = mix(n, (drop(n, ON, 165, 38, 0.028, 0.26, 0.0008, 2.6), 1.0),
            (burst(rng, n, ON, 0.035, 150, 2300, 0.0004, 0.4), 0.75),
            (burst(rng, n, ON, 0.11, 40, 240, 0.002, 0.6), 0.7),
            (cloth(rng, n, ON, 0.12, 500, 3500), 0.3),
            (bone(rng, n, ON + 0.006, 0.45), 0.16))
    return sat(x, 2.3)


def body_slam_stone(rng, n, d, v):
    stone = modes(n, 0.014, [390, 860, 1540, 2730], [.09, .07, .05, .03], [1, .7, .55, .4], 0.0001)
    debris = clicks(rng, n, 0.07, 0.56, 70, 900, 5200, 0.002, 0.011, 2.5, 1.6)
    grit = unit(bp(colored(rng, n, 0.6), 900, 6000) * lumps(rng, n, 120) * decay(n, 0.4, 0.03, 0.02))
    x = mix(n, (thud(rng, n, ON, 115, 34, 0.42, 520), 1.2),
            (burst(rng, n, 0.013, 0.025, 800, 11000, 0.00008), 0.7), (stone, 0.55),
            (cloth(rng, n, ON, 0.2), 0.3), (debris, 0.38), (grit, 0.2),
            (thud(rng, n, 0.105, 95, 45, 0.16), 0.4))
    return reverb(sat(x, 2.0), rng, 0.45, 0.13, 0.014, 3500)


def finisher_hit(rng, n, d, v):
    at = 0.045
    air = whoosh(rng, n, 500, 4200, 0.035, 0.022, 0.015, 2.0)
    x = mix(n, (air, 0.45), (slice_tx(rng, n, at, 0.09, 8000, 800), 0.85),
            (clang(rng, n, at, 1240, 0.5), 0.55), (bone(rng, n, at + 0.012, 0.7), 0.7),
            (squelch(rng, n, at + 0.01, 0.34, 250, 2800), 0.75),
            (thud(rng, n, at, 150, 44, 0.26, 800), 1.0),
            (drop(n, at + 0.02, 78, 26, 0.16, 0.62, 0.008, 2.0), 0.9))
    return reverb(sat(x, 1.9), rng, 0.5, 0.14, 0.014, 4500)


def enemy_kill(rng, n, d, v):
    j = [1.0, 0.88][v]
    x = mix(n, (thud(rng, n, ON, 125 * j, 42, 0.15, 500), 1.0),
            (cloth(rng, n, ON, d * 0.8, 250, 3000), 0.35))
    for k, at in enumerate([0.03, 0.055 + 0.01 * v, 0.092, 0.135]):   # lacquered plates
        plate = wood_hit(rng, n, at, np.array([520, 1270, 2350]) * j * rng.uniform(.85, 1.2), 0.055, 0.6)
        buckle = modes(n, at, rng.uniform(2200, 5200, 4), [.045] * 4, [1, .7, .5, .3])
        x += (0.5 - 0.07 * k) * plate + 0.14 * buckle
    return reverb(sat(x, 1.8), rng, 0.2, 0.09, bright=3500)


def player_hurt(rng, n, d, v):
    j = [1.0, 0.9][v]
    x = mix(n, (burst(rng, n, ON, 0.05, 120, 1500 * j, 0.0006, 0.5), 0.9),
            (drop(n, ON, 135 * j, 52, 0.03, 0.17, drive=2.2), 1.0),
            (cloth(rng, n, ON, 0.1, 300, 2200), 0.25),
            (drop(n, 0.105, 78 * j, 44, 0.04, 0.15, 0.006), 0.55),
            (burst(rng, n, 0.105, 0.13, 50, 260, 0.012, 1.0), 0.4))
    return lp(sat(x, 2.0), 4200)


# --------------------------------------------------------------------------- movement
def footstep_stone(rng, n, d, v):
    j = [1.0, 1.12, 0.9, 1.05][v]
    toe = 0.022 + 0.004 * v
    x = mix(n, (burst(rng, n, ON, 0.014, 900 * j, 6500 * j, 0.0003), 0.8),
            (burst(rng, n, ON, 0.035, 120, 520 * j, 0.001, 0.4), 0.9),
            (burst(rng, n, toe, 0.018, 1500 * j, 7500, 0.001), 0.4),
            (clicks(rng, n, ON, d * 0.7, 18, 2200, 8000, 0.0006, 0.003), 0.25))
    return sat(x, 1.3)


def footstep_wood(rng, n, d, v):
    j = [1.0, 1.14, 0.89][v]
    x = mix(n, (wood_hit(rng, n, ON, np.array([215, 405, 690, 1190]) * j, d * 0.7, 0.35), 1.0),
            (burst(rng, n, ON, 0.025, 90, 450, 0.001, 0.4), 0.5),
            (burst(rng, n, 0.024, 0.02, 1400, 6000, 0.002), 0.18))
    return sat(x, 1.3)


def dash_whoosh(rng, n, d, v):
    j = [1.0, 1.13][v]
    wind = whoosh(rng, n, 250 * j, 2100 * j, d * 0.38, d * 0.22, d * 0.26, 1.2, 0.8)
    flap = cloth(rng, n, ON, d * 0.85, 350, 5200, 55)
    low = whoosh(rng, n, 80, 280, d * 0.35, d * 0.2, d * 0.25, 1.0, 1.5)
    return sat(mix(n, (wind, 1.0), (flap, 0.55), (low, 0.45),
                   (burst(rng, n, ON, 0.025, 600, 3500, 0.002), 0.2)), 1.3)


def jump_up(rng, n, d, v):
    x = mix(n, (cloth(rng, n, ON, 0.12, 500, 5500, 70), 0.85),
            (burst(rng, n, ON, 0.025, 110, 420, 0.002, 0.5), 0.65),
            (clicks(rng, n, ON, 0.04, 10, 1800, 6000, 0.001, 0.003), 0.3),
            (whoosh(rng, n, 300, 1400, 0.07, 0.035, 0.035), 0.4))
    return x


def prop_grab(rng, n, d, v):
    x = mix(n, (wood_hit(rng, n, ON, [470, 1080, 1950], 0.04, 0.5), 0.8),
            (wood_hit(rng, n, 0.026, [620, 1410], 0.025, 0.3), 0.45),
            (burst(rng, n, ON, 0.028, 300, 2600, 0.001, 0.5), 0.55),
            (stick_slip(rng, n, 0.03, 0.06, 190, [820, 1650], 0.012), 0.22))
    return sat(x, 1.4)


def prop_throw(rng, n, d, v):
    air = whoosh(rng, n, 320, 2300, d * 0.4, d * 0.23, d * 0.25, 2.2, 0.6)
    tumble = 0.7 + 0.3 * np.sin(TAU * 27 * times(n))
    low = whoosh(rng, n, 100, 420, d * 0.4, d * 0.2, d * 0.24, 1.0, 1.3)
    return sat(mix(n, (air * tumble, 1.0), (low * tumble, 0.55), (cloth(rng, n, ON, 0.07), 0.3)), 1.3)


# --------------------------------------------------------------------------- environment
def bamboo_cut(rng, n, d, v):
    j = [1.0, 1.16, 0.87][v]
    tube = modes(n, ON + 0.002, np.array([438, 452, 1135, 1910, 2980]) * j,
                 [d * .65, d * .55, d * .42, d * .3, d * .2], [1, .6, .8, .5, .3], 0.0002)
    crack = burst(rng, n, ON, 0.012, 900, 10000, 0.00006)
    fibres = clicks(rng, n, ON + 0.008, d * 0.55, 34, 1200, 6500, 0.001, 0.005, 2.0, 1.5)
    x = mix(n, (tube, 1.0), (crack, 0.85), (fibres, 0.4),
            (slice_tx(rng, n, ON, 0.03, 8000, 2500), 0.35),
            (burst(rng, n, ON, 0.04, 140, 420, 0.0006), 0.5))
    return reverb(sat(x, 1.8), rng, 0.13, 0.08, 0.005, 5000)


def shards(rng, n, d, count, f_lo, f_hi, t_lo, t_hi):
    """Fragments hitting the floor, each bouncing with shrinking gaps."""
    out = np.zeros(n)
    for _ in range(count):
        at = 0.015 + (d * 0.66) * rng.random() ** 1.5
        base = np.exp(rng.uniform(np.log(f_lo), np.log(f_hi)))
        ring = rng.uniform(t_lo, t_hi)
        gain = rng.uniform(0.2, 1.0) * np.exp(-at / (d * 0.7))
        gap = rng.uniform(0.025, 0.09)
        for _b in range(int(rng.integers(1, 4))):
            m = ns(ring * 1.3)
            ping = modes(m, 0, base * np.array([1, 1.73, 2.61]) * rng.uniform(.98, 1.02),
                         [ring, ring * .7, ring * .45], [1, .6, .35], 0.0001)
            ping += 0.5 * rng.standard_normal(m) * np.exp(-times(m) / 0.0007)
            place(out, ping, at, gain)
            at += gap
            gap *= 0.6
            gain *= 0.5
    return unit(out)


def ceramic_shatter(rng, n, d, v):
    j = [1.0, 0.86][v]
    jar = modes(n, ON, np.array([760, 1645, 2710, 4120]) * j, [.09, .07, .055, .035],
                [1, .8, .6, .4], 0.0001)
    x = mix(n, (burst(rng, n, ON, 0.022, 600, 11000, 0.00006), 1.0), (jar, 0.75),
            (burst(rng, n, ON, 0.07, 110, 700, 0.001, 0.4), 0.55),
            (shards(rng, n, d, 30 + 8 * v, 1500 * j, 6200 * j, 0.018, 0.06), 0.8),
            (clicks(rng, n, 0.02, d * 0.7, 55, 1800, 7000, fall=2.0, skew=1.8), 0.25))
    return reverb(sat(x, 1.7), rng, 0.28, 0.1, 0.01, 6000)


def glass_shatter(rng, n, d, v):
    j = [1.0, 1.12][v]
    burst_hf = burst(rng, n, ON, 0.06, 3200 * j, 15000, 0.00006)
    pane = modes(n, ON, rng.uniform(2200, 7800, 9) * j, rng.uniform(0.03, 0.11, 9),
                 rng.uniform(0.4, 1, 9), 0.0001)
    x = mix(n, (burst_hf, 1.0), (pane, 0.55),
            (shards(rng, n, d, 44, 3200 * j, 9800 * j, 0.03, 0.12), 0.8),
            (clicks(rng, n, 0.01, d * 0.65, 70, 4000, 13000, 0.0008, 0.004, 1.5, 1.7), 0.35),
            (burst(rng, n, ON, 0.03, 400, 1800, 0.0004), 0.3))
    return reverb(sat(x, 1.4), rng, 0.25, 0.1, 0.008, 9000)


def paper_rip(rng, n, d, v):
    j = [1.0, 0.87][v]
    env = np.interp(times(n), [0, ON, d * 0.12, d * 0.45, d * 0.62, d * 0.78], [0, .7, 1, .8, .25, 0])
    fibres = clicks(rng, n, ON, d * 0.66, 190, 1800 * j, 9500 * j, 0.0006, 0.003, 0.0, 0.9)
    sheet = unit(bp(colored(rng, n, 0.2), 1400 * j, 8500 * j) * (0.2 + lumps(rng, n, 330)) * env)
    creak = stick_slip(rng, n, d * 0.3, d * 0.55, 85 * j, [540 * j, 930 * j, 1620 * j], 0.022)
    x = mix(n, (fibres * env, 0.85), (sheet, 0.8), (creak, 0.3),
            (burst(rng, n, ON, 0.05, 180, 800, 0.001, 0.4), 0.35))
    return sat(x, 1.4)


def prop_bump(rng, n, d, v):
    freqs = [[295, 672, 1240], [545, 1185, 2130]][v]          # wood, then clay
    x = mix(n, (wood_hit(rng, n, ON, freqs, d * 0.65, 0.35), 1.0),
            (burst(rng, n, ON, 0.03, 90, 500, 0.001, 0.4), 0.4))
    return reverb(sat(x, 1.3), rng, 0.11, 0.07, 0.004, 4000)


def water_splash(rng, n, d, v):
    j = [1.0, 0.85][v]
    t = times(n)
    slap = unit(svf(colored(rng, n, 0.3), 900 + 4800 * np.exp(-t / 0.06), 0.8, "low")
                * decay(n, d * 0.55, ON, 0.004))
    spray = unit(bp(colored(rng, n, 0.0), 1800, 8000) * lumps(rng, n, 140) * hump(n, 0.08, 0.05, d * 0.3))
    x = mix(n, (slap, 0.85), (drop(n, ON + 0.01, 260 * j, 95, 0.03, 0.11, 0.004), 0.55),
            (bubbles(rng, n, 0.025, d * 0.6, 55, 320 * j, 2100 * j, 0.004, 0.016), 0.85),
            (spray, 0.35),
            (bubbles(rng, n, d * 0.45, d * 0.86, 14, 900, 2600, 0.002, 0.007, 0.5), 0.3))
    return reverb(sat(x, 1.4), rng, 0.2, 0.08, 0.008, 5000)


def temple_bell(rng, n, d, v):
    """Bonsho: low inharmonic partials in close pairs, whose beating is the 'unari'."""
    f0 = 98.0
    table = [(1.0, .75, 12, .9), (2.03, 1.0, 9, 1.4), (2.74, .6, 7, 2.1), (3.52, .62, 6, 1.7),
             (4.21, .34, 4.2, 2.6), (5.43, .34, 3.2, 3.1), (6.82, .2, 2.2, 3.7),
             (8.33, .15, 1.4, 4.4), (11.19, .09, 0.8, 5.0), (14.3, .05, 0.45, 6.0)]
    t = times(n - ns(ON))
    out = np.zeros((2, n))
    atk = 1 - np.exp(-t / 0.004)
    for k, (r, a, t60, beat) in enumerate(table):
        a_env = a * np.exp(-6.91 * t / t60) * atk
        p1 = np.sin(TAU * f0 * r * t)
        p2 = np.sin(TAU * (f0 * r + beat) * t)
        pan = 0.3 * (-1) ** k if k else 0.0
        out[0, ns(ON):] += a_env * ((1 + pan) * p1 + 0.55 * (1 - pan) * p2)
        out[1, ns(ON):] += a_env * ((1 - pan) * p1 + 0.55 * (1 + pan) * p2)
    out = unit(out)
    strike = mix(n, (burst(rng, n, ON, 0.09, 70, 700, 0.002, 0.5), 0.75),
                 (burst(rng, n, ON, 0.018, 900, 4500, 0.0004), 0.28),
                 (drop(n, ON, 130, 70, 0.02, 0.16), 0.45))
    x = out + 0.5 * strike
    return reverb_st(x, rng, 2.6, 0.2, 0.022, 3200)


# --------------------------------------------------------------------------- cinematic
def harmonics(f, count, tilt, detune=1.0):
    ph = TAU * np.cumsum(f * detune) / SR
    return sum(np.sin(k * ph) / k ** tilt for k in range(1, count + 1))


def slowmo_enter(rng, n, d, v):
    t = times(n)
    f = 30 + 230 * np.exp(-t / 0.15)
    env = np.clip(t / 0.012, 0, 1) * np.exp(-np.maximum(t - 0.12, 0) / 0.26)
    air = unit(svf(colored(rng, n, 0.4), 90 + 7500 * np.exp(-t / 0.09), 1.6, "low") * env)
    out = []
    for det in (0.994, 1.006):
        tone = unit(np.tanh(1.5 * harmonics(f, 6, 1.5, det)) * env)
        out.append(mix(n, (tone, 0.8), (air, 0.5), (drop(n, ON, 120, 28, 0.13, 0.9, 0.01), 0.75),
                       (burst(rng, n, ON, 0.05, 500, 6000, 0.001), 0.25)))
    return reverb_st(sat(np.vstack(out), 1.4), rng, 0.55, 0.22, bright=2200)


def slowmo_exit(rng, n, d, v):
    t = times(n)
    snap = 0.29
    env = np.where(t < snap, np.exp((t - snap) / 0.075), np.exp(-(t - snap) / 0.012))
    fc = 180 + 7800 * np.clip(t / snap, 0, 1) ** 2.4
    tone = unit(np.tanh(harmonics(35 + 260 * np.clip(t / snap, 0, 1) ** 3, 5, 1.4)) * env)
    out = []
    for c in range(2):
        air = unit(svf(colored(rng, n, 0.3), fc * (1 + 0.05 * c), 2.4) * env)
        out.append(mix(n, (air, 1.0), (tone, 0.4),
                       (burst(rng, n, snap, 0.02, 1500, 13000, 0.0001), 0.75),
                       (drop(n, snap, 140, 55, 0.015, 0.09, 0.0006), 0.7)))
    return reverb_st(sat(np.vstack(out), 1.4), rng, 0.14, 0.09, 0.006, 7000)


def ability_gravity(rng, n, d, v):
    t = times(n)
    hit = 0.42
    env = np.where(t < hit, (np.clip(t / hit, 0, 1)) ** 2.2, np.exp(-(t - hit) / 0.07))
    fc = 2600 * np.exp(-t / 0.2) + 110
    out = []
    for c, det in enumerate((0.992, 1.008)):
        f = 38 + 55 * np.clip(t / hit, 0, 1) ** 2
        swell = unit(np.tanh(1.8 * harmonics(f, 5, 1.3, det)) * env)
        vort = unit(svf(colored(rng, n, 0.6), fc * (1 + 0.12 * c), 5) * env
                    * (0.6 + 0.4 * np.sin(TAU * np.cumsum(5 + 26 * t / d) / SR + 2.5 * c)))
        out.append(mix(n, (swell, 0.9), (vort, 0.75),
                       (drop(n, hit, 115, 30, 0.035, 0.24, drive=2.4), 1.0),
                       (burst(rng, n, hit, 0.05, 100, 1200), 0.35)))
    return reverb_st(sat(np.vstack(out), 1.5), rng, 0.4, 0.17, bright=2500)


def ability_blade(rng, n, d, v):
    t = times(n)
    env = hump(n, 0.19, 0.11, 0.2)
    pan = np.clip((t - 0.04) / 0.34, 0, 1)
    ratios = [1, 1.498, 2.007, 2.67, 3.01, 4.03, 5.34]
    shim = np.zeros(n)
    for k, r in enumerate(ratios):
        f = 620 * r * (1 + 0.22 * np.clip(t / 0.3, 0, 1))
        for det in (-3.5, 3.5):
            shim += np.sin(TAU * np.cumsum(f + det * (1 + k)) / SR + rng.uniform(0, TAU)) / (1 + 0.5 * k)
    shim = unit(shim * env)
    air = whoosh(rng, n, 700, 6500, 0.19, 0.1, 0.16, 2.0, 0.4)
    hum = unit(bp(np.tanh(3 * harmonics(np.full(n, 104.0), 8, 1.0)), 150, 1800) * env)
    body = mix(n, (shim, 0.65), (air, 0.9), (hum, 0.4), (steel(rng, n, 0.17, 1850, 0.4), 0.3))
    st = np.vstack([body * np.cos(pan * np.pi / 2 * 0.8 + 0.15),
                    body * np.sin(pan * np.pi / 2 * 0.8 + 0.15)])
    return reverb_st(st, rng, 0.35, 0.18, bright=8000)


def ability_shockwave(rng, n, d, v):
    t = times(n)
    out = []
    for c in range(2):
        blast = unit(svf(colored(rng, n, 0.3), 160 + 9000 * np.exp(-t / 0.045), 0.8, "low")
                     * decay(n, 0.34, ON, 0.0015))
        wind = whoosh(rng, n, 150, 1500, 0.11, 0.07, 0.17, 1.0, 0.9)
        out.append(mix(n, (blast, 1.0), (drop(n, ON, 140, 28, 0.06, 0.45, drive=2.6), 1.1),
                       (burst(rng, n, ON, 0.012, 1500, 12000, 0.00008), 0.5), (wind, 0.45)))
    return reverb_st(sat(np.vstack(out), 1.9), rng, 0.45, 0.16, bright=3000)


def ability_cast(rng, n, d, v):
    out = np.zeros((2, n))
    for k, (at, f) in enumerate(((0.005, 1760.0), (0.055, 2349.3), (0.11, 2637.0),
                                 (0.165, 3520.0), (0.22, 4698.6))):      # wind chimes
        ch = modes(n, at, [f, f + 4, f * 2.76, f * 5.40], [.45, .4, .2, .08], [1, .6, .35, .12], 0.001)
        ch += 0.25 * burst(rng, n, at, 0.006, 3000, 11000)
        p = [0.25, 0.75, 0.4, 0.65, 0.5][k]
        out[0] += (1 - p) * ch * (1 - 0.08 * k)
        out[1] += p * ch * (1 - 0.08 * k)
    out = unit(out)
    for c in range(2):
        wind = whoosh(rng, n, 500, 3600, 0.17 + 0.02 * c, 0.1, 0.15, 2.5, 0.6)
        out[c] += 0.6 * wind
    return reverb_st(out, rng, 0.45, 0.22, bright=8000)


def boss_phase(rng, n, d, v):
    t = times(n)
    env = np.clip(t / 0.24, 0, 1) ** 1.5 * np.where(t < 0.92, 1, np.exp(-(t - 0.92) / 0.16))
    bend = 1 - 0.06 * np.exp(-t / 0.18) - 0.05 * np.clip((t - 0.95) / 0.4, 0, 1)
    vib = 1 + 0.006 * np.sin(TAU * 4.6 * t) * np.clip((t - 0.3) / 0.3, 0, 1)
    out = []
    for c in range(2):
        voices = sum(harmonics(f0 * bend * vib, 28, 0.85, det)
                     for f0, det in ((73.4, 0.997 + 0.006 * c), (73.4, 1.004 - 0.008 * c), (110.0, 1.001)))
        breath = colored(rng, n, 0.5)
        src = unit(voices) + 0.12 * breath
        horn = sum(g * svf(src, np.full(n, f), q) for f, q, g in ((230, 3, 1.0), (560, 4, .8), (1150, 6, .35)))
        horn = unit(np.tanh(2 * unit(horn + 0.5 * lp(src, 180))) * env)
        roar = unit(lp(colored(rng, n, 1.6), 240) * (0.55 + 0.45 * np.sin(TAU * 29 * t + c))
                    * (0.4 + lumps(rng, n, 22)) * env)
        sub = unit(np.sin(TAU * np.cumsum(36.7 * bend) / SR) * env)
        out.append(mix(n, (horn, 1.0), (roar, 0.45), (sub, 0.6),
                       (thud(rng, n, ON, 100, 37, 0.55, 500), 0.65)))
    return reverb_st(sat(np.vstack(out), 1.4), rng, 1.0, 0.2, 0.025, 2200)


def taiko_drum(rng, n, d, v):
    f0 = [57.0, 67.0][v]
    t = times(n - ns(ON))
    bend = 1 + 0.28 * np.exp(-t / 0.035)
    ph = TAU * np.cumsum(f0 * bend) / SR
    head = np.zeros(n)
    for r, a, t60 in ((1.0, 1.0, 2.7), (1.59, .62, 1.5), (2.14, .42, 1.05), (2.30, .3, 0.85),
                      (2.65, .24, 0.45), (2.92, .2, 0.36), (3.50, .14, 0.26), (4.15, .1, 0.18)):
        head[ns(ON):] += a * np.sin(r * ph) * np.exp(-6.91 * t / t60)
    head[ns(ON):] *= 1 - np.exp(-t / 0.0015)
    shell = modes(n, ON, np.array([148, 263, 431, 702]) * (1 + 0.07 * v), [1.5, 1.0, .6, .3],
                  [1, .7, .45, .25], 0.001)
    slap = burst(rng, n, ON, 0.055, 180, 3200, 0.0005, 0.4)
    stick = burst(rng, n, ON, 0.012, 1500, 8000, 0.0001)
    x = mix(n, (unit(head), 1.0), (shell, 0.34), (slap, 0.6), (stick, 0.32))
    st = widen(sat(x, 1.9), rng, 0.14)
    return reverb_st(st, rng, 1.8, 0.22, 0.022, 2600)


def pluck(rng, n, at, f0, t60, pos=0.18):
    """Koto-like string: pluck-position comb, stiffness, faster-dying highs."""
    out = np.zeros(n)
    i = ns(at)
    t = times(n - i)
    bend = 1 + 0.006 * np.exp(-t / 0.035)
    ph = TAU * np.cumsum(f0 * bend) / SR
    for k in range(1, 22):
        fk = k * f0 * np.sqrt(1 + 0.00012 * k * k)
        if fk > 14000:
            break
        a = np.sin(np.pi * k * pos) / k ** 1.15
        out[i:] += a * np.sin(ph * fk / f0) * np.exp(-6.91 * t * (1 + 0.22 * (k - 1)) / t60)
    out[i:] *= 1 - np.exp(-t / 0.0008)
    return mix(n, (unit(out), 1.0), (burst(rng, n, at, 0.012, 1200, 6000, 0.0002), 0.16))


def victory_sting(rng, n, d, v):
    """Yo-scale cadence A-B-D-E resolving to an open D, with breathy flute and rin bell."""
    st = np.zeros((2, n))

    def put(sig, pan):
        st[0] += np.cos(pan * np.pi / 2) * sig
        st[1] += np.sin(pan * np.pi / 2) * sig

    for k, (at, f) in enumerate(((0.005, 440.0), (0.2, 493.88), (0.395, 587.33), (0.61, 659.25))):
        put(pluck(rng, n, at, f, 1.0) * (0.62 + 0.06 * k), 0.35 + 0.1 * k)
    for off, f, g, pan in ((0.0, 146.83, .85, .45), (0.012, 220.0, .55, .3),
                           (0.026, 440.0, .45, .68), (0.04, 587.33, .8, .55)):
        put(pluck(rng, n, 0.9 + off, f, 2.0) * g, pan)
    t = times(n)
    env = np.clip((t - 0.92) / 0.22, 0, 1) * np.exp(-np.maximum(t - 1.55, 0) / 0.28)
    vib = 1 + 0.007 * np.sin(TAU * 5.1 * t) * np.clip((t - 1.2) / 0.3, 0, 1)
    flute = harmonics(587.33 * vib, 1, 1) + 0.22 * np.sin(2 * TAU * np.cumsum(587.33 * vib) / SR) \
        + 0.09 * np.sin(3 * TAU * np.cumsum(587.33 * vib) / SR)
    breath = unit(svf(colored(rng, n, 0.2), 587.33 * vib * 2, 7))
    put(unit((unit(flute) + 0.28 * breath) * env) * 0.34, 0.5)
    rin = modes(n, 0.9, [1174.7, 1177.4, 3240, 3249, 5990], [2.6, 2.4, 1.3, 1.2, .6],
                [1, .8, .4, .3, .12], 0.002)
    put(rin * 0.3, 0.62)
    put(drop(n, 0.9, 88, 70, 0.05, 0.6, 0.006) * 0.3, 0.5)
    return reverb_st(st, rng, 1.3, 0.2, 0.02, 4500)


# --------------------------------------------------------------------------- ui
def ui_click(rng, n, d, v):
    x = mix(n, (modes(n, ON, [1270, 2485, 3930, 5610], [.038, .026, .018, .011],
                      [1, .75, .45, .25], 0.0001), 1.0),
            (burst(rng, n, ON, 0.004, 2000, 9000, 0.00005), 0.55))
    return x


def ui_hover(rng, n, d, v):
    return mix(n, (modes(n, ON, [1850, 3120], [.016, .01], [1, .4], 0.0008), 0.8),
               (burst(rng, n, ON, 0.006, 1800, 5200, 0.0008), 0.35))


def ui_equip(rng, n, d, v):
    at = 0.038
    lock = modes(n, at, [1880, 1893, 3340, 5170, 7600], [.085, .08, .065, .045, .03],
                 [1, .6, .7, .45, .2], 0.0001)
    x = mix(n, (burst(rng, n, ON, 0.022, 2500, 7500, 0.002), 0.28),
            (clicks(rng, n, ON, 0.03, 5, 2500, 6000, 0.001, 0.003), 0.25),
            (lock, 0.85), (burst(rng, n, at, 0.008, 1800, 12000, 0.00005), 0.75),
            (burst(rng, n, at, 0.028, 200, 800, 0.0004), 0.45))
    return x


# --------------------------------------------------------------------------- ambience (circular = seamless)
def cfilt(x, lo=None, hi=None, order=2):
    """Zero-phase Butterworth-shaped filtering with wrap-around (loop safe)."""
    n = len(x)
    f = np.fft.rfftfreq(n, 1 / SR)
    h = np.ones_like(f)
    if lo:
        r = (f / lo) ** (2 * order)
        h *= np.sqrt(r / (1 + r))
    if hi:
        h *= 1 / np.sqrt(1 + (f / hi) ** (2 * order))
    return np.fft.irfft(np.fft.rfft(x) * h, n)


def wrap_add(buf, sig, start, gain):
    np.add.at(buf, (start + np.arange(len(sig))) % len(buf), gain * sig)


def periodic_lfo(rng, n, cycles):
    """Smooth 0..1 modulator with a whole number of cycles per loop."""
    u = np.arange(n) / n
    y = sum(rng.uniform(0.5, 1) / (1 + 0.25 * i) * np.sin(TAU * (c * u + rng.random()))
            for i, c in enumerate(cycles))
    return (y - y.min()) / (y.max() - y.min())


def rms_norm(x):
    return x / np.sqrt(np.mean(x ** 2))


def ambience(rng, n, d, v):
    out = np.zeros((2, n))
    gust = periodic_lfo(rng, n, [2, 3, 5])
    for c in range(2):                                            # air tone + breeze
        out[c] += 0.16 * rms_norm(cfilt(colored(rng, n, 1.0), 90, 900))
        local = 0.75 * gust + 0.25 * periodic_lfo(rng, n, [7, 11])
        leaves = cfilt(colored(rng, n, 0.8), 1100, 4800)
        flutter = 0.7 + 0.3 * periodic_lfo(rng, n, [97, 151, 233])
        out[c] += 0.48 * rms_norm(leaves * flutter * (0.1 + local ** 2))
        out[c] += 0.32 * rms_norm(cfilt(colored(rng, n, 1.0), 250, 1100) * (0.3 + local))
    leaf = np.zeros((2, n))                                       # individual leaf ticks
    weight = (0.12 + gust ** 2)
    weight /= weight.sum()
    for start in rng.choice(n, 1500, p=weight):
        m = int(rng.integers(ns(0.004), ns(0.022)))
        g = rng.standard_normal(m) * np.hanning(m) ** 2
        g = bp(g, rng.uniform(1800, 3500), rng.uniform(4500, 8000), 1)
        pan, amp = rng.random(), rng.random() ** 3
        wrap_add(leaf[0], g, int(start), amp * (1 - pan))
        wrap_add(leaf[1], g, int(start), amp * pan)
    out += 0.3 * np.vstack([rms_norm(leaf[0]), rms_norm(leaf[1])])

    water = np.zeros((2, n))                                      # distant trickle, right of centre
    swell = 0.5 + 0.5 * periodic_lfo(rng, n, [4, 9, 13])
    for _ in range(int(d * 42)):
        start = int(rng.integers(n))
        tau = rng.uniform(0.004, 0.016)
        m = ns(tau * 6)
        t = times(m)
        f0 = np.exp(rng.uniform(np.log(520), np.log(1900)))
        g = np.sin(TAU * np.cumsum(f0 * (1 + 0.3 * t / (tau * 4))) / SR)
        g *= np.exp(-t / tau) * (1 - np.exp(-t / 0.0015))
        amp = (0.25 + 0.75 * rng.random() ** 2) * swell[start]
        pan = rng.uniform(0.55, 0.85)
        wrap_add(water[0], g, start, amp * (1 - pan))
        wrap_add(water[1], g, start, amp * pan)
    for c in range(2):
        stream = rms_norm(cfilt(colored(rng, n, 0.3), 900, 2600) * (0.5 + 0.5 * swell))
        water[c] = cfilt(water[c], 300, 2800)
        water[c] = water[c] / np.sqrt(np.mean(water ** 2) + 1e-12) + stream * (0.2 + 0.2 * c)
        ir = make_ir(rng, 0.9, 0.02, 3000)                       # circular reverb
        wet = np.fft.irfft(np.fft.rfft(water[c]) * np.fft.rfft(ir, n), n)
        out[c] += 0.34 * (0.6 * water[c] + 0.5 * wet)
    return out


# --------------------------------------------------------------------------- loudness
def lufs(x):
    """ITU-R BS.1770-4 integrated loudness, 48 kHz, x shaped (ch, n)."""
    y = lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285],
                [1.0, -1.69065929318241, 0.73248077421585], np.atleast_2d(x), axis=1)
    y = lfilter([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621], y, axis=1)
    size, hop = ns(0.4), ns(0.1)
    z = np.array([np.sum(np.mean(y[:, i:i + size] ** 2, axis=1))
                  for i in range(0, y.shape[1] - size + 1, hop)])
    lk = -0.691 + 10 * np.log10(z + 1e-20)
    z1 = z[lk > -70]
    rel = -0.691 + 10 * np.log10(z1.mean()) - 10
    return -0.691 + 10 * np.log10(z[(lk > -70) & (lk > rel)].mean())


def soft_ceiling(x, knee=0.6):
    a = np.abs(x)
    room = PEAK - knee
    return np.where(a > knee, np.sign(x) * (knee + room * np.tanh((a - knee) / room)), x)


def tp_gain(x, wrap=False, ceiling=10 ** (-0.2 / 20)):
    """Gain curve that keeps inter-sample peaks below the ceiling, or None if already there."""
    pad = 64
    xp = np.pad(np.atleast_2d(x), ((0, 0), (pad, pad)), mode="wrap" if wrap else "constant")
    up = np.abs(resample_poly(xp, 4, 1, axis=1)).max(axis=0)
    env = up.reshape(-1, 4).max(axis=1)[pad:-pad]
    if env.max() <= ceiling:
        return None
    g = np.minimum(1.0, ceiling * 0.995 / np.maximum(env, 1e-9))
    mode = "wrap" if wrap else "nearest"
    return uniform_filter1d(minimum_filter1d(g, 33, mode=mode), 17, mode=mode)


def master_loop(x, target=-12.0):
    x = x - x.mean(axis=1, keepdims=True)
    x = np.vstack([cfilt(c, 35, 14000) for c in x])
    g = 10 ** ((target - lufs(x)) / 20)
    for _ in range(12):
        y = soft_ceiling(x * g)                 # memoryless, so the loop stays seamless
        g *= 10 ** ((target - lufs(y)) / 20)
    y = soft_ceiling(x * g)
    y -= y.mean(axis=1, keepdims=True)
    for _ in range(8):
        gain = tp_gain(y, wrap=True)
        if gain is None:
            break
        y = y * gain
        y -= y.mean(axis=1, keepdims=True)
    return y


def master_oneshot(x, release):
    n = x.shape[-1]
    x = hp(x, 22)
    w = np.ones(n)
    fi, fo = ns(0.005), max(ns(release), ns(0.005))
    w[:fi] = 0.5 - 0.5 * np.cos(np.pi * np.arange(fi) / fi)
    w[-fo:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(fo) / (fo - 1))
    x = x * w
    for _ in range(10):
        x = x - w * (x.sum(axis=-1, keepdims=True) / w.sum())    # zero DC, endpoints stay 0
        x = x * (PEAK / np.max(np.abs(x)))
        gain = tp_gain(x)
        if gain is None:
            break
        x = x * gain
    return x


# --------------------------------------------------------------------------- the pack
# id, recipe, category, gain, [(file stem, seconds), ...]
def series(stem, *durations):
    return [(f"{stem}_{i + 1:02d}", d) for i, d in enumerate(durations)]


def one(stem, d):
    return [(stem, d)]


SPEC = [
    ("swing_light", swing_light, "combat", 0.55, series("swing_light", .17, .19, .21)),
    ("swing_heavy", swing_heavy, "combat", 0.65, series("swing_heavy", .31, .36)),
    ("swing_fire", swing_fire, "combat", 0.65, one("swing_fire", .30)),
    ("swing_electric", swing_electric, "combat", 0.6, one("swing_electric", .26)),
    ("swing_void", swing_void, "combat", 0.7, one("swing_void", .34)),
    ("hit_flesh_light", hit_flesh_light, "combat", 0.7, series("hit_flesh_light", .15, .17, .19)),
    ("hit_flesh_heavy", hit_flesh_heavy, "combat", 0.8, series("hit_flesh_heavy", .22, .25)),
    ("hit_crit", hit_crit, "combat", 0.85, series("hit_crit", .26, .29)),
    ("hit_fire", hit_fire, "combat", 0.75, one("hit_fire", .24)),
    ("hit_lightning", hit_lightning, "combat", 0.7, one("hit_lightning", .22)),
    ("hit_void", hit_void, "combat", 0.75, one("hit_void", .28)),
    ("parry_normal", parry_normal, "combat", 0.7, series("parry_normal", .34, .40)),
    ("parry_perfect", parry_perfect, "combat", 0.9, series("parry_perfect", .68, .80)),
    ("blade_draw", blade_draw, "combat", 0.6, one("blade_draw", .32)),
    ("blade_sheath_click", blade_sheath_click, "combat", 0.55, one("blade_sheath_click", .20)),
    ("enemy_telegraph", enemy_telegraph, "combat", 0.65, one("enemy_telegraph", .30)),
    ("sever_limb", sever_limb, "gore", 0.8, series("sever_limb", .33, .38)),
    ("sever_decap", sever_decap, "gore", 0.85, series("sever_decap", .38, .43)),
    ("blood_spray", blood_spray, "gore", 0.55, series("blood_spray", .42, .52)),
    ("blood_drip", blood_drip, "gore", 0.25, series("blood_drip", .11, .13, .15)),
    ("bone_crack", bone_crack, "gore", 0.65, series("bone_crack", .19, .23, .27)),
    ("bone_shatter_xray", bone_shatter_xray, "gore", 0.95, one("bone_shatter_xray", .72)),
    ("impale_pierce", impale_pierce, "gore", 0.8, one("impale_pierce", .38)),
    ("impale_rip_out", impale_rip_out, "gore", 0.75, one("impale_rip_out", .34)),
    ("kick_heavy", kick_heavy, "gore", 0.85, one("kick_heavy", .30)),
    ("body_slam_stone", body_slam_stone, "gore", 0.85, one("body_slam_stone", .70)),
    ("finisher_hit", finisher_hit, "gore", 1.0, one("finisher_hit", .65)),
    ("enemy_kill", enemy_kill, "gore", 0.7, series("enemy_kill", .26, .31)),
    ("player_hurt", player_hurt, "gore", 0.8, series("player_hurt", .28, .33)),
    ("footstep_stone", footstep_stone, "movement", 0.3, series("footstep_stone", .085, .095, .105, .115)),
    ("footstep_wood", footstep_wood, "movement", 0.35, series("footstep_wood", .095, .11, .125)),
    ("dash_whoosh", dash_whoosh, "movement", 0.55, series("dash_whoosh", .25, .29)),
    ("jump_up", jump_up, "movement", 0.3, one("jump_up", .14)),
    ("prop_grab", prop_grab, "movement", 0.4, one("prop_grab", .12)),
    ("prop_throw", prop_throw, "movement", 0.5, one("prop_throw", .22)),
    ("bamboo_cut", bamboo_cut, "environment", 0.75, series("bamboo_cut", .16, .18, .21)),
    ("ceramic_shatter", ceramic_shatter, "environment", 0.7, series("ceramic_shatter", .48, .62)),
    ("glass_shatter", glass_shatter, "environment", 0.65, series("glass_shatter", .42, .56)),
    ("paper_rip", paper_rip, "environment", 0.55, series("paper_rip", .24, .30)),
    ("prop_bump", prop_bump, "environment", 0.45, series("prop_bump", .15, .19)),
    ("water_splash", water_splash, "environment", 0.6, series("water_splash", .38, .48)),
    ("temple_bell", temple_bell, "environment", 0.7, one("temple_bell", 3.8)),
    ("ambience_bamboo_dojo", ambience, "environment", 0.2, one("ambience_bamboo_dojo", 18.0)),
    ("slowmo_enter", slowmo_enter, "cinematic", 0.8, one("slowmo_enter", .70)),
    ("slowmo_exit", slowmo_exit, "cinematic", 0.75, one("slowmo_exit", .40)),
    ("ability_gravity", ability_gravity, "cinematic", 0.8, one("ability_gravity", .65)),
    ("ability_blade", ability_blade, "cinematic", 0.7, one("ability_blade", .55)),
    ("ability_shockwave", ability_shockwave, "cinematic", 0.85, one("ability_shockwave", .55)),
    ("ability_cast", ability_cast, "cinematic", 0.65, one("ability_cast", .48)),
    ("boss_phase", boss_phase, "cinematic", 0.85, one("boss_phase", 1.40)),
    ("taiko_drum", taiko_drum, "cinematic", 0.8, series("taiko_drum", 1.8, 1.8)),
    ("victory_sting", victory_sting, "cinematic", 0.75, one("victory_sting", 2.2)),
    ("ui_click", ui_click, "ui", 0.4, one("ui_click", .07)),
    ("ui_hover", ui_hover, "ui", 0.18, one("ui_hover", .05)),
    ("ui_equip", ui_equip, "ui", 0.45, one("ui_equip", .16)),
]

# Long natural tails get a longer release than the default 5 ms so they never cut off.
RELEASE = {"temple_bell": 0.7, "victory_sting": 0.45, "taiko_drum": 0.35, "boss_phase": 0.2,
           "parry_perfect": 0.12}
LOOPS = {"ambience_bamboo_dojo"}


def render(sound_id, fn, stem, dur, variant):
    rng = np.random.default_rng(zlib.crc32(stem.encode()))
    n = ns(dur)
    x = fn(rng, n, dur, variant)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{stem}: NaN/Inf in synthesis")
    if sound_id in LOOPS:
        return master_loop(x)
    release = RELEASE.get(sound_id, min(max(0.12 * dur, 0.005), 0.06))
    return master_oneshot(x, release)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="public/assets/audio")
    out = Path(ap.parse_args().out)
    manifest = {"version": 1, "sampleRate": SR, "format": "wav/pcm16",
                "basePath": "assets/audio/", "sounds": {}}
    count = 0
    for sound_id, fn, category, gain, files in SPEC:
        (out / category).mkdir(parents=True, exist_ok=True)
        paths, durations, channels = [], [], 1
        for variant, (stem, dur) in enumerate(files):
            x = render(sound_id, fn, stem, dur, variant)
            pcm = np.round(x * 32767).astype(np.int16)
            channels = 1 if pcm.ndim == 1 else pcm.shape[0]
            wavfile.write(out / category / f"{stem}.wav", SR, pcm if channels == 1 else pcm.T)
            paths.append(f"{category}/{stem}.wav")
            durations.append(round(pcm.shape[-1] / SR, 4))
            count += 1
            print(f"  {category}/{stem}.wav  {durations[-1]:.3f}s  {channels}ch", flush=True)
        manifest["sounds"][sound_id] = {
            "files": paths, "duration": max(durations), "durations": durations,
            "category": category, "gain": gain, "loop": sound_id in LOOPS, "channels": channels}
    (out / "audio_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{count} files, {len(manifest['sounds'])} sound IDs -> {out}")


if __name__ == "__main__":
    main()
