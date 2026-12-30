#!/usr/bin/env python3
"""Read the rendered pack back from disk and check it against the brief.

    python3 verify_sfx.py [public/assets/audio]

The expected list below is transcribed from the brief, not imported from the generator.
Needs numpy and scipy; uses ffmpeg (if present) as a second opinion on loudness.
"""
import json
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "public/assets/audio")

# folder: [(stem, how many numbered variants (0 = unnumbered), min s, max s, channels)]
BRIEF = {
    "combat": [("swing_light", 3, .16, .22, 1), ("swing_heavy", 2, .28, .38, 1),
               ("swing_fire", 0, .30, .30, 1), ("swing_electric", 0, .26, .26, 1),
               ("swing_void", 0, .34, .34, 1), ("hit_flesh_light", 3, .14, .20, 1),
               ("hit_flesh_heavy", 2, .20, .26, 1), ("hit_crit", 2, .24, .30, 1),
               ("hit_fire", 0, .24, .24, 1), ("hit_lightning", 0, .22, .22, 1),
               ("hit_void", 0, .28, .28, 1), ("parry_normal", 2, .30, .42, 1),
               ("parry_perfect", 2, .60, .85, 1), ("blade_draw", 0, .32, .32, 1),
               ("blade_sheath_click", 0, .20, .20, 1), ("enemy_telegraph", 0, .30, .30, 1)],
    "gore": [("sever_limb", 2, .30, .40, 1), ("sever_decap", 2, .35, .45, 1),
             ("blood_spray", 2, .38, .55, 1), ("blood_drip", 3, .10, .16, 1),
             ("bone_crack", 3, .18, .28, 1), ("bone_shatter_xray", 0, .72, .72, 1),
             ("impale_pierce", 0, .38, .38, 1), ("impale_rip_out", 0, .34, .34, 1),
             ("kick_heavy", 0, .30, .30, 1), ("body_slam_stone", 0, .70, .70, 1),
             ("finisher_hit", 0, .65, .65, 1), ("enemy_kill", 2, .24, .32, 1),
             ("player_hurt", 2, .26, .34, 1)],
    "movement": [("footstep_stone", 4, .08, .12, 1), ("footstep_wood", 3, .09, .13, 1),
                 ("dash_whoosh", 2, .24, .30, 1), ("jump_up", 0, .14, .14, 1),
                 ("prop_grab", 0, .12, .12, 1), ("prop_throw", 0, .22, .22, 1)],
    "environment": [("bamboo_cut", 3, .14, .22, 1), ("ceramic_shatter", 2, .40, .65, 1),
                    ("glass_shatter", 2, .38, .60, 1), ("paper_rip", 2, .22, .32, 1),
                    ("prop_bump", 2, .14, .20, 1), ("water_splash", 2, .32, .50, 1),
                    ("temple_bell", 0, 3.8, 3.8, 2), ("ambience_bamboo_dojo", 0, 18, 18, 2)],
    "cinematic": [("slowmo_enter", 0, .70, .70, 2), ("slowmo_exit", 0, .40, .40, 2),
                  ("ability_gravity", 0, .65, .65, 2), ("ability_blade", 0, .55, .55, 2),
                  ("ability_shockwave", 0, .55, .55, 2), ("ability_cast", 0, .48, .48, 2),
                  ("boss_phase", 0, 1.4, 1.4, 2), ("taiko_drum", 2, 1.8, 1.8, 2),
                  ("victory_sting", 0, 2.2, 2.2, 2)],
    "ui": [("ui_click", 0, .07, .07, 1), ("ui_hover", 0, .05, .05, 1), ("ui_equip", 0, .16, .16, 1)],
}


def db(v):
    return 20 * np.log10(max(float(v), 1e-12))


def fmt_chunk(path):
    b = path.read_bytes()
    i = b.index(b"fmt ")
    return struct.unpack("<HHIIHH", b[i + 8:i + 24])  # tag, ch, rate, byterate, align, bits


failures, rows, expected = [], [], []
for folder, items in BRIEF.items():
    for stem, count, lo, hi, ch in items:
        names = [f"{stem}_{i + 1:02d}" for i in range(count)] if count else [stem]
        expected += [(folder, n, lo, hi, ch) for n in names]

for folder, name, lo, hi, ch in expected:
    rel = f"{folder}/{name}.wav"
    path = ROOT / rel
    if not path.exists():
        failures.append(f"{rel}: missing")
        continue
    tag, channels, rate, _, _, bits = fmt_chunk(path)
    _, pcm = wavfile.read(path)
    x = np.atleast_2d(pcm.T).astype(np.float64) / 32767
    dur = x.shape[1] / rate
    loop = name.startswith("ambience")
    peak = np.abs(x).max()
    true_peak = np.abs(resample_poly(x, 4, 1, axis=1)).max()
    dc = np.abs(x.mean(axis=1)).max()
    checks = {
        "format": tag == 1 and bits == 16 and rate == 48000 and channels == ch,
        "duration": lo - 1e-4 <= dur <= hi + 1e-4,
        "finite": bool(np.isfinite(x).all()),
        "peak<=-1dBFS": db(peak) <= -1.0 + 1e-4,
        "no clipped samples": not np.any(np.abs(pcm.astype(np.int32)) >= 32767),
        "true peak<0dBTP": db(true_peak) < 0,
        "DC": dc < 1e-4,
        "not silent": db(np.sqrt(np.mean(x ** 2))) > -45,
    }
    if loop:
        step = np.abs(np.diff(x, axis=1))
        seam = np.abs(x[:, 0] - x[:, -1])
        checks["loop seam"] = bool(np.all(seam <= np.percentile(step, 99.9, axis=1)))
    else:
        checks["faded ends"] = bool(np.all(x[:, 0] == 0) and np.all(x[:, -1] == 0))
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        failures.append(f"{rel}: {', '.join(bad)}")
    rows.append((rel, folder, dur, channels, rate, db(peak), db(true_peak),
                 db(np.sqrt(np.mean(x ** 2))), dc, "PASS" if not bad else "FAIL"))

on_disk = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*.wav")}
wanted = {f"{f}/{n}.wav" for f, n, *_ in expected}
failures += [f"{p}: not in the brief" for p in sorted(on_disk - wanted)]

manifest = json.loads((ROOT / "audio_manifest.json").read_text())
listed = [f for s in manifest["sounds"].values() for f in s["files"]]
if sorted(listed) != sorted(wanted):
    failures.append("manifest: file list differs from the brief")
for sid, s in manifest["sounds"].items():
    if not {"files", "duration", "category", "gain", "loop"} <= set(s):
        failures.append(f"manifest: {sid} lacks a field")
    real = [len(wavfile.read(ROOT / f)[1]) / 48000 for f in s["files"] if (ROOT / f).exists()]
    if len(real) != len(s["durations"]) or any(abs(a - b) > 1e-3 for a, b in zip(real, s["durations"])):
        failures.append(f"manifest: {sid} durations do not match the files")
    if s["loop"] != (sid == "ambience_bamboo_dojo"):
        failures.append(f"manifest: {sid} loop flag")

header = "file,category,duration_s,channels,rate_hz,peak_dbfs,true_peak_dbtp,rms_dbfs,dc,result"
Path("validation_report.csv").write_text(header + "\n" + "".join(
    f"{r[0]},{r[1]},{r[2]:.3f},{r[3]},{r[4]},{r[5]:.2f},{r[6]:.2f},{r[7]:.1f},{r[8]:.1e},{r[9]}\n"
    for r in rows))

print(f"{'folder':<12}{'files':>6}{'pass':>6}{'dur range s':>15}{'max peak':>10}{'max TP':>8}{'max |DC|':>10}")
for folder in BRIEF:
    r = [q for q in rows if q[1] == folder]
    print(f"{folder:<12}{len(r):>6}{sum(q[9] == 'PASS' for q in r):>6}"
          f"{min(q[2] for q in r):>8.3f}-{max(q[2] for q in r):<6.3f}"
          f"{max(q[5] for q in r):>10.2f}{max(q[6] for q in r):>8.2f}{max(q[8] for q in r):>10.1e}")
print(f"{len(rows)}/{len(expected)} files checked, {len(manifest['sounds'])} manifest IDs")

if shutil.which("ffmpeg"):
    log = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i",
                          str(ROOT / "environment/ambience_bamboo_dojo.wav"),
                          "-af", "ebur128=peak=true", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    summary = log[log.rfind("Summary:"):]
    i_lufs = float(re.search(r"I:\s+(-?[\d.]+) LUFS", summary).group(1))
    print(f"ambience loudness (ffmpeg ebur128): {i_lufs} LUFS")
    if abs(i_lufs + 12) > 1:
        failures.append(f"ambience loudness {i_lufs} LUFS is not about -12")

print("\nFAILURES:\n  " + "\n  ".join(failures) if failures else "\nALL CHECKS PASSED")
sys.exit(1 if failures else 0)
