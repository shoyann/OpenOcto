"""Procedural realistic PBR textures and watertight 3D mesh primitives (mug, bottle, bowl, heatsink, gear).

Deterministic and zero-external-asset-download: generated from fixed seeds and
cached locally so every run has reproducible, hashable surface visuals and 3D geometry.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from openocto.scenes.mesh_io import write_obj

SURFACE_MATERIALS = ("oak_wood", "white_marble", "brushed_steel", "esd_mat", "dark_slate", "cardboard", "ceramic_speckle")
MESH_PRESETS = ("ceramic_mug", "lab_bottle", "bowl", "heatsink", "gear_part")


def generate_texture(material_name: str, out_dir: Path, size: int = 256) -> Path:
    """Generate a deterministic, realistic tileable PNG texture for MuJoCo PBR materials."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"tex_{material_name}.png"
    if dest.is_file():
        return dest

    rng = np.random.default_rng(abs(hash(material_name)) % (2**32))
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    v = yy / size

    if material_name == "oak_wood":
        rings = np.sin(2.0 * math.pi * (v * 14.0 + 0.35 * np.sin(2.0 * math.pi * u * 2.0)))
        grain = 0.5 + 0.5 * rings
        fine = rng.normal(0.0, 0.035, (size, size))
        plank = ((np.floor(v * 4.0) % 2) * 0.04)
        base_r = np.clip(0.58 + 0.16 * grain + fine - plank, 0, 1)
        base_g = np.clip(0.41 + 0.13 * grain + fine - plank, 0, 1)
        base_b = np.clip(0.24 + 0.08 * grain + fine * 0.7 - plank, 0, 1)
        rgb = np.stack([base_r, base_g, base_b], axis=-1)
    elif material_name == "white_marble":
        vein = np.abs(np.sin(2.0 * math.pi * (u * 2.5 + v * 1.8 + 0.25 * np.sin(2.0 * math.pi * u * 5.0) + 0.15 * np.cos(2.0 * math.pi * v * 4.0))))
        vein_mask = np.power(vein, 0.22)
        noise = rng.normal(0.0, 0.015, (size, size))
        base = np.clip(0.76 + 0.18 * vein_mask + noise, 0, 1)
        rgb = np.stack([base, base * 0.99, np.clip(base * 1.01, 0, 1)], axis=-1)
    elif material_name == "brushed_steel":
        streaks = rng.normal(0.0, 0.045, (size, 1)) + rng.normal(0.0, 0.015, (size, size))
        sheen = 0.62 + 0.06 * np.sin(2.0 * math.pi * u) + streaks
        val = np.clip(sheen, 0.2, 0.92)
        rgb = np.stack([val * 0.96, val * 0.99, np.clip(val * 1.03, 0, 1)], axis=-1)
    elif material_name == "esd_mat":
        # Dark teal anti-static electronics mat with subtle 1cm calibration grid
        r = np.full((size, size), 0.11, dtype=np.float32)
        g = np.full((size, size), 0.23, dtype=np.float32)
        b = np.full((size, size), 0.26, dtype=np.float32)
        grid = ((xx % 32) < 2) | ((yy % 32) < 2)
        r[grid] = 0.20
        g[grid] = 0.39
        b[grid] = 0.43
        noise = rng.normal(0.0, 0.012, (size, size))
        rgb = np.clip(np.stack([r + noise, g + noise, b + noise], axis=-1), 0, 1)
    elif material_name == "dark_slate":
        wave = 0.5 + 0.5 * np.sin(2.0 * math.pi * (u * 3.0 + v * 2.0))
        noise = rng.normal(0.0, 0.025, (size, size))
        val = np.clip(0.18 + 0.06 * wave + noise, 0.08, 0.35)
        rgb = np.stack([val * 0.95, val * 1.0, val * 1.08], axis=-1)
    elif material_name == "cardboard":
        corrugate = 0.03 * np.sin(2.0 * math.pi * u * 24.0)
        fibers = rng.normal(0.0, 0.03, (size, size))
        r = np.clip(0.67 + corrugate + fibers, 0, 1)
        g = np.clip(0.52 + corrugate + fibers, 0, 1)
        b = np.clip(0.35 + corrugate + fibers, 0, 1)
        rgb = np.stack([r, g, b], axis=-1)
    elif material_name == "ceramic_speckle":
        base = np.full((size, size, 3), [0.91, 0.89, 0.84], dtype=np.float32)
        specks = rng.random((size, size)) < 0.025
        base[specks] = [0.28, 0.25, 0.22]
        rgb = base
    else:
        raise ValueError(f"Unknown surface material: {material_name}; available: {SURFACE_MATERIALS}")

    Image.fromarray((rgb * 255.0).astype(np.uint8)).save(dest, format="PNG")
    return dest


def _lathe_mesh(profile_rz: list[tuple[float, float]], segments: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Revolve a 2D (radius, z) profile around the Z axis into a closed triangle mesh."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    # Bottom center + top center vertices
    rings = len(profile_rz)
    for r, z in profile_rz:
        for s in range(segments):
            theta = 2.0 * math.pi * s / segments
            verts.append([r * math.cos(theta), r * math.sin(theta), z])
    for i in range(rings - 1):
        for s in range(segments):
            s_next = (s + 1) % segments
            a = i * segments + s
            b = i * segments + s_next
            c = (i + 1) * segments + s_next
            d = (i + 1) * segments + s
            faces.append([a, b, c])
            faces.append([a, c, d])
    # Cap bottom and top
    bot_c = len(verts)
    verts.append([0.0, 0.0, profile_rz[0][1]])
    top_c = len(verts)
    verts.append([0.0, 0.0, profile_rz[-1][1]])
    for s in range(segments):
        s_next = (s + 1) % segments
        faces.append([bot_c, s_next, s])
        top_ring = (rings - 1) * segments
        faces.append([top_c, top_ring + s, top_ring + s_next])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _box_mesh(cx: float, cy: float, cz: float, hx: float, hy: float, hz: float) -> tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _merge_meshes(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    vs, fs = [], []
    offset = 0
    for v, f in parts:
        vs.append(v)
        fs.append(f + offset)
        offset += len(v)
    return np.vstack(vs), np.vstack(fs)


def generate_preset_mesh(preset_name: str, out_dir: Path) -> Path:
    """Generate a realistic, MuJoCo-ready, bottom-centered 3D .obj mesh."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"preset_{preset_name}.obj"
    if dest.is_file():
        return dest

    if preset_name == "ceramic_mug":
        # Graspable espresso mug: 36mm body diameter (Panda sweet spot!), 58mm tall + compact C-handle on +X
        cup_v, cup_f = _lathe_mesh([(0.017, 0.0), (0.018, 0.005), (0.018, 0.054), (0.0175, 0.058)], segments=24)
        handle_parts = [
            _box_mesh(0.022, 0.0, 0.044, 0.005, 0.003, 0.003),
            _box_mesh(0.022, 0.0, 0.014, 0.005, 0.003, 0.003),
            _box_mesh(0.026, 0.0, 0.029, 0.003, 0.003, 0.016),
        ]
        verts, faces = _merge_meshes([(cup_v, cup_f), *handle_parts])
    elif preset_name == "lab_bottle":
        # Tapered reagent / glass bottle: 38mm base diameter, 86mm tall
        profile = [
            (0.019, 0.0), (0.020, 0.005), (0.020, 0.052),
            (0.014, 0.064), (0.010, 0.072), (0.010, 0.080),
            (0.012, 0.080), (0.012, 0.086),
        ]
        verts, faces = _lathe_mesh(profile, segments=24)
    elif preset_name == "bowl":
        # Graspable curved ceramic bowl / cup: 38mm outer diameter, 42mm tall
        profile = [(0.015, 0.0), (0.018, 0.010), (0.019, 0.028), (0.019, 0.042)]
        verts, faces = _lathe_mesh(profile, segments=24)
    elif preset_name == "heatsink":
        # Solid aluminum CAD heatsink: 46x36x44mm with cooling fins merged cleanly onto base
        parts = [_box_mesh(0.0, 0.0, 0.014, 0.023, 0.018, 0.014)]
        for x in (-0.018, -0.009, 0.0, 0.009, 0.018):
            parts.append(_box_mesh(x, 0.0, 0.034, 0.003, 0.018, 0.010))
        verts, faces = _merge_meshes(parts)
    elif preset_name == "gear_part":
        # Mechanical CAD gear hub + 8 radial teeth (48mm outer diameter, 36mm tall)
        hub_v, hub_f = _lathe_mesh([(0.018, 0.0), (0.018, 0.036)], segments=20)
        parts = [(hub_v, hub_f)]
        for i in range(8):
            ang = 2.0 * math.pi * i / 8
            # Small rotated tooth box
            tv, tf = _box_mesh(0.021, 0.0, 0.018, 0.005, 0.0038, 0.016)
            c, s = math.cos(ang), math.sin(ang)
            rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            parts.append((tv @ rot.T, tf))
        verts, faces = _merge_meshes(parts)
    else:
        raise ValueError(f"Unknown 3D mesh preset: {preset_name}; available: {MESH_PRESETS}")

    write_obj(dest, verts, faces)
    return dest
