"""Pure-Python 3D mesh importer & normalizer for MuJoCo (.obj, .stl, .glb, .gltf).

Converts arbitrary CAD/Blender/Sketchfab/3DGS meshes into normalized, bottom-centered
Wavefront .obj meshes (plus extracted PNG diffuse textures when embedded in GLB/glTF)
with deterministic SHA-256 content digests for cryptographic physics provenance.
"""
from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np
from PIL import Image

SUPPORTED_MESH_EXTENSIONS = frozenset({".obj", ".stl", ".glb", ".gltf"})

_COMPONENT_DTYPES = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


@dataclass(frozen=True)
class MeshStats:
    source_path: str
    obj_path: str
    texture_path: str | None
    vertex_count: int
    face_count: int
    min_xyz: tuple[float, float, float]
    max_xyz: tuple[float, float, float]
    extents_m: tuple[float, float, float]
    scale_applied: float
    obj_sha256: str
    texture_sha256: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read both binary and ASCII STL files into (vertices, faces)."""
    raw = path.read_bytes()
    is_binary = False
    if len(raw) >= 84:
        tri_count = struct.unpack_from("<I", raw, 80)[0]
        if 84 + tri_count * 50 == len(raw):
            is_binary = True

    if is_binary:
        tri_count = struct.unpack_from("<I", raw, 80)[0]
        verts = np.empty((tri_count * 3, 3), dtype=np.float64)
        offset = 84
        for i in range(tri_count):
            # skip 12-byte normal, read 9 float32 coordinates
            coords = struct.unpack_from("<9f", raw, offset + 12)
            verts[3 * i] = coords[0:3]
            verts[3 * i + 1] = coords[3:6]
            verts[3 * i + 2] = coords[6:9]
            offset += 50
        faces = np.arange(tri_count * 3, dtype=np.int64).reshape(-1, 3)
        return verts, faces

    # ASCII STL
    verts_list: list[list[float]] = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        parts = line.strip().split()
        if len(parts) == 4 and parts[0].lower() == "vertex":
            verts_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if len(verts_list) < 3 or len(verts_list) % 3 != 0:
        raise ValueError(f"Malformed STL mesh: {path}")
    verts = np.asarray(verts_list, dtype=np.float64)
    faces = np.arange(len(verts), dtype=np.int64).reshape(-1, 3)
    return verts, faces


def _read_obj(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Read Wavefront OBJ vertices, optional UVs, and triangulated faces."""
    verts: list[list[float]] = []
    uvs: list[list[float]] = []
    faces: list[list[int]] = []
    face_uvs: list[list[int]] = []

    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        tag = parts[0]
        if tag == "v" and len(parts) >= 4:
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif tag == "vt" and len(parts) >= 3:
            uvs.append([float(parts[1]), float(parts[2])])
        elif tag == "f" and len(parts) >= 4:
            v_idx: list[int] = []
            t_idx: list[int] = []
            for tok in parts[1:]:
                pieces = tok.split("/")
                vi = int(pieces[0])
                v_idx.append(vi - 1 if vi > 0 else len(verts) + vi)
                if len(pieces) > 1 and pieces[1]:
                    ti = int(pieces[1])
                    t_idx.append(ti - 1 if ti > 0 else len(uvs) + ti)
            # Fan triangulation for quads/n-gons
            for k in range(1, len(v_idx) - 1):
                faces.append([v_idx[0], v_idx[k], v_idx[k + 1]])
                if len(t_idx) == len(v_idx):
                    face_uvs.append([t_idx[0], t_idx[k], t_idx[k + 1]])

    if not verts or not faces:
        raise ValueError(f"OBJ mesh has no geometry: {path}")
    uv_arr = np.asarray(uvs, dtype=np.float64) if uvs and len(face_uvs) == len(faces) else None
    fuv_arr = np.asarray(face_uvs, dtype=np.int64) if uv_arr is not None else None
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64), uv_arr, fuv_arr


def _gltf_buffer_bytes(gltf: dict[str, Any], index: int, bin_chunk: bytes | None, base_dir: Path) -> bytes:
    buf = gltf["buffers"][index]
    uri = buf.get("uri")
    if uri is None:
        if bin_chunk is None:
            raise ValueError("GLB missing BIN chunk")
        return bin_chunk
    if uri.startswith("data:"):
        _, b64 = uri.split(",", 1)
        return base64.b64decode(b64)
    return (base_dir / uri).read_bytes()


def _gltf_accessor(gltf: dict[str, Any], accessor_idx: int, buffers: list[bytes]) -> np.ndarray:
    acc = gltf["accessors"][accessor_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    buf = buffers[bv["buffer"]]
    dtype = np.dtype(_COMPONENT_DTYPES[acc["componentType"]])
    n_comp = _TYPE_COUNTS[acc["type"]]
    count = int(acc["count"])
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride") or (dtype.itemsize * n_comp))
    if stride == dtype.itemsize * n_comp:
        arr = np.frombuffer(buf, dtype=dtype, count=count * n_comp, offset=offset)
        return arr.reshape((count, n_comp)) if n_comp > 1 else arr.copy()
    out = np.empty((count, n_comp), dtype=dtype)
    for i in range(count):
        row_off = offset + i * stride
        out[i] = np.frombuffer(buf, dtype=dtype, count=n_comp, offset=row_off)
    return out[:, 0] if n_comp == 1 else out


def _read_gltf_or_glb(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, bytes | None]:
    """Pure-Python glTF 2.0 / GLB parser extracting vertices, faces, UVs, and first baseColor image."""
    raw = path.read_bytes()
    bin_chunk: bytes | None = None
    if path.suffix.lower() == ".glb":
        if len(raw) < 20 or raw[:4] != b"glTF":
            raise ValueError(f"Invalid GLB header: {path}")
        _, version, _ = struct.unpack_from("<4sII", raw, 0)
        if version != 2:
            raise ValueError(f"Unsupported GLB version {version}; expected glTF 2.0")
        pos = 12
        gltf: dict[str, Any] | None = None
        while pos + 8 <= len(raw):
            chunk_len, chunk_type = struct.unpack_from("<II", raw, pos)
            chunk_data = raw[pos + 8 : pos + 8 + chunk_len]
            if chunk_type == 0x4E4F534A:  # JSON
                gltf = json.loads(chunk_data.decode("utf-8"))
            elif chunk_type == 0x004E4942:  # BIN
                bin_chunk = chunk_data
            pos += 8 + chunk_len
        if gltf is None:
            raise ValueError("GLB missing JSON chunk")
    else:
        gltf = json.loads(raw.decode("utf-8"))

    buffers = [_gltf_buffer_bytes(gltf, i, bin_chunk, path.parent) for i in range(len(gltf.get("buffers", [])))]
    all_verts: list[np.ndarray] = []
    all_uvs: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    vert_offset = 0
    has_uvs = True

    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pos_arr = _gltf_accessor(gltf, attrs["POSITION"], buffers).astype(np.float64)
            # glTF is Y-up; rotate +90 deg around X so Y-up -> Z-up for MuJoCo!
            pos_zup = np.column_stack((pos_arr[:, 0], -pos_arr[:, 2], pos_arr[:, 1]))
            all_verts.append(pos_zup)
            if "TEXCOORD_0" in attrs:
                uv = _gltf_accessor(gltf, attrs["TEXCOORD_0"], buffers).astype(np.float64)
                uv[:, 1] = 1.0 - uv[:, 1]  # flip V for OBJ/OpenGL convention
                all_uvs.append(uv)
            else:
                has_uvs = False
            if "indices" in prim:
                idx = _gltf_accessor(gltf, prim["indices"], buffers).astype(np.int64).reshape(-1, 3)
            else:
                idx = np.arange(len(pos_zup), dtype=np.int64).reshape(-1, 3)
            all_faces.append(idx + vert_offset)
            vert_offset += len(pos_zup)

    if not all_verts or not all_faces:
        raise ValueError(f"glTF/GLB contains no triangle primitives: {path}")

    verts = np.vstack(all_verts)
    faces = np.vstack(all_faces)
    uvs = np.vstack(all_uvs) if (has_uvs and all_uvs) else None

    # Extract first embedded texture image if present
    tex_png: bytes | None = None
    images = gltf.get("images") or []
    if images:
        img_meta = images[0]
        raw_img: bytes | None = None
        if "bufferView" in img_meta:
            bv = gltf["bufferViews"][img_meta["bufferView"]]
            off = int(bv.get("byteOffset", 0))
            length = int(bv["byteLength"])
            raw_img = buffers[bv["buffer"]][off : off + length]
        elif isinstance(img_meta.get("uri"), str):
            uri = img_meta["uri"]
            if uri.startswith("data:"):
                raw_img = base64.b64decode(uri.split(",", 1)[1])
            else:
                img_path = path.parent / uri
                if img_path.is_file():
                    raw_img = img_path.read_bytes()
        if raw_img:
            try:
                pil_img = Image.open(BytesIO(raw_img)).convert("RGB")
                buf_out = BytesIO()
                pil_img.save(buf_out, format="PNG")
                tex_png = buf_out.getvalue()
            except Exception:
                tex_png = None

    return verts, faces, uvs, tex_png


def write_obj(
    path: Path,
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray | None = None,
    face_uvs: np.ndarray | None = None,
) -> None:
    lines = ["# Normalized by OpenOcto Universal 3D Mesh Importer\n"]
    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
    if uvs is not None:
        for t in uvs:
            lines.append(f"vt {t[0]:.6f} {t[1]:.6f}\n")
    if uvs is not None and face_uvs is not None:
        for f, ft in zip(faces, face_uvs, strict=True):
            lines.append(f"f {f[0]+1}/{ft[0]+1} {f[1]+1}/{ft[1]+1} {f[2]+1}/{ft[2]+1}\n")
    elif uvs is not None and len(uvs) == len(verts):
        for f in faces:
            lines.append(f"f {f[0]+1}/{f[0]+1} {f[1]+1}/{f[1]+1} {f[2]+1}/{f[2]+1}\n")
    else:
        for f in faces:
            lines.append(f"f {f[0]+1} {f[1]+1} {f[2]+1}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def prepare_mesh_for_mujoco(
    source_path: str | Path,
    output_dir: str | Path,
    *,
    name: str | None = None,
    scale: float | None = None,
    target_max_extent_m: float | None = None,
    center_bottom: bool = True,
) -> MeshStats:
    """Import .obj/.stl/.glb/.gltf, normalize units/pivot, and write MuJoCo-ready .obj + optional .png."""
    src = Path(source_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"3D mesh not found: {src}")
    ext = src.suffix.lower()
    if ext not in SUPPORTED_MESH_EXTENSIONS:
        raise ValueError(f"Unsupported 3D mesh format '{ext}'; supported: {sorted(SUPPORTED_MESH_EXTENSIONS)}")

    uvs: np.ndarray | None = None
    face_uvs: np.ndarray | None = None
    tex_png: bytes | None = None
    if ext == ".stl":
        verts, faces = _read_stl(src)
    elif ext == ".obj":
        verts, faces, uvs, face_uvs = _read_obj(src)
    else:
        verts, faces, uvs, tex_png = _read_gltf_or_glb(src)

    # Compute raw bounds and apply scaling
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    raw_extents = vmax - vmin
    max_raw = float(np.max(raw_extents))
    if max_raw <= 1e-9 or not np.isfinite(max_raw):
        raise ValueError(f"Degenerate 3D mesh with zero extent: {src}")

    scale_applied = 1.0
    if target_max_extent_m is not None:
        scale_applied = float(target_max_extent_m) / max_raw
    elif scale is not None:
        scale_applied = float(scale)

    verts = verts * scale_applied
    if center_bottom:
        vmin = verts.min(axis=0)
        vmax = verts.max(axis=0)
        cx = 0.5 * (vmin[0] + vmax[0])
        cy = 0.5 * (vmin[1] + vmax[1])
        cz = vmin[2]
        verts = verts - np.array([cx, cy, cz], dtype=np.float64)
    else:
        # Center at 3D bounding-box centroid so body xpos sits at geometric center (matching MuJoCo primitives)
        vmin = verts.min(axis=0)
        vmax = verts.max(axis=0)
        verts = verts - 0.5 * (vmin + vmax)

    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    extents = vmax - vmin

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (name or src.stem)) or "mesh"
    obj_out = out_dir / f"{stem}.obj"
    write_obj(obj_out, verts, faces, uvs, face_uvs)
    obj_sha = hashlib.sha256(obj_out.read_bytes()).hexdigest()

    tex_out: Path | None = None
    tex_sha: str | None = None
    if tex_png is not None:
        tex_out = out_dir / f"{stem}_albedo.png"
        tex_out.write_bytes(tex_png)
        tex_sha = hashlib.sha256(tex_png).hexdigest()

    return MeshStats(
        source_path=str(src),
        obj_path=str(obj_out),
        texture_path=str(tex_out) if tex_out else None,
        vertex_count=int(len(verts)),
        face_count=int(len(faces)),
        min_xyz=(round(float(vmin[0]), 6), round(float(vmin[1]), 6), round(float(vmin[2]), 6)),
        max_xyz=(round(float(vmax[0]), 6), round(float(vmax[1]), 6), round(float(vmax[2]), 6)),
        extents_m=(round(float(extents[0]), 6), round(float(extents[1]), 6), round(float(extents[2]), 6)),
        scale_applied=round(scale_applied, 6),
        obj_sha256=obj_sha,
        texture_sha256=tex_sha,
    )
