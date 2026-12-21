"""End-to-end tests for Universal 3D Scene Engine: GLB/STL/OBJ/MJCF import, PBR textures, and real physics."""
from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
import struct

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from openocto import cli
from openocto.config import Settings
from openocto.evaluation.runner import run_episode
from openocto.scenarios import list_scenarios
from openocto.scenes import (
    UniversalSceneWorld,
    import_3d_asset_as_blueprint,
    prepare_mesh_for_mujoco,
)
from openocto.ui.app import DashboardService, create_app


def _write_minimal_glb_with_texture(path: Path) -> Path:
    """Create a valid binary glTF 2.0 (.glb) cube with UVs and an embedded PNG albedo texture."""
    # Cube vertices in glTF Y-up (will be rotated to Z-up on import)
    verts = np.array(
        [
            [-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1],
            [-1, 2, -1], [1, 2, -1], [1, 2, 1], [-1, 2, 1],
        ],
        dtype=np.float32,
    )
    uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]] * 2, dtype=np.float32)
    indices = np.array(
        [
            0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
            0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6,
            1, 2, 6, 1, 6, 5, 3, 0, 4, 3, 4, 7,
        ],
        dtype=np.uint16,
    )
    img_buf = BytesIO()
    Image.new("RGB", (16, 16), color=(220, 60, 40)).save(img_buf, format="PNG")
    png_bytes = img_buf.getvalue()

    def pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b if rem == 0 else b + b"\x00" * (4 - rem)

    b_v = pad4(verts.tobytes())
    b_uv = pad4(uvs.tobytes())
    b_i = pad4(indices.tobytes())
    b_png = pad4(png_bytes)
    bin_blob = b_v + b_uv + b_i + b_png

    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(verts.tobytes())},
            {"buffer": 0, "byteOffset": len(b_v), "byteLength": len(uvs.tobytes())},
            {"buffer": 0, "byteOffset": len(b_v) + len(b_uv), "byteLength": len(indices.tobytes())},
            {"buffer": 0, "byteOffset": len(b_v) + len(b_uv) + len(b_i), "byteLength": len(png_bytes)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 8, "type": "VEC2"},
            {"bufferView": 2, "componentType": 5123, "count": 36, "type": "SCALAR"},
        ],
        "images": [{"bufferView": 3, "mimeType": "image/png"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2}]}],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    glb = (
        struct.pack("<4sII", b"glTF", 2, total_len)
        + struct.pack("<II", len(json_bytes), 0x4E4F534A)
        + json_bytes
        + struct.pack("<II", len(bin_blob), 0x004E4942)
        + bin_blob
    )
    path.write_bytes(glb)
    return path


def _write_binary_stl_box(path: Path) -> Path:
    verts = np.array(
        [
            [-10, -10, 0], [10, -10, 0], [10, 10, 0],
            [-10, -10, 0], [10, 10, 0], [-10, 10, 0],
            [-10, -10, 20], [10, 10, 20], [10, -10, 20],
            [-10, -10, 20], [-10, 10, 20], [10, 10, 20],
            [-10, -10, 0], [10, -10, 20], [10, -10, 0],
            [-10, -10, 0], [-10, -10, 20], [10, -10, 20],
        ],
        dtype=np.float32,
    ).reshape(-1, 3, 3)
    buf = bytearray(b"OpenOcto test binary STL".ljust(80, b"\x00"))
    buf += struct.pack("<I", len(verts))
    for tri in verts:
        buf += struct.pack("<3f", 0.0, 0.0, 1.0)
        for v in tri:
            buf += struct.pack("<3f", float(v[0]), float(v[1]), float(v[2]))
        buf += struct.pack("<H", 0)
    path.write_bytes(bytes(buf))
    return path


def test_glb_with_embedded_texture_and_binary_stl_normalization(tmp_path):
    glb_path = _write_minimal_glb_with_texture(tmp_path / "espresso_cup.glb")
    stats = prepare_mesh_for_mujoco(glb_path, tmp_path / "out", target_max_extent_m=0.06)
    assert Path(stats.obj_path).is_file()
    assert stats.texture_path is not None and Path(stats.texture_path).is_file()
    assert stats.extents_m[2] == pytest.approx(0.06, abs=1e-4)
    assert stats.min_xyz[2] == pytest.approx(0.0, abs=1e-5)

    stl_path = _write_binary_stl_box(tmp_path / "cad_bracket.stl")
    stl_stats = prepare_mesh_for_mujoco(stl_path, tmp_path / "out_stl", target_max_extent_m=0.05)
    assert Path(stl_stats.obj_path).is_file()
    assert max(stl_stats.extents_m) == pytest.approx(0.05, abs=1e-4)


@pytest.mark.physics
def test_external_mjcf_xml_auto_mounts_franka_panda_and_steps(tmp_path):
    xml = """<mujoco model="custom_lab_room">
      <worldbody>
        <light pos="0.5 0 2.0" dir="0 0 -1" diffuse="0.7 0.7 0.7"/>
        <geom name="room_floor" type="plane" size="3 3 0.05" pos="0 0 -0.75" rgba="0.2 0.22 0.25 1"/>
        <geom name="custom_desk" type="box" pos="0.45 0 -0.035" size="0.55 0.45 0.035" rgba="0.6 0.45 0.3 1"/>
        <body name="custom_widget" pos="0.42 0.05 0.025">
          <freejoint name="custom_widget_free"/>
          <geom name="custom_widget_geom" type="box" size="0.025 0.018 0.025" mass="0.08" rgba="0.9 0.2 0.1 1"/>
        </body>
      </worldbody>
    </mujoco>"""
    xml_path = tmp_path / "custom_room.xml"
    xml_path.write_text(xml, encoding="utf-8")

    bp, bp_file = import_3d_asset_as_blueprint(xml_path, scene_id="scene_custom_mjcf", output_dir=tmp_path / "out")
    assert bp.external_mjcf_path == str(xml_path.resolve())
    with UniversalSceneWorld(bp, base_dir=bp_file.parent, seed=9000, render=False) as world:
        assert any("custom_widget" in name for name in world.object_body_names)
        # Execute real Mink IK + MuJoCo steps on the auto-mounted Panda inside the external MJCF room!
        plan = world.plan_skill("observe")
        status = world.step(plan[0])
        assert status["control_steps"] == 1
        assert len(status["joint_pos"]) == 7


@pytest.mark.physics
@pytest.mark.rendering
def test_glb_import_compiles_renders_and_seals_physics_fingerprint(tmp_path, monkeypatch, capsys):
    glb_path = _write_minimal_glb_with_texture(tmp_path / "custom_cube.glb")
    monkeypatch.setattr(
        "sys.argv",
        ["openocto", "import-scene", str(glb_path), "--id", "scene_cli_glb", "--surface", "white_marble", "--output-dir", str(tmp_path / "imp"), "--preview"],
    )
    assert cli.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["valid"] is True
    assert out["scenario_id"] == "scene_cli_glb"
    assert len(out["physics_fingerprint_sha256"]) == 64
    assert "rgb" in out["previews"] and Path(out["previews"]["rgb"]).is_file()
    assert "front_iso" in out["previews"] and Path(out["previews"]["front_iso"]).is_file()


@pytest.mark.physics
@pytest.mark.rendering
def test_studio_upload_and_compose_apis_register_live_3d_scenes(tmp_path):
    glb_path = _write_minimal_glb_with_texture(tmp_path / "uploaded_mug.glb")
    b64 = base64.b64encode(glb_path.read_bytes()).decode("ascii")
    service = DashboardService(Settings(output_dir=tmp_path))
    service._preview = lambda: None
    with TestClient(create_app(service)) as client:
        cat = client.get("/api/scenes/catalog").json()
        assert "oak_wood" in cat["surface_materials"] and "ceramic_mug" in cat["mesh_presets"]
        resp = client.post(
            "/api/scenes/import-upload",
            json={"filename": "uploaded_mug.glb", "content_base64": b64, "scene_id": "scene_ui_glb", "surface_material": "esd_mat"},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["scenario"]["id"] == "scene_ui_glb"
        assert client.get(data["previews"]["rgb"]).status_code == 200
        # Cross-origin blocked on upload endpoint
        assert client.post("/api/scenes/import-upload", json={"filename": "a.glb", "content_base64": b64}, headers={"Origin": "https://evil.example"}).status_code == 403


@pytest.mark.physics
@pytest.mark.rendering
@pytest.mark.parametrize("scene_id", ["scene_kitchen_mug", "scene_pcb_lab", "scene_warehouse_pack"])
def test_builtin_realistic_3d_scenes_pass_real_mujoco_manipulation(tmp_path, scene_id):
    assert scene_id in {s.id for s in list_scenarios()}
    res = run_episode(Settings(scenario_id=scene_id, mode="engineering", output_dir=tmp_path, render_width=320, render_height=240))
    ev = res.get("privileged_evaluation", {})
    assert res["status"] == "success", f"{scene_id} failed: {res.get('termination_reason')} eval={json.dumps(ev, indent=2)}"
    assert res["success"] is True
    assert ev["progress_score"] == 1.0
    assert ev["safety_score"] == 1.0
