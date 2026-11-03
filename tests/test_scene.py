"""Importação de geometria: mundo Z-up e formatos NPZ de todas as câmeras."""

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from is_viewer.web.pages import WEB_DIRECTORY
from scripts.import_world3d import camera_pose, map_polygons


class SceneTests(unittest.TestCase):
    def test_camera_center_uses_inverse_extrinsics_in_both_shapes(self):
        rotation = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
        center = np.array([3.0, 4, 2])
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = -rotation @ center
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "camera.npz"
            for shape in (transform, transform[:3]):
                np.savez(
                    path,
                    rt=shape,
                    K=np.eye(3),
                    nK=np.eye(3),
                    dist=np.zeros((1, 5)),
                    roi=np.array([0, 0, 1280, 720]),
                )
                camera = camera_pose(path, 7)
                np.testing.assert_allclose(camera["position"], center)
                np.testing.assert_allclose(camera["forward"], rotation.T @ [0, 0, 1])
                self.assertTrue(camera["map_only"])

    def test_map_requires_explicit_trust_and_preserves_coordinates(self):
        polygons = np.empty(1, dtype=object)
        polygons[0] = [[1.0, 2, 0], [3.0, 4, 0], [5.0, 6, 0]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "map.npz"
            np.savez(path, lista=polygons)
            with self.assertRaises(ValueError):
                map_polygons(path)
            self.assertEqual(map_polygons(path, True), polygons.tolist())

    def test_nonfinite_map_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "map.npz"
            np.savez(path, lista=[[[float("nan"), 0, 0], [1, 0, 0], [0, 1, 0]]])
            with self.assertRaises(ValueError):
                map_polygons(path)

    def test_supplied_scene_contains_seven_calibrations_and_original_map(self):
        scene = json.loads((WEB_DIRECTORY / "static/world3d-scene.json").read_text())
        self.assertEqual(scene["units"], "m")
        cameras = {row["id"]: row for row in scene["cameras"]}
        self.assertEqual(set(cameras), {1, 2, 3, 4, 7, 8, 9})
        np.testing.assert_allclose(
            cameras[1]["position"], [2.7367904119, 3.6985051546, 2.8676400254]
        )
        self.assertEqual(
            [i for i, row in cameras.items() if row["map_only"]], [7, 8, 9]
        )
        self.assertEqual([len(p) for p in scene["map"]["polygons"]], [146, 65, 71, 36])

    def test_renumbered_calibrations_preserve_original_bytes(self):
        directory = Path(__file__).resolve().parents[1] / "data/world3d/calibrations"
        expected = {
            7: "4bd05bf7625d1ba190ac6e7c92b6bdfc5ee3a8ca28a3cd27d8859e87ec279eea",
            8: "b251d70fe125d45c7ed889aa14cdf318bef96ca00e873ba3eb769bd101fe1e1c",
            9: "d60fd36515ed940a416ec48b497e97017e9a17bf8a600ae0dcb754e2e65b8ca5",
        }
        scene = json.loads((WEB_DIRECTORY / "static/world3d-scene.json").read_text())
        for camera_id, digest in expected.items():
            path = directory / f"calib_rt{camera_id}.npz"
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            self.assertEqual(
                next(row for row in scene["cameras"] if row["id"] == camera_id),
                camera_pose(path, camera_id),
            )
        self.assertFalse((directory / "calib_rt6.npz").exists())

    def test_glb_camera_model_matches_calibrated_world_after_axis_rotation(self):
        model = WEB_DIRECTORY / "static/models/labsea.glb"
        with model.open("rb") as source:
            magic, version, _ = struct.unpack("<4sII", source.read(12))
            size, chunk_type = struct.unpack("<I4s", source.read(8))
            gltf = json.loads(source.read(size))
        self.assertEqual((magic, version, chunk_type), (b"glTF", 2, b"JSON"))
        node = next(
            node for node in gltf["nodes"] if node.get("name") == "CameraModel_001"
        )
        x, y, z = node["translation"]
        scene = json.loads((WEB_DIRECTORY / "static/world3d-scene.json").read_text())
        camera = next(item for item in scene["cameras"] if item["id"] == 1)
        np.testing.assert_allclose([x, -z, y], camera["position"], atol=1e-5)
