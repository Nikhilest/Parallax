import json
from pathlib import Path
import unittest
import numpy as np
from association import Inventory, Track, assign, visible_support
from parallax import evaluate, run
from scene import Frame, Observation, camera, detect, project, render, unproject, COLORS

CONFIG = json.loads(Path(__file__).with_name("fixture.json").read_text(encoding="utf-8"))


class GeometryTests(unittest.TestCase):
    def test_known_pose(self):
        pose = np.array([[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]])
        K = np.array([[2, 0, 4], [0, 4, 5], [0, 0, 1]])
        points = unproject(np.array([[7, 6]]), np.array([2]), K, pose)
        np.testing.assert_allclose(points, [[0, 4, 5]])

    def test_camera_round_trip(self):
        K, pose = camera(CONFIG, -42)
        np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(pose[:3, :3]), 1)
        pixels = np.array([[0, 0], [50, 90], [119, 159]])
        depths = np.array([1.5, 2, 3])
        uv, z = project(unproject(pixels, depths, K, pose), K, pose)
        np.testing.assert_allclose(uv, pixels[:, ::-1], atol=1e-10)
        np.testing.assert_allclose(z, depths)

    def test_occlusion_and_surface_depth(self):
        config = dict(CONFIG, objects=[
            {"class": "seat", "center": [0, 0.55, 0], "size": [1, 1, 1]},
            {"class": "cabinet", "center": [0, 0.55, 1.5], "size": [1, 1, 1]}],
            camera_height_m=0.55, width=161, height=121)
        frame, truth = render(config, 0, CONFIG["conditions"]["clean"], np.random.default_rng(0))
        self.assertEqual(truth[60, 80], 1)
        self.assertAlmostEqual(frame.depth[60, 80], 1.1)
        self.assertEqual(frame.depth[0, 0], 0)

    def test_detector_splits_depth_edge_and_ignores_holes(self):
        rgb = np.full((10, 20, 3), COLORS["seat"], dtype=np.uint8)
        depth = np.ones((10, 20))
        depth[:, 10:] = 2
        depth[0, 0] = 0
        result = detect(Frame(rgb, depth, np.eye(3), np.eye(4)))
        self.assertEqual([len(obs.points) for obs in result], [99, 100])
        self.assertTrue(all(obs.label == "seat" for obs in result))


class AssociationTests(unittest.TestCase):
    def test_global_assignment_and_unmatched(self):
        scores = np.array([[9, 8], [7, -1], [0, -2]])
        self.assertEqual(assign(scores), {1: 0, 0: 1})
        self.assertEqual(assign(np.zeros((0, 4))), {})
        self.assertEqual(assign(np.zeros((3, 0))), {})

    def test_one_to_one_and_class_gate(self):
        frame = Frame(np.zeros((1, 1, 3)), np.ones((1, 1)), np.eye(3), np.eye(4))
        seat = Observation("seat", np.array([[0, 0, 1]]), np.array([[0, 0]]))
        cabinet = Observation("cabinet", seat.points, seat.pixels)
        inv = Inventory("exclusive")
        self.assertEqual(inv.update(frame, [seat]), [0])
        ids = inv.update(frame, [seat, seat, cabinet])
        self.assertEqual(sorted(ids), [0, 1, 2])
        self.assertEqual(inv.tracks[ids[2]].label, "cabinet")

    def test_visibility_ignores_occluded_and_missing(self):
        pixels = np.argwhere(np.ones((5, 5)))
        points = unproject(pixels, np.ones(25), np.eye(3), np.eye(4))
        track = Track("seat")
        track.add(points)
        obs = Observation("seat", points, pixels)
        frame = Frame(np.zeros((5, 5, 3)), np.ones((5, 5)), np.eye(3), np.eye(4))
        self.assertEqual(visible_support(track, frame, obs), 1)
        frame.depth[0] = 0
        frame.depth[1] = 0.5
        self.assertEqual(visible_support(track, frame, obs), 0.75)
        frame.depth[:] = 1.5
        self.assertEqual(visible_support(track, frame, obs), 0)

    def test_metric_counts(self):
        tracks = [Track("seat"), Track("seat")]
        for i, track in enumerate(tracks):
            track.add(np.array([CONFIG["objects"][i]["center"]]))
        result = evaluate(tracks, [(0, 0), (0, 0), (0, 1), (1, 1)], CONFIG["objects"])
        self.assertEqual(result["duplicates"], 1)
        self.assertEqual(result["merged_tracks"], 1)
        self.assertEqual(result["split_objects"], 1)
        self.assertEqual(result["missed_objects"], 3)
        self.assertEqual(result["false_merge_pairs"], 2)
        self.assertEqual(result["false_split_pairs"], 1)
        self.assertEqual(result["mean_center_error_cm"], 0)


class PipelineTests(unittest.TestCase):
    def test_seeded_detector_replay(self):
        config = dict(CONFIG, angles_deg=CONFIG["angles_deg"][:3])
        first = run(config, "noisy")
        self.assertEqual(first, run(config, "noisy"))
        self.assertGreater(first["detections"], 0)
        for row in first["methods"].values():
            self.assertEqual(sum(t["observations"] for t in row["inventory"]), first["detections"])

    def test_reference_mask_benchmark(self):
        result = run(CONFIG, "noisy", reference_masks=True)
        self.assertEqual(result["mixed_detections"], 0)
        self.assertEqual(result["detections"], 130)
        self.assertEqual(result["methods"]["nearest"]["duplicates"], 2)
        row = result["methods"]["visibility"]
        self.assertEqual(row["tracks"], 5)
        self.assertEqual(row["false_merge_pairs"], 0)
        self.assertEqual(row["false_split_pairs"], 0)
        self.assertAlmostEqual(row["mean_center_error_cm"], 6.84, places=2)


if __name__ == "__main__":
    unittest.main()
