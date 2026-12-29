"""Synthetic pinhole RGB-D renderer and a color/depth component detector."""
from dataclasses import dataclass
import numpy as np

COLORS = {"seat": (240, 85, 45), "cabinet": (40, 120, 230)}


@dataclass
class Frame:
    rgb: np.ndarray
    depth: np.ndarray
    K: np.ndarray
    pose: np.ndarray  # camera to world, column-vector convention


@dataclass
class Observation:
    label: str
    points: np.ndarray
    pixels: np.ndarray  # row, column pairs for scoring


def camera(config, angle):
    theta = np.radians(angle)
    origin = np.array([np.sin(theta) * config["radius_m"],
                       config["camera_height_m"], np.cos(theta) * config["radius_m"]])
    forward = np.array(config["target_m"]) - origin
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
    pose[:3, 3] = origin
    f = config["focal_px"]
    K = np.array([[f, 0, (config["width"] - 1) / 2],
                  [0, f, (config["height"] - 1) / 2], [0, 0, 1]])
    return K, pose


def unproject(pixels, depth, K, pose):
    uv1 = np.column_stack((pixels[:, 1], pixels[:, 0], np.ones(len(pixels))))
    camera_points = (uv1 @ np.linalg.inv(K).T) * depth[:, None]
    return camera_points @ pose[:3, :3].T + pose[:3, 3]


def project(points, K, pose):
    camera_points = (points - pose[:3, 3]) @ pose[:3, :3]
    image = camera_points @ K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = image[:, :2] / image[:, 2:3]
    return uv, camera_points[:, 2]


def render(config, angle, noise, rng):
    K, pose = camera(config, angle)
    shape = (config["height"], config["width"])
    v, u = np.indices(shape)
    rays = np.stack((u, v, np.ones(shape)), axis=-1) @ np.linalg.inv(K).T
    # Rays have camera z=1, so the intersection parameter is optical depth.
    rays = rays @ pose[:3, :3].T
    depth = np.full(shape, np.inf)
    truth = np.full(shape, -1, dtype=int)
    rgb = np.zeros((*shape, 3), dtype=np.uint8)
    for index, obj in enumerate(config["objects"]):
        offset = np.array(obj["center"]) - pose[:3, 3]
        half = np.array(obj["size"]) / 2
        with np.errstate(divide="ignore"):
            a = (offset - half) / rays
            b = (offset + half) / rays
        near = np.minimum(a, b).max(axis=-1)
        far = np.maximum(a, b).min(axis=-1)
        hit = (near > 0) & (near <= far) & (near < depth)
        depth[hit] = near[hit]
        truth[hit] = index
        rgb[hit] = COLORS[obj["class"]]
    depth += rng.normal(0, noise["depth_sigma_m"], shape)
    depth[(truth < 0) | (rng.random(shape) < noise["dropout"])] = 0
    # Perturb the reported pose only, after rendering the true view.
    yaw = np.radians(rng.normal(0, noise["yaw_sigma_deg"]))
    c, s = np.cos(yaw), np.sin(yaw)
    pose[:3, :3] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ pose[:3, :3]
    pose[:3, 3] += rng.normal(0, noise["pose_sigma_m"], 3)
    return Frame(rgb, depth, K, pose), truth


def detect(frame):
    """Find four-connected same-color components with continuous depth."""
    observations = []
    height, width = frame.depth.shape
    for label, color in COLORS.items():
        remaining = np.all(frame.rgb == color, axis=2) & (frame.depth > 0)
        for row, col in np.argwhere(remaining):
            if not remaining[row, col]:
                continue
            stack = [(row, col)]
            remaining[row, col] = False
            component = []
            while stack:
                y, x = stack.pop()
                component.append((y, x))
                for ny, nx in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                    if (0 <= ny < height and 0 <= nx < width and remaining[ny, nx]
                            and abs(frame.depth[ny, nx] - frame.depth[y, x]) < 0.09):
                        remaining[ny, nx] = False
                        stack.append((ny, nx))
            if len(component) >= 45:
                pixels = np.array(component)
                points = unproject(pixels, frame.depth[tuple(pixels.T)], frame.K, frame.pose)
                observations.append(Observation(label, points, pixels))
    return observations
