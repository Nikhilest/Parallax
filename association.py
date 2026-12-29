"""Online association for small, static scenes. All distances are in metres."""
from dataclasses import dataclass, field
import numpy as np
from scene import project


@dataclass
class Track:
    label: str
    cells: dict = field(default_factory=dict)
    views: int = 0

    def add(self, points):
        # Keep one representative per 4 cm voxel, replacing it on revisits.
        keys = np.floor(points / 0.04).astype(int)
        for key, point in zip(keys, points):
            self.cells[tuple(key)] = point
        self.views += 1

    @property
    def points(self):
        return np.array(list(self.cells.values()))

    @property
    def center(self):
        points = self.points
        # Trim extreme voxels so pose noise and isolated outliers have less leverage.
        low, high = np.quantile(points, [0.05, 0.95], axis=0)
        return (low + high) / 2


def assign(scores):
    """Maximize total positive score, one match per row and column, or skip.
    Each bit in a state records an observation already assigned to a track.
    """
    count, tracks = scores.shape
    if count > 12:
        raise ValueError("Small-scene solver supports at most 12 observations per frame")
    states = {0: (0.0, ())}
    for j in range(tracks):
        updated = states.copy()
        for used, (value, pairs) in states.items():
            for i in range(count):
                bit = 1 << i
                if used & bit or scores[i, j] <= 0:
                    continue
                total = value + scores[i, j]
                key = used | bit
                if key not in updated or total > updated[key][0]:
                    updated[key] = (total, pairs + ((i, j),))
        states = updated
    return dict(max(states.values(), key=lambda state: state[0])[1])


def visible_support(track, frame, observation):
    """Fraction of testable projections supported by the candidate mask."""
    uv, z = project(track.points, frame.K, frame.pose)
    h, w = frame.depth.shape
    valid = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 0.5)
    valid &= (uv[:, 1] >= 0) & (uv[:, 1] < h - 0.5)
    x, y = np.rint(uv[valid]).astype(int).T
    measured = frame.depth[y, x]
    delta = measured - z[valid]
    testable = (measured > 0) & (delta >= -0.12)
    if not testable.any():
        return 0.0
    mask = np.zeros_like(frame.depth, dtype=bool)
    mask[tuple(observation.pixels.T)] = True
    confirmed = testable & (delta <= 0.12) & mask[y, x]
    # A few surviving rays are weak evidence, even if all of them agree.
    return float(confirmed.sum() / max(20, testable.sum()))


class Inventory:
    def __init__(self, method):
        if method not in ("nearest", "exclusive", "visibility"):
            raise ValueError(method)
        self.method = method
        self.tracks = []

    def update(self, frame, observations):
        # Compare against the same pre-frame inventory for all observations.
        scores = np.zeros((len(observations), len(self.tracks)))
        centers = [track.center for track in self.tracks]
        for i, obs in enumerate(observations):
            location = np.median(obs.points, axis=0)
            for j, track in enumerate(self.tracks):
                if track.label != obs.label:
                    continue
                distance = np.linalg.norm(location - centers[j])
                if distance > 0.60:
                    continue
                scores[i, j] = 0.45 - distance
                if self.method == "visibility":
                    scores[i, j] += 0.30 * visible_support(track, frame, obs)
        if self.method == "nearest":
            matches = {i: int(np.argmax(row)) for i, row in enumerate(scores)
                       if len(row) and row.max() > 0}
        else:
            matches = assign(scores)
        ids = []
        for i, obs in enumerate(observations):
            if i not in matches:
                matches[i] = len(self.tracks)
                self.tracks.append(Track(obs.label))
            index = matches[i]
            self.tracks[index].add(obs.points)
            ids.append(index)
        return ids
