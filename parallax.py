"""Run a reproducible synthetic RGB-D inventory benchmark."""
import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path
import numpy as np
from scene import render, detect, unproject, Observation
from association import Inventory

METHODS = ("nearest", "exclusive", "visibility")


def reference_observations(frame, truth, objects):
    """Diagnostic only. Group valid pixels by true visible instance, strip IDs."""
    result = []
    for index, obj in enumerate(objects):
        pixels = np.argwhere((truth == index) & (frame.depth > 0))
        if len(pixels) >= 45:
            depth = frame.depth[tuple(pixels.T)]
            points = unproject(pixels, depth, frame.K, frame.pose)
            result.append(Observation(obj["class"], points, pixels))
    return result


def evaluate(tracks, assignments, objects):
    """Score every detection by its majority reference identity."""
    by_track = [Counter() for _ in tracks]
    by_object = [set() for _ in objects]
    for index, identity in assignments:
        by_track[index][identity] += 1
        by_object[identity].add(index)
    merges = sum(len(counts) > 1 for counts in by_track)
    splits = sum(len(ids) > 1 for ids in by_object)
    duplicates = sum(max(0, len(ids) - 1) for ids in by_object)
    predicted_pairs = sum(comb(sum(counts.values()), 2) for counts in by_track)
    true_pairs = sum(comb(n, 2) for n in Counter(identity for _, identity in assignments).values())
    correct_pairs = sum(comb(n, 2) for counts in by_track for n in counts.values())
    errors = []
    for i, counts in enumerate(by_track):
        identity = counts.most_common(1)[0][0]
        errors.append(np.linalg.norm(tracks[i].center - objects[identity]["center"]))
    return {
        "tracks": len(tracks), "duplicates": duplicates,
        "merged_tracks": merges, "split_objects": splits,
        "false_merge_pairs": predicted_pairs - correct_pairs,
        "false_split_pairs": true_pairs - correct_pairs,
        "missed_objects": sum(not ids for ids in by_object),
        "mean_center_error_cm": round(float(np.mean(errors) * 100), 2) if errors else None,
        "inventory": [
            {"id": i, "class": track.label, "center_m": track.center.round(3).tolist(),
             "observations": track.views}
            for i, track in enumerate(tracks)
        ]
    }


def run(config, condition, reference_masks=False):
    rng = np.random.default_rng(config["seed"])
    methods = {name: Inventory(name) for name in METHODS}
    assignments = {name: [] for name in METHODS}
    mixed = 0
    for angle in config["angles_deg"]:
        frame, truth = render(config, angle, config["conditions"][condition], rng)
        if reference_masks:
            observations = reference_observations(frame, truth, config["objects"])
        else:
            observations = detect(frame)
        # The association methods receive observations without reference IDs.
        ids = {name: inventory.update(frame, observations) for name, inventory in methods.items()}
        labels = []
        for obs in observations:
            counts = np.bincount(truth[tuple(obs.pixels.T)])
            mixed += int(np.count_nonzero(counts) > 1)
            labels.append(int(counts.argmax()))
        for name in methods:
            assignments[name].extend(zip(ids[name], labels))
    return {
        "condition": condition, "seed": config["seed"],
        "input": "reference_masks" if reference_masks else "rgbd_detector",
        "frames": len(config["angles_deg"]), "objects": len(config["objects"]),
        "detections": len(assignments[METHODS[0]]),
        "mixed_detections": mixed,
        "methods": {name: evaluate(inv.tracks, assignments[name], config["objects"])
                    for name, inv in methods.items()}
    }


def main():
    config = json.loads(Path(__file__).with_name("fixture.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=config["conditions"])
    parser.add_argument("--seed", type=int, default=config["seed"])
    parser.add_argument("--reference-masks", action="store_true",
                        help="use ideal visible instance masks to isolate association errors")
    parser.add_argument("--json", action="store_true", help="include the full object inventories")
    args = parser.parse_args()
    config["seed"] = args.seed
    conditions = [args.condition] if args.condition else config["conditions"]
    results = [run(config, condition, args.reference_masks) for condition in conditions]
    if args.json:
        print(json.dumps(results, indent=2))
        return
    print("Synthetic RGB-D |", results[0]["input"], "| seed", args.seed)
    for result in results:
        print(f"\n{result['condition']}: {result['frames']} frames, {result['objects']} objects, "
              f"{result['detections']} detections ({result['mixed_detections']} mixed)")
        print("method        tracks  duplicates  merged  split  missed  merge pairs  split pairs  error cm")
        for name, row in result["methods"].items():
            print(f"{name:12} {row['tracks']:7} {row['duplicates']:11} {row['merged_tracks']:7} "
                  f"{row['split_objects']:6} {row['missed_objects']:7} {row['false_merge_pairs']:12} "
                  f"{row['false_split_pairs']:12} {str(row['mean_center_error_cm']):>9}")


if __name__ == "__main__":
    main()
