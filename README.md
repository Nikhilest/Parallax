# Multi-View RGB-D Object Association

*Repository identifier: Parallax · Version 1*

A local, synthetic RGB-D experiment in persistent object identity. The program renders a scene, detects objects, transforms their visible surfaces into world coordinates and compares three ways to assign observations to an inventory. The default detector uses RGB and depth. A separate diagnostic uses reference masks to isolate association errors.

V1 was developed with AI assistance. The measurements below come from a single synthetic room. Real-world performance on ARKitScenes remains untested.

## Run locally

From the repository root, use a Python environment with NumPy. The benchmark was verified with Python 3.14.2 and NumPy 2.5.5. Install the dependency with `python -m pip install -r requirements.txt` if needed. The benchmark runs offline on a CPU.

```sh
python -B parallax.py
python -B parallax.py --condition noisy --json
python -B parallax.py --reference-masks
python -B parallax.py --seed 71
python -B -m unittest -v
```

The first command runs clean, noisy and stress conditions. The JSON command prints the inventory for every method, including each predicted ID, class, estimated center in metres and observation count. The reference-mask command is a diagnostic with privileged input. The alternative seed changes sensor noise while keeping the room and trajectory fixed. The program reads the fixture beside the script and writes results to standard output.

## Experiment

The question is whether depth-consistent reprojection helps resolve repeated objects when their apparent centers shift across viewpoints. Each run uses the same observations for all three methods. The fixture defines four identical seat-shaped **cuboid proxies** and a cabinet, a 26-frame camera sweep and return, 160 × 120 images and seed 29. The three adjacent seats have 9 cm gaps. The nearer objects can hide parts of the rear seat. The scene is stationary.

| Condition | Depth noise SD | Depth dropout | Translation SD per axis | Yaw SD |
| --- | ---: | ---: | ---: | ---: |
| clean | 0 mm | 0% | 0 cm | 0° |
| noisy | 8 mm | 10% | 2.5 cm | 0.8° |
| stress | 15 mm | 25% | 6 cm | 1.8° |

The renderer uses a pinhole camera and ray–box intersections. The nearest hit supplies the RGB class color, optical depth and reference identity. Depth noise and pose errors are independent Gaussian draws. Dropout is independent per pixel. The renderer uses the true camera pose and perturbs only the pose reported to the mapper. Zero depth indicates missing data or background.

## How it works

1. **Detection** — Exact RGB colors identify the two synthetic classes. Four-connected pixels with valid depth and adjacent depth differences below 9 cm form candidate instances. Components under 45 pixels are discarded. The default detector has no access to instance IDs. In reference mode, visible pixels are grouped using the renderer's true instance masks, with the same minimum size. The mapper receives only class, pixels and 3D points.
2. **Projection** — Camera axes point right, down and forward. World Y points up. For pixel coordinates (u, v), optical depth z and intrinsics K, the camera point is z K⁻¹ [u, v, 1]ᵀ. The camera-to-world pose maps it to R p + t. Reprojection applies the inverse rigid transform and divides by camera depth. Pixel arrays store (row, column).
3. **Fusion** — Each track retains the latest observed point per 4 cm world voxel. Its center estimate is the midpoint of the per-axis 5th and 95th percentiles. This trims outliers but can bias centers for partly observed objects. Each observation uses the coordinate-wise median of its points.
4. **Association** — Compare each observation with the pre-frame inventory. Only same-class candidates within 60 cm are eligible. All methods create a new track for an unmatched observation. Tracks persist across occlusion.
   - **nearest** chooses the best positive score independently for each observation. Score = 0.45 − distance in metres. Multiple detections can match one track.
   - **exclusive** uses the same score but maximizes the total over one-to-one assignments. A bitmask dynamic program considers skipping each track or assigning it to one unused observation. Its exponential cost limits the solver to 12 detections per frame.
   - **visibility** uses exclusive assignment and adds 0.30 × support to the distance score. It projects track points into the current image. Missing depth, out-of-view points and points more than 12 cm behind a nearer surface are excluded. A supported point lands inside the detection mask within 12 cm of measured depth. Support is the supported count divided by the greater of 20 and the testable count. The denominator floor reduces confidence in small samples. These constants are heuristics.

## Scoring

A detection receives its majority reference identity for scoring. Mixed detections contain pixels from more than one object. The majority rule can hide errors inside a mask, so the program reports the mixed count separately.

- **Duplicates** sum the extra distinct predicted IDs per reference object. If an object appears in three tracks, it contributes two duplicates.
- **Merged tracks** count predictions containing observations from multiple reference identities. **Split objects** count reference identities assigned to multiple tracks. **Missed objects** have no assigned observations.
- **Merge pairs** count pairs of detections grouped together despite different reference identities. **Split pairs** count pairs from the same reference identity placed in different tracks. Long tracks contribute more pairs.
- **Error cm** is mean Euclidean distance from each predicted center to the annotated center of that track's most frequent identity. This is a per-track error. Duplicates can contribute multiple times and missed objects contribute no center error.

## Observed results

These are local runs on the single synthetic fixture. Each condition has five physical objects, with zero missed objects in these runs.

| Input | Condition | Method | Tracks | Duplicates | Merged | Split | Merge pairs | Split pairs | Error cm |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Detector | Clean | nearest | 6 | 2 | 1 | 2 | 348 | 225 | 10.10 |
| Detector | Clean | exclusive | 8 | 4 | 1 | 4 | 56 | 387 | 13.34 |
| Detector | Clean | visibility | 7 | 3 | 1 | 3 | 56 | 318 | 10.03 |
| Detector | Noisy | nearest | 9 | 6 | 2 | 5 | 36 | 413 | 18.95 |
| Detector | Noisy | exclusive | 9 | 6 | 2 | 5 | 36 | 433 | 19.21 |
| Detector | Noisy | visibility | 7 | 4 | 2 | 4 | 76 | 290 | 15.90 |
| Detector | Stress | nearest | 8 | 6 | 2 | 5 | 143 | 379 | 21.43 |
| Detector | Stress | exclusive | 10 | 7 | 2 | 5 | 81 | 458 | 22.74 |
| Detector | Stress | visibility | 9 | 6 | 2 | 5 | 64 | 406 | 22.69 |
| Reference | Clean | nearest | 7 | 2 | 0 | 2 | 0 | 202 | 8.92 |
| Reference | Clean | exclusive | 7 | 2 | 0 | 2 | 0 | 202 | 8.92 |
| Reference | Clean | visibility | 5 | 0 | 0 | 0 | 0 | 0 | 3.14 |
| Reference | Noisy | nearest | 7 | 2 | 0 | 2 | 0 | 213 | 13.43 |
| Reference | Noisy | exclusive | 7 | 2 | 0 | 2 | 0 | 213 | 13.43 |
| Reference | Noisy | visibility | 5 | 0 | 0 | 0 | 0 | 0 | 6.84 |
| Reference | Stress | nearest | 8 | 5 | 2 | 4 | 101 | 347 | 16.23 |
| Reference | Stress | exclusive | 9 | 6 | 2 | 5 | 122 | 578 | 17.18 |
| Reference | Stress | visibility | 6 | 3 | 2 | 3 | 78 | 281 | 13.89 |

At seed 29 the detector produced 131, 113 and 106 detections, of which 4, 12 and 13 were mixed. Reference masks gave 130 observations in each condition. On noisy detector input, visibility reduced duplicates and center error but increased merge pairs. On stress input it also increased center error relative to nearest. The second seed, 71, produced 119 noisy detections. Visibility reduced duplicates from 7 to 3 and center error from 23.39 to 20.35 cm, while merge pairs increased from 22 to 42.

## Scope and next experiment

V1 uses class-coded RGB, ideal cuboids, known intrinsics, independent pose jitter and a single synthetic room. There is no learned detector, estimated covariance, pose recovery, drift model, held-out room evaluation or ARKitScenes validation. The reference-mask results measure association with privileged segmentation. A mixed component can corrupt an entire track because fusion has no rollback.

Next, hold out layouts with different gaps and occluders, repeat across seeds, and compare merge and split pairs at fixed thresholds. Then use one permitted ARKitScenes capture to check timestamp pairing, depth units and pose direction against projected geometry. Audit per-frame identities before reporting real-data scores. See [Apple's data documentation](https://github.com/apple-aiml-research/ARKitScenes/blob/main/DATA.md) and [license](https://github.com/apple-aiml-research/ARKitScenes/blob/main/LICENSE).
