# Position Pipelines

## Overview

Position pipelines in Spyglass turn raw video into time-stamped behavioral
variables: centroid (x, y), head orientation (radians), and velocity (cm/s).
These align with neural recordings for downstream decoding or linearization.

### What a position pipeline does

1. **Pose estimation.** A trained keypoint model (DeepLabCut, SLEAP, or any
    ndx-pose–compatible tool) runs on each video frame and outputs per-bodypart
    (x, y, likelihood) time series.
2. **Likelihood filtering.** Frames where the model's confidence is below a
    threshold are treated as missing data and interpolated over.
3. **Bodypart smoothing.** Each bodypart trajectory is independently
    interpolated across short gaps and smoothed with a moving average, removing
    jitter before orientation or centroid are calculated.
4. **Orientation.** A chosen pair (or triplet) of bodyparts defines the animal's
    head direction at each frame.
5. **Centroid.** One or more bodyparts are combined into a single (x, y)
    position estimate for the animal.
6. **Centroid smoothing.** The centroid is interpolated and smoothed a second
    time, giving a clean positional trajectory.
7. **Velocity.** 2D velocity and scalar speed are computed from the smoothed
    centroid using `np.gradient` (central differences) and optionally smoothed
    with a Gaussian kernel.

### Two pipelines: V1 and V2

|                    | V1                      | V2                                    |
| ------------------ | ----------------------- | ------------------------------------- |
| **Status**         | Stable, production      | Active development                    |
| **Tables**         | ~15 separate tables     | 3 core tables                         |
| **Tools**          | DLC only                | DLC, SLEAP (planned), ndx-pose import |
| **Backend**        | TensorFlow (DLC 2.x)    | PyTorch (DLC 3.x, SLEAP)              |
| **Storage**        | Custom NWB objects      | ndx-pose extension                    |
| **Parameters**     | 3 separate param tables | 1 unified `PoseParams`                |
| **Shared science** | `position/utils/`       | same                                  |

Both pipelines share the same underlying mathematical functions
(`position/utils/`). V2 consolidates V1's many intermediate tables into a
cleaner three-step flow: `PoseEstim → PoseV2 → PositionOutput`.

### Why V2 uses the PyTorch backend

DeepLabCut 3.x defaults to the **PyTorch** engine
(`deeplabcut.compat.DEFAULT_ENGINE = Engine.PYTORCH`), and Position V2
standardizes on it. V2's code is **engine-agnostic**: DLC 3.x supports both the
PyTorch and TensorFlow engines, and V2 dispatches to whichever a model was
trained with, so PyTorch is not strictly required. It is the recommended and
better-supported path, chiefly for **dependency coexistence**.

The TensorFlow backend forces tight, conflicting version pins that collide with
the rest of the modern scientific-Python stack and with the GPU runtimes
Spyglass already loads (the rest of Spyglass pulls in `jax` via
`non_local_detector`):

- **XLA / cuDNN collision.** TensorFlow and `jaxlib` each bundle their own
    XLA/CUDA and both try to register cuDNN/cuFFT/cuBLAS on the GPU
    (`Unable to register cuDNN factory ... already registered`).
- **numpy / jax version wedge.** DeepLabCut 3.x pins `numpy<2`; within that,
    TensorFlow forces an old `jax`, and the newer TensorFlow/`jax` releases that
    would line up each require `numpy 2`. No single set of versions satisfies
    all three.
- **Keras / tf-keras wedge.** TensorFlow 2.16+ ships Keras 3, which DeepLabCut's
    TF compat layer cannot load without `tf-keras`. The loader recurses
    infinitely (a `RecursionError` at import) unless you also set
    `TF_USE_LEGACY_KERAS=1` and install `tf-keras`.

The PyTorch engine has none of these problems: it coexists with modern `numpy`
and `jax`, keeps the whole Spyglass stack in one working environment, and is
DeepLabCut's actively-developed default. It is also the better-supported path
inside Spyglass: continued training resumes from a parent snapshot on PyTorch
(`train_network(snapshot_path=…)`), while the TensorFlow weight-resume mechanism
(`init_weights` in `pose_cfg`) is not exposed as a training kwarg.

If you are locked to a TensorFlow-trained DLC model, run that inference in a
**separate** environment (no `jax` / `non_local_detector`) and ingest the
resulting `.h5`/NWB via `PoseEstimSelection` with `task_mode="load"` or via
`ImportedPose`. See
[Troubleshooting → TensorFlow / jax conflict](./TROUBLESHOOTING.md) for the
migration fix.

### Training parameters: TensorFlow → PyTorch

The two DLC engines **count training length in different units**, and this is
the single most common source of confusion when moving a V1 (TF) workflow to V2
(PyTorch). They are *not* interchangeable:

|                  | TensorFlow (DLC 2.x)                | PyTorch (DLC 3.x)                                    |
| ---------------- | ----------------------------------- | ---------------------------------------------------- |
| Length unit      | **iteration** (one batch)           | **epoch** (one full pass over the train set)         |
| Length knob      | `maxiters`                          | `epochs`                                             |
| Snapshot cadence | `saveiters`                         | `save_epochs`                                        |
| Console cadence  | `displayiters`                      | `display_iters`                                      |
| Default length   | ~1,030,000 iterations               | 200 epochs                                           |
| Snapshot file    | `snapshot-<iter>.{index,meta,data}` | `snapshot-<epoch>.pt` (+ `snapshot-best-<epoch>.pt`) |

One epoch bundles `ceil(n_train_images / batch_size)` gradient steps, so the raw
counters are **not** comparable: on a ~100-frame training set with
`batch_size: 8`, epoch 200 is only ~2,400 gradient steps, far from both 200 TF
iterations and the ~1e6 iterations of a full TF run. PyTorch generally reaches
equal accuracy in **far fewer total updates**, which is why its default is 200
epochs rather than ~1M iterations.

> **Migration pitfall.** Do not copy a TensorFlow `maxiters` value into the
> PyTorch `epochs` field. A carried-over `epochs: 1030000` (the old TF default)
> means ~1,000,000 passes over the data, which never sensibly terminates and
> trains long past its best checkpoint. For Frank Lab-sized training sets, ~200
> epochs is the right scale.

**How V2 handles this for you.** `Model.train(key, epochs=N)` is
engine-agnostic: `DLCStrategy.apply_epochs` resolves the project's engine and
writes the correct native knob: `epochs` for PyTorch (the DLC 3.x default),
`maxiters` for an explicit `engine: tensorflow` model. The `dlc_default`
`ModelParams` set ships an explicit PyTorch budget (`epochs: 200`,
`save_epochs: 25`), matching DLC's own defaults; pass `epochs=` (or bake a
different value into `ModelParams`) to override. Declaring `epochs` in the tens
of thousands raises a warning, since that is the scale of a TensorFlow
`maxiters` value rather than a PyTorch epoch count.

**How to read training progress.** For a PyTorch model, count epochs: the
highest `snapshot-<epoch>.pt` (and `snapshot-best-<epoch>.pt`) in the model's
`train/` directory, and the `step` column of `learning_stats.csv` (which is the
epoch number). An empty `dlc-models-pytorch/` **and** an empty
`training-datasets/.../UnaugmentedDataSet.../` means training never started (the
training dataset was never created).

______________________________________________________________________

## Table Reference

### V1 → V2 table mapping

| V1 table                         | V2 table              | Notes                                                |
| -------------------------------- | --------------------- | ---------------------------------------------------- |
| `BodyPart`                       | `BodyPart`            | Reclassed `Manual` → `Lookup`                        |
| `DLCProject`                     | `Skeleton`            | Body-part set → explicit skeleton graph              |
| (none)                           | `Skeleton.BodyPart`   | Part table; no V1 equivalent                         |
| `DLCModelTrainingParams`         | `ModelParams`         |                                                      |
| `DLCModelTrainingSelection`      | `ModelSelection`      |                                                      |
| `DLCModelTraining`               | `Model`               |                                                      |
| `DLCModelInput`                  | `ModelParams`         | Merged into params                                   |
| `DLCModelSource`                 | `ModelParams`         | Merged into params                                   |
| `DLCModelParams`                 | `ModelParams`         |                                                      |
| `DLCModelSelection`              | `ModelSelection`      |                                                      |
| `DLCModel`                       | `Model`               |                                                      |
| `DLCModelEvaluation`             | `Model`               |                                                      |
| `DLCPoseEstimationSelection`     | `PoseEstimSelection`  |                                                      |
| `DLCPoseEstimation`              | `PoseEstim`           |                                                      |
| (none)                           | `PoseEstimParams`     | New; separates inference params (device, batch size) |
| `DLCSmoothInterpParams`          | `PoseParams`          | Consolidated into `smoothing` sub-dict               |
| `DLCCentroidParams`              | `PoseParams`          | Consolidated into `centroid` sub-dict                |
| `DLCOrientationParams`           | `PoseParams`          | Consolidated into `orient` sub-dict                  |
| `DLCSmoothInterpSelection`       | `PoseSelection`       |                                                      |
| `DLCCentroidSelection`           | `PoseSelection`       |                                                      |
| `DLCOrientationSelection`        | `PoseSelection`       |                                                      |
| `DLCSmoothInterpCohortSelection` | `PoseSelection`       | Cohort concept eliminated                            |
| `DLCSmoothInterpCohort`          | `PoseV2`              | Cohort concept eliminated                            |
| `DLCSmoothInterp`                | `PoseV2`              |                                                      |
| `DLCCentroid`                    | `PoseV2`              |                                                      |
| `DLCOrientation`                 | `PoseV2`              |                                                      |
| `DLCPosSelection`                | `PoseSelection`       |                                                      |
| `DLCPosV1`                       | `PoseV2`              |                                                      |
| `DLCPosVideoParams`              | `VidFileGroup`        |                                                      |
| `DLCPosVideoSelection`           | `VidFileGroup`        |                                                      |
| `DLCPosVideo`                    | `PoseV2.make_video()` | No longer stored as a table                          |
| `TrodesPosParams`                | (none)                | No V2 equivalent                                     |
| `TrodesPosSelection`             | (none)                | No V2 equivalent                                     |
| `TrodesPosV1`                    | (none)                | No V2 equivalent                                     |
| `TrodesPosVideo`                 | (none)                | No V2 equivalent                                     |
| `ImportedPose`                   | `ImportedPose`        | Unchanged; ingests external ndx-pose NWB files       |

### Key consolidations in V2

- **`DLCCentroidParams` + `DLCOrientationParams` + `DLCSmoothInterpParams`** →
    single `PoseParams` with three sub-dicts (`centroid`, `orient`,
    `smoothing`).
- **`DLCModelInput` + `DLCModelSource` + `DLCModelParams`** → single
    `ModelParams`.
- **Cohort pattern** (`DLCSmoothInterpCohort*`) eliminated. `PoseV2` handles
    multi-bodypart poses directly. Choosing *which* bodyparts feed
    centroid/orientation carries over to `PoseParams`; the cohort's ability to
    apply *different* smoothing parameters to different bodyparts within one run
    was dropped. A review of production V1 usage found a single parameter set
    always applied uniformly across a cohort's bodyparts.
- **Trodes tables** have no V2 equivalent because V2 focuses on video-based pose
    estimation rather than hardware position sensors.

### V2 pipeline diagram

```
VidFileGroup ──► ModelSelection ──► Model
                                      │
                               PoseEstimSelection
                                      │
                               PoseEstim   ◄── PoseEstimParams
                                      │
                               PoseSelection ◄── PoseParams
                                      │
                               PoseV2
                                      │
                               PositionOutput (merge)
```

### PoseParams sub-dicts

`PoseParams` stores three nested dicts in a single JSON blob:

```python
{
    "orient": {
        "method": "two_pt",  # "two_pt" | "bisector" | "none"
        "bodypart1": "greenLED",
        "bodypart2": "redLED",
        "smooth": True,  # Gaussian smooth orientation
        "interpolate": True,
        "smoothing_params": {"std_dev": 0.001},
    },
    "centroid": {
        "method": "2pt",  # "1pt" | "2pt" | "4pt"
        "points": {"point1": "greenLED", "point2": "redLED"},
        "max_LED_separation": 12.0,  # cm; frames exceeding this become NaN
    },
    "smoothing": {
        "likelihood_thresh": 0.95,
        "interpolate": True,
        "interp_params": {"max_pts_to_interp": 10, "max_cm_to_interp": 15.0},
        "smooth": True,
        "smoothing_params": {"method": "moving_avg", "smoothing_duration": 0.05},
        "velocity_smoothing_std_dev": 0.1,  # seconds; None to disable
    },
}
```

Built-in presets:

```python
PoseParams.insert_default()  # 2-LED (greenLED + redLED_C)
PoseParams.insert_4LED_default()  # 4-LED (greenLED + redLED_C/L/R)
```

______________________________________________________________________

## Intentional Differences from V1

The following behaviors differ from V1 by design. They represent scientific
corrections or API improvements rather than missing functionality.

### 1. Velocity smoothed in 2D before speed is derived

**V1 behavior**: `DLCCentroid` computes scalar speed first (`|Δpos| / Δt`), then
Gaussian-smooths that 1D speed signal.

**V2 behavior**: `compute_velocity` (shared by both pipelines via
`position/utils/velocity.py`) computes 2D velocity with `np.gradient`,
optionally Gaussian-smooths the (vx, vy) vector, then derives scalar speed as
`√(vx² + vy²)`.

**Why**: Smoothing a scalar speed signal is asymmetric: it lowers peaks and
cannot raise them back. Smoothing the 2D velocity vector before collapsing to
speed preserves direction information and produces unbiased speed estimates.
Against V1, the scalar-first order correlates at 0.912; smoothing the vector
first reaches 0.999.

**Migration**: Use `smoothing.velocity_smoothing_std_dev` (seconds) in
`PoseParams` instead of V1's `speed_smoothing_std_dev`.

### 2. Orientation smoothing is opt-in

**V1 behavior**: `DLCOrientation.make()` always Gaussian-smooths the orientation
signal (unwrap → interpolate → Gaussian → wrap) whenever
`orient_method != "none"`, regardless of parameters.

**V2 behavior**: Orientation smoothing only runs when
`orient_params["smooth"] == True`. The default `PoseParams` preset sets
`smooth: True` with `std_dev: 0.001` (1 ms), matching V1 behavior.

**Why**: Making smoothing explicit gives users the ability to skip it for
workflows (e.g., MoSeq) that need raw orientation. Default params preserve
backward compatibility.

### 3. Orientation method names are descriptive

**V1 names**: `"red_green_orientation"`, `"red_led_bisector"`, `"none"`

**V2 names**: `"two_pt"`, `"bisector"`, `"none"`

Both call the same underlying functions from `position/utils/orientation.py`.
The V2 names are tool-agnostic (not LED-specific), supporting use with any
two-keypoint skeleton.

### 4. Three V1 param tables collapsed into one

V1 requires separate `DLCSmoothInterpParams`, `DLCCentroidParams`, and
`DLCOrientationParams` entries, each populated independently. V2 stores all
three as sub-dicts in a single `PoseParams` row, queried by dot notation:

```python
PoseParams & {"orient.method": "two_pt"}
PoseParams & {"smoothing.likelihood_thresh": 0.95}
```

### 5. V1 velocity uses `np.diff`; V2 uses `np.gradient`

**V1 behavior**: `calculate_velocity` in `dlc_utils.py` prepends NaN then uses
`np.diff` (forward differences), producing `n − 1` velocity values that are
padded back to `n` with a leading NaN. This systematically underestimates speed
at the last frame and loses information at boundaries.

**V2 behavior**: `compute_velocity` uses `np.gradient` (central differences at
interior points, one-sided differences at boundaries), returning `n` values with
no boundary artifacts.

### 6. Compute device (GPU/CPU) is a runtime choice, not a parameter

**V1 behavior**: GPU selection (`gputouse`) lived in the DLC parameter tables,
so the device a run happened to use was baked into the stored, hashed
parameters.

**V2 behavior**: V2 does not treat the compute device as a pipeline parameter.
The pose tool selects the best available device at run time (GPU if present, CPU
if not), so the tutorials set no `device`/`gputouse` field. Device selection is
a runtime concern, not part of a run's scientific provenance: the same model and
parameters give the same result on GPU or CPU, and keeping the device out of the
content-addressed parameters keeps identical parameter sets as one row. To force
a specific GPU, use the environment (e.g. `CUDA_VISIBLE_DEVICES`).

## FAQ

<details><summary>How do I load a model I already trained?</summary>

Point `Model.load` at the project's **`config.yaml`**.

```python
from spyglass.position.v2.train import Model

key = Model().load("/data/dlc/MyProj-me-2026-01-01/config.yaml")
# {'model_id': 'DLC_...'}
```

The training videos must already be registered in `VideoFile`, which means their
session's NWB file has been inserted.

```python
# NEEDS DUMMY CODE HERE
# declaring nwb
# insertion process
```

For models you did not train, such as those from DLC's model zoo, see
documentation for `external_videos=True`.

A return value with **no `model_id`** is not an error — see "Why did my import
return a `ModelSelection` key?" below.

</details>

<details><summary>Why did my import return a <code>ModelSelection</code> key instead of a <code>model_id</code>?</summary>

The project held no trained snapshot, so there is nothing to run inference with
and no `Model` row is created. You get the selection to train instead, and
`load` says so:

```
Loaded model not yet trained: no snapshot in /data/dlc/FreshProj-.../config.yaml.
Registered ModelSelection ms-dlc-20260101-abc12345 instead of a Model.
Train with `Model().populate({'tool': 'DLC', 'model_params_id': ..., ...})`
```

```python
key = Model().load("/data/dlc/FreshProj-me-2026-01-01/config.yaml")
# {'tool': 'DLC', 'model_params_id': ..., 'vid_group_id': ..., ...}

if "model_id" not in key:
    Model().populate(key)  # trains it
```

Tell the two apart by the presence of `model_id`.

</details>

<details><summary>How do I continue training a model?</summary>

Call `Model.train` with the existing model's key and say how much more you want.
`epochs` is *additional* training.

```python
child = Model().train({"model_id": "DLC_abc123"}, epochs=50)

# Or fine-tune a different shuffle from the same weights:
child = Model().train({"model_id": "DLC_abc123"}, shuffle=2)
```

A bare `Model().train({"model_id": ...})` with neither `epochs` nor an override
returns the existing model unchanged.

Continuation needs `training_mode='resumable'`, i.e. a PyTorch `snapshot-*.pt`.
A TensorFlow project imports as `inference_only` and cannot be continued.

</details>

<details><summary>When I continue model training, how is that recorded?</summary>

Continuation never overwrites the parent. It derives a **new** `ModelSelection`
with `parent_id` set, which produces a new `Model` row with its own `model_id`
and `snapshot_path`.

```python
# the lineage link lives on ModelSelection
ModelSelection & {"parent_id": "DLC_abc123"}  # children of this model

# each row keeps its own weights
(Model & {"model_id": "DLC_child1"}).fetch1("snapshot_path", "parent_id")
```

The per-model metadata NWB file records `parent_id` alongside `shuffle`,
`trainingsetindex`, `iteration`, `trainFraction`, `snapshot` and `trained_date`.

</details>

<details><summary>How do I run inference from a specific training iteration?</summary>

Set it on **`PoseEstimParams`**, the inference parameter table. This is the only
place inference reads these from.

```python
params_key = PoseEstimParams.insert_params(
    {"shuffle": 2, "trainingsetindex": 0, "snapshot_index": -1},
    params_id="shuffle2_last",
)
estim_key = PoseEstimSelection().insert_estimation_task(
    {
        "model_id": "DLC_abc123",
        "vid_group_id": "vg_...",
        "pose_estim_params_id": params_key["pose_estim_params_id"],
    },
    task_mode="trigger",
)
PoseEstim.populate(estim_key)
```

`snapshot_index` indexes the project's snapshots; `-1` is the last one, which is
DLC's own default.

Mind the two spellings: inference takes `snapshot_index`, while the project
`config.yaml` and V1's parameters use `snapshotindex`.

</details>

<details><summary>My project holds several shuffles. Which one does inference use?</summary>

**Shuffle 1, training set 0, last snapshot**, unless you say otherwise in
`PoseEstimParams`. The shipped `default` parameter set is empty, so DLC's own
defaults apply.

Importing does not pin a training case. The `Model` row stores the shared
`config.yaml` path, and `training_mode` reports `resumable` when *any* snapshot
exists anywhere under the project.

```python
# distinguishes the models at import, for identity and evaluation
Model().load(cfg, extra_params={"shuffle": 2, "trainingsetindex": 0})
```

!!! warning

    `extra_params` reaches the parameter hash, evaluation and training history — but
    **not** inference. A model imported and evaluated as shuffle 2 still infers with
    shuffle 1's weights unless `PoseEstimParams` names it. Nothing warns.

</details>

<details><summary>How do I see a model's evaluation metrics or training curve?</summary>

Both resolve the folder from the model's stored `shuffle` and
`trainingsetindex`, so they report on the training case `extra_params` named at
import.

```python
Model().evaluate({"model_id": "DLC_abc123"})  # stored shuffle
Model().evaluate({"model_id": "DLC_abc123"}, Shuffles=[2])  # override

Model().get_training_history({"model_id": "DLC_abc123"})
Model().plot_training_history({"model_id": "DLC_abc123"})
```

The training curve is read from whatever `learning_stats.csv`, `log.csv` or
`*training*.csv` that shuffle's `train/` folder holds; an individual file cannot
be named. Evaluation reads the most recent CSV in the matching evaluation
folder.

Empty results usually mean DLC evaluation was never run, or training was too
short to log.

</details>

<details><summary>How do I import a model I trained under V1?</summary>

`import_from_v1` looks up the V1 `project_path` and forwards the fields that
separate one V1 model from another — a project's `config.yaml` is shared by
every model trained from it.

```python
Model().import_from_v1({"dlc_model_name": "my_v1_model"})
```

`shuffle`, `trainingsetindex` and `snapshotindex` are passed through as
`extra_params` so they reach V2's parameter hash rather than being lost to the
shared config.

</details>

<details><summary>My import failed because the training videos are not registered. What now?</summary>

Each training video is matched to the session it was recorded in, so that
session's NWB file has to be in Spyglass first — inserting it creates the
`Session` entry and the `VideoFile` rows matching looks for. Note that task
*epochs* must have ingested too, not just the NWB file: a file with no task
metadata registers no videos.

```python
# 1. the videos are Spyglass recordings: insert the session, then retry
# 2. name them yourself
Model().load(
    cfg,
    vid_file_matches={
        "/path/in/config.avi": {
            "nwb_file_name": "sess_.nwb",
            "epoch": 1,
            "video_file_num": 0,
        }
    },
)
# 3. they are not Spyglass recordings at all
Model().load(cfg, external_videos=True)
```

Option 3 keeps the group as provenance only; it cannot be used for inference.

</details>

<details><summary>How do I choose which GPU runs inference?</summary>

The device is a runtime argument, not a stored parameter (see *Intentional
Differences* §6), so it is passed to `populate` and never hashed.

```python
PoseEstim.populate(estim_key, device="cuda:3")  # explicit
PoseEstim.populate(estim_key, device="cuda")  # least-loaded visible GPU
```

A bare `"cuda"` is resolved to the least-loaded device rather than PyTorch's
`cuda:0`, and a device without enough free memory fails immediately instead of
running out of memory part-way through.

</details>

<details><summary>How do I find a model I can reuse instead of training a new one?</summary>

```python
Model.with_skeleton("skel_abc")  # same skeleton
Model.for_subject("subject_01")  # trained on this animal
Model.reusable_for(skeleton_id="skel_abc", subjects=["subject_01"])
```

A declaration that would add a redundant model raises and lists the reusable
ones. Imports are exempt by default (`allow_redundant_model=True`), since
importing trained weights costs no training; pass `False` to apply the guard
anyway.

Models imported with `external_videos=True` never surface in subject-based
discovery — their animals are unknown.

</details>
