# Reidentification of Parcels

Bachelor project on re-identifying parcels in a CEP bulk flow. A Zivid 2D+3D camera records
parcels on a conveyor. The **parcel cataloguer** measures each parcel (dimensions, volume, colour,
labels, barcodes and label placement) and decides whether it is a new package or one it has
seen before.

This page explains how to run it. How detection and matching work is described in
[PIPELINE_README.md](zivid_detection/PIPELINE_README.md). Every `python ?` command below is checked
by `zivid_detection/unit_test/test_readme_commands.py`, so the tests fail if a command no longer
matches the scripts.

## Repository layout

| Folder | Contents |
| --- | --- |
| [zivid_detection](zivid_detection/) | The cataloguer (`parcel_catalog.py`), frame analysis (`parcel_pipeline.py`), configs, datasets and tests. |
| [features](features/) | The report's preprocessing and feature implementations, used by `zivid_detection`. |
| [model_training](model_training/README.md) | YOLO OBB training and the published weights used by the optional YOLO detectors. |
| [zxing_decode](zxing_decode/README.md) | Standalone evaluation of saved YOLO barcode boxes with ZXing and the Zivid API. |
| `data/` | Local only and ignored by Git: recordings, empty-belt captures, features and results. |

## Setup (Windows PowerShell)

Requires Python 3.13, the native Zivid SDK 2.19 and a Zivid license with barcode detection
(see [SDK and license setup](zivid_detection/docs/barcode_api.md)). No license or dataset is
included in Git. Create the environment once in the repository root, then run everything from
`zivid_detection`:

```
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r zivid_detection\requirements-dev.txt
.venv\Scripts\Activate.ps1
cd zivid_detection
```

Datasets are expected under the ignored `../data/zivid/` folder.

## 1. Run the cataloguer on the test datasets

The datasets (folder, belt speed, empty belt, conveyor transform, comparison and tracking
settings) are listed in [datasets.json](zivid_detection/datasets.json). Use `--help` with
`parcel_catalog.py` for all options.

```
python parcel_catalog.py --list-datasets
python parcel_catalog.py --dataset SpeedTest-01ms
python parcel_catalog.py --dataset Standstill SpeedTest-01ms Overlap
python parcel_catalog.py --all
```

- Results go to `../data/zivid/results/Results-Catalog/<dataset>/` (or the dataset's own
  `results_root`). That folder is **deleted and rebuilt** on every run, so a re-run never mixes
  with an earlier one. Other datasets' folders are left alone.
- Datasets run one after another. A failing one is reported in the summary and the rest still run.
- `--dataset` takes the manifest name or the folder name (`Test-Captures-Overlap`).
- A dataset with `"speed_mm_s": null` is listed as `UNKNOWN` and reported as failed instead of analysed.

For large datasets (FastSpeed, LabelsDown, Overlap), use the faster options:

```
python parcel_catalog.py --dataset FastSpeed --workers 2 --image-every 10 --no-comparisons
python parcel_catalog.py --all --workers 2 --image-every 10 --no-comparisons --timings
```

| Option | Effect |
|---|---|
| `--workers N` | Analyse frames in N processes (default 1). Start with 2; more needs more memory. Output is identical. |
| `--image-every N` | Save the annotated `*_features.jpg` only for frame 1 and every Nth frame. All frames are still analysed. |
| `--no-comparisons` | Skip `comparisons.csv` (millions of rows on FastSpeed). |
| `--timings` | Add per-stage timing statistics to `run_info.json`. |
| `--threshold X` | Override the catalog match threshold. |
| `--max-age S` | Forget packages not seen for S seconds. |
| `--manifest FILE` | Use another dataset list than `datasets.json`. |

**Output per dataset:** `parcel_catalog.json`, `catalog_overview.jpg` (or `_01`, `_02`, ? pages),
`features.jsonl`, annotated `*_features.jpg`, `run_info.json` and, unless skipped, `comparisons.csv`.

### Test 12: Live-Flow with passage tracking

`Live-Flow` is the primary final-system recording (200 mm/s, default `Test-Captures-EmptyConveyor-RGB`
empty belt). With the YOLO packages from section 4.1 installed:

```
python parcel_catalog.py --dataset Live-Flow --parcel-detector yolo --label-detector yolo --barcode-detector hybrid --timings
```

Live-Flow uses the Test 12 thresholds and the calibrated tracker in `datasets.json`. The tracker
follows measured conveyor-plane centres, and its minimum lap time replaces the fixed timestamp gate.
The whole ordered replay is tracked before IDs are assigned. Each completed passage is compared using
its median physical and label measurements against all earlier passages, and the best passage score
counts. Overlapping passages can never share an ID. Results go to
`../data/zivid/results/Test12-Tracking/Live-Flow/`.

### Label Up Test 2 (FastSpeed-MainDataV2)

This replays matching and passage tracking from saved features, on a CPU, without the camera, raw
captures or YOLO weights. The input is the original
`Results-Catalog/FastSpeed-MainDataV2/features.jsonl` (707 frame records in their saved order, SHA-256
`7ca921dafc748c82e205fd000847deb9615804d37805e685c0712ac5f8c119f0`; line-ending changes alter the hash).
The project team shares it separately. Place it at `data/zivid/features/FastSpeed-MainDataV2/features.jsonl`
and replay it into a fresh output folder:

```
python parcel_catalog.py --features ..\data\zivid\features\FastSpeed-MainDataV2\features.jsonl --preset FastSpeed-MainDataV2 --output-dir ..\data\zivid\results\Label-Up-Test2-Replay --no-comparisons
```

- `LABEL_UP_TRACKING` in `parcel_catalog.py` holds the tracking settings; this replay does not read
  `datasets.json`. Without `--preset`, Label Up is recognised from the first capture path
  (`Test-Captures-FastSpeed-MainDataV2`) or, for bare capture names, from the
  `FastSpeed-MainDataV2` feature folder. Other recordings never inherit this calibration.
- Tracking uses the centre of each `image_bbox_px`, 0.46734 mm/px and the frame number in each
  `<recording>_<number>.zdf` name. Timestamps and minimum lap times do not gate matches. The 90 mm radius
  and 4 s gap limit apply within a recording, and a new recording clears the tracks but keeps the catalog.
- `CompareConfig()` defaults are the Test 2 settings: match threshold 0.89, physical gate 0.30,
  weights 1, 1, 0.025 for the dimensions, 0.10 for volume and 1 for colour.
- The original first-observation matcher (revision `2a8792b`) produced 99 catalog IDs and 288 tracked
  passages from 2,964 observations. These numbers are consistency checks, not ground truth; the current
  completed-passage matcher can assign different IDs from the same input.

## 2. Add a new dataset

1. Record the frames and **an empty belt with the same camera placement** (required; nothing on the
   belt) as `.zdf` files under `../data/zivid/raw/`.
2. Add the dataset to [datasets.json](zivid_detection/datasets.json), for example
   `"MyData": {"input": "..\\data\\zivid\\raw\\Test-Captures-MyData", "speed_mm_s": 200, "empty_conveyor": "..\\data\\zivid\\raw\\Test-Captures-MyData-EmptyConveyor"}`.
   Without `empty_conveyor` / `conveyor_transform` the defaults (the V2 placement) are used.
3. `python parcel_catalog.py --list-datasets` must not show `EMPTY BELT MISSING`; then run it with `--dataset MyData`.

If the camera was moved after the empty belt was recorded, frames stop with *"The empty-belt capture
does not match this camera placement"*: record a new empty belt.

## 3. Any folder, without datasets.json

```
python parcel_catalog.py --input ..\data\zivid\raw\Test-Captures-Overlap --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB --output-dir ..\data\zivid\results\Results-Overlap
python parcel_catalog.py --features ..\data\zivid\results\Results-Overlap\features.jsonl --output-dir ..\data\zivid\results\Results-Overlap --reset
```

- `--input` needs `--empty-conveyor` (a `.zdf` or a folder; the newest `.zdf` is used).
- `--input` applies no moving-belt colour correction; use a dataset (section 1) or
  `parcel_pipeline.py --speed` (section 4) for that.
- `--features` re-matches an existing analysis without re-reading the frames (fast for tuning `--threshold`).
- Without `--reset`, an existing `--catalog` (default `parcel_catalog.json` in `--output-dir`) is extended.

## 4. Frame analysis only (`parcel_pipeline.py`)

```
python parcel_pipeline.py --input ..\data\zivid\raw\Test-Captures-SpeedTest-01ms --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB --output-dir ..\data\zivid\results\Results-Pipeline --speed 100 --conveyor-transform configs\ConveyorTransformV2.yml
python parcel_pipeline.py --input ..\data\zivid\raw\Test-Captures-SpeedTest-Standstill --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB --output-dir ..\data\zivid\results\Results-Debug --debug
```

Writes `features.jsonl` and annotated images (default folder `../data/zivid/results/Results`). Useful
options: `--debug` (every Zivid barcode result plus `*_candidates.jpg/.json`), `--workers N`,
`--image-every N`, `--no-images`, `--timings FILE.json`, `--catalog FILE.json` (match into a catalog as
frames are analysed).

To look at labels and barcodes only, with debug images:

```
python label_features.py ..\data\zivid\raw\Test-Captures-SpeedTest-Standstill --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB --debug-dir ..\data\zivid\results\label-debug
```

### 4.1 YOLO model instead of (or with) the Zivid API and 3D stages

The trained YOLOv8-OBB model `../model_training/models/batch16-best.pt` finds **barcode, label and
parcel** boxes in the 2D image. It does not decode barcodes. Install the optional packages once (CUDA 12.8
build of torch; Ultralytics without its dependencies so it does not replace `opencv-contrib-python`):

```
python -m pip install -r requirements-yolo.txt
python -m pip install --no-deps ultralytics==8.4.115
```

```
python parcel_pipeline.py --input ..\data\zivid\raw\Test-Captures-SpeedTest-Standstill --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB --output-dir ..\data\zivid\results\Results-YOLO --parcel-detector yolo --label-detector yolo --barcode-detector yolo-guided
python parcel_catalog.py --dataset Standstill --barcode-detector yolo-guided
```

| Option (`parcel_pipeline.py` and `parcel_catalog.py`) | Effect |
|---|---|
| `--parcel-detector 3d\|yolo` | `3d` (default): parcels from the height map. `yolo`: one parcel per YOLO parcel box, still measured in 3D. |
| `--label-detector heuristic\|yolo` | `heuristic` (default): label edges / paper growth / text blocks. `yolo`: YOLO label boxes; codes join the box they lie in. |
| `--barcode-detector api\|yolo\|yolo-guided\|hybrid` | `api` (default): Zivid barcode API. `yolo`: YOLO boxes only (not decoded). `yolo-guided`: the API decodes only inside YOLO barcode boxes. `hybrid`: all full-frame Zivid decodes plus deduplicated YOLO-only boxes. |
| `--yolo-weights FILE` | Other weights (default `../model_training/models/batch16-best.pt`). |
| `--yolo-confidence X`, `--yolo-guided-confidence X` | Box thresholds (default 0.30; barcode boxes for `yolo-guided` and `hybrid` 0.2). |
| `--yolo-iou X`, `--yolo-imgsz N`, `--yolo-device cpu\|0` | NMS IoU (0.5), inference size (1280), device (CUDA if available). |

With a YOLO option, each `features.jsonl` record gets a `detectors` entry (methods, weights SHA-256,
thresholds, inference time) and barcodes/labels get `yolo_confidence` / `guided_status`.

## 5. Tests

From `zivid_detection`:

```
..\.venv\Scripts\python.exe -m pytest unit_test -q
```

Some tests need local data or optional packages and fail without them: the end-to-end test needs a real
capture in `../data/zivid/fixtures/Standstill-Capture-Baseline`, and YOLO commands need the section 4.1
packages. Licensed real-capture checks are skipped when no recordings or license are installed.

## Data policy

Datasets, recordings, annotations, generated results, report exports, license files and secrets are never
committed; keep them under the ignored `data/` folder and share them separately. The published YOLO weights
in `model_training/models/` are the exception. Notebooks are committed without saved outputs. Before pushing,
check the staged files:

```powershell
python model_training\scripts\check_repository.py
git diff --cached --stat
```
