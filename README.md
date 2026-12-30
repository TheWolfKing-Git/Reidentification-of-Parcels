# Reidentification of Parcels

Bachelor project on re-identifying parcels in a CEP bulk flow. A Zivid 2D+3D camera records
parcels on a conveyor. The **parcel cataloguer** measures each parcel (dimensions, volume, colour,
labels, barcodes and label placement) and decides whether it is a new package or one it has
seen before.

This page explains how to run it. How detection and matching work is described in
[PIPELINE_README.md](zivid_detection/PIPELINE_README.md).

## Repository layout

| Folder | Contents |
| --- | --- |
| [zivid_detection](zivid_detection/) | The cataloguer (`parcel_catalog.py`), frame analysis (`parcel_pipeline.py`), configs and datasets. |
| [features](features/) | The report's preprocessing and feature implementations, used by `zivid_detection`. |
| [model_training/models](model_training/models/) | The trained YOLOv8-OBB weights `batch16-best.pt`, used only by the optional YOLO detectors (section 4.1). |
| `data/` | Local only and ignored by Git: recordings, empty-belt captures, features and results. |

## Setup (Windows PowerShell)

Requires Python 3.13, the native Zivid SDK 2.19 and a Zivid license with barcode detection
(see [SDK and license setup](zivid_detection/docs/barcode_api.md)). No license or dataset is
included in Git. Create the environment once in the repository root, then run everything from
`zivid_detection`:

```
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r zivid_detection\requirements.txt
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
| `--manifest FILE` | Use another dataset list than `datasets.json`. |

**Output per dataset:** `parcel_catalog.json`, `catalog_overview.jpg` (or `_01`, `_02`, … pages),
`features.jsonl`, annotated `*_features.jpg`, `run_info.json` and, unless skipped, `comparisons.csv`.