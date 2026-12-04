# ArtInsight Iconography Model

Given a single painting image, this model identifies the **style**, the **religious / mythological /
historical subject**, and the **objects that hint at that subject**, then surfaces the explanation
directly from a dictionary that has been manually verified in advance.

---

## Runtime environment

- Python 3.10 or later
- GPU recommended (also works on CPU, just slower). The inference models (SigLIP base, YOLO11m,
  ConvNeXt-tiny style model, a small MLP classifier) are all lightweight and only run a single forward
  pass per image, so a free Colab T4 is more than enough.
- Retraining is not supported — this repo only reproduces **inference and evaluation** with the
  already-trained weights.

---

## Quick start (Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cac66/CV_iconography_model/blob/main/demo.ipynb)

1. Click the badge above to open `demo.ipynb` in Colab.
2. In the top menu, go to **Runtime → Change runtime type → GPU**.
3. Run the cells **in order, from top to bottom**.
   - 1–3: clone the repo (code + weights, Git LFS) + install libraries + load the pipeline.
   - 4: upload an image to see the bbox + style/subject top-3/object descriptions right in the cell output.
   - 5: reproduce mAP/top-k/abstention metrics on the public evaluation data.

---

## Install & run manually (without `demo.ipynb`, from a terminal)

```bash
git clone https://github.com/cac66/CV_iconography_model.git
cd CV_iconography_model
git lfs install && git lfs pull      # actually download the model weights (.pt/.pth)
pip install -r requirements.txt

export CV_ART_DATA_ROOT="$(pwd)/iconography_model/data"

# Run the full pipeline on a single image (image -> style/subject/objects + a visualization PNG)
python iconography_model/src/pipeline.py --image path/to/example.jpg
```

The weights are already included in the repo (via Git LFS), so `git lfs pull` is all you need before
inference works.

---

## Data / pretrained model setup

### Model weights (Git LFS — already included in the repo)
- `iconography_model/runs/detector/weights/best.pt` — YOLO11m detector
- `iconography_model/runs/subject_classifier/best_classifier.pt` — subject classifier
- `style_model/data/best_model_fp32.pth` — style classification model

Run `git lfs pull` once after `git clone` to actually download these weight files (this is already
included in `demo.ipynb`'s first cell). No separate download or retraining is needed.

### Evaluation data (`eval_data.zip` — downloaded separately from the repo's Release)
The full training images are not included in this repo, due to their size (several GB to tens of GB)
and the license terms of each source dataset. Only the minimum data needed to reproduce evaluation and
the demo is published as a **Release**:

```bash
curl -s https://api.github.com/repos/cac66/CV_iconography_model/releases/latest \
  | grep "browser_download_url.*eval_data.zip" | cut -d '"' -f 4 \
  | xargs -n 1 wget -O eval_data.zip
unzip eval_data.zip -d eval_data
```

Contents: **test split only** for T1/T2/T3; E1/E3/E5 in full, since they are evaluation-only sets; E6
manifest only (its images are referenced from E1/E3 — rows sourced from WikiArt have no image and are
skipped automatically during evaluation).

### Source datasets (redistribution is restricted — obtain these yourself if needed)

This repository does **not redistribute** the original images of the datasets below. Each one carries
its own license and usage terms, so if you need to retrain the model or run further experiments, get
the data from the official sources below and follow each dataset's own terms.

| Name | Used for | Source |
|---|---|---|
| DEArt | Detector training (T1) | Zenodo [10.5281/zenodo.6984525](https://zenodo.org/records/6984525) |
| Iconclass AI Test Set | Subject classifier training (T2) | HuggingFace [`biglam/brill_iconclass`](https://huggingface.co/datasets/biglam/brill_iconclass) |
| ArtDL | Subject classifier training (T3) | Zenodo [10.5281/zenodo.6473001](https://zenodo.org/records/6473001) |
| IconArt | Evaluation (E1) | Zenodo [10.5281/zenodo.4737063](https://zenodo.org/records/4737063) |
| SemArt | Evaluation (E3, E5) | Aston Data Explorer [eprint 380](https://researchdata.aston.ac.uk/id/eprint/380/) |
| WikiArt | Part of the abstention evaluation (E6) | Same set used to train the style model — images are not redistributed |

---

## Project structure

```
├── demo.ipynb                     # Colab demo notebook (run inference + reproduce evaluation)
│
├── style_model/                   # Style classification model (ConvNeXt-tiny multistage, frozen)
│   ├── data/                      # best_model_fp32.pth (Git LFS), meta.json, temperature.json
│   └── style_infer.py             # Inference script/module (StyleModel class)
│
└── iconography_model/
    ├── dataset/
    │   ├── ArtInsight_iconography_dictionary_EN.xlsx  # Iconography/Subject dictionary
    │   └── mappings/                                   # C2-C3 mapping tables
    ├── data/T1_deart/deart_classes.json   # Detector 70-class name order (minimal file needed for inference)
    ├── runs/                 # Trained weights (Git LFS)
    └── src/
        ├── config.py                        # Shared paths / threshold settings
        ├── dictionary.py                     # Dictionary/mapping lookups (exact match only)
        ├── pipeline.py                       # style + detector + classifier + dictionary -> final output
        ├── detector/
        │   ├── train_yolo.py                 # Fine-tune YOLO11m on DEArt's 70 classes
        │   ├── infer_yolo.py                 # Inference + bbox visualization
        │   ├── precompute_object_scores.py   # Precompute the object max-score vector for the subject classifier
        │   └── grounding_dino.py             # Auxiliary zero-shot detector
        ├── subject_classifier/
        │   ├── embed.py                       # Extract SigLIP (frozen) embeddings
        │   ├── model.py                        # MLP head
        │   ├── dataset.py                      # Dataset with masked-loss support
        │   └── infer.py                        # Inference + top-3 visualization
        └── eval/
            ├── evaluate.py                     # Detector mAP / subject classifier mAP & top-k / abstention evaluation
            ├── compare_runs.py                 # Compare two evaluation result JSON files
            ├── run_pipeline_on_manifest.py      # Run the pipeline over a manifest, save per-image results to CSV
            └── tune_tau_subject.py              # Re-sweep the abstain threshold
```

---

## Example input / output

Input: one devotional painting image.

Output (`demo.ipynb`'s demo cell — bbox image on the left, text panel on the right):

```
### Style
Baroque (0.82)

### Subject
virgin_mary (0.71)
Mother of Christ; often in a blue mantle, sometimes crowned as Queen of Heaven

Top-3:
- virgin_mary: 0.71
- madonna_child: 0.44
- john_baptist: 0.12

### Objects
1. halo
  a halo is a strong clue symbol for holiness or sainthood
2. lily
  symbolizes purity, and often appears alongside the Virgin Mary
- angel (no description)
```

The detected objects (halo, lily, angel, etc.) are drawn as bounding boxes on the original image on the
left. If subject confidence is low, the model honestly answers `No iconographic subject identified`.

<!-- TODO: attach a screenshot of an actual run -->

---

## Reproducing the evaluation

`iconography_model/src/eval/evaluate.py` computes the following:

| Target | Metric | Data |
|---|---|---|
| Detector | mAP@0.5, mAP@0.5:0.95, per-class AP | T1 (DEArt) test |
| Subject classifier | mAP, top-1/top-3 accuracy | T2 (Iconclass) test, T3 (ArtDL) test, E5 (SemArt title matching) |
| Abstention | STYLE_ONLY precision/recall | E6 |

After unzipping the `eval_data.zip` from "Data / pretrained model setup" above, merge each dataset's
`embeddings/` and `object_scores/` folders into shared folders, set the environment variables, and run:

```bash
mkdir -p eval_data/_embed_all eval_data/_obj_all
cp eval_data/*/embeddings/*.npy eval_data/_embed_all/
cp eval_data/*/object_scores/*.npy eval_data/_obj_all/

export CV_ART_DATA_ROOT="$(pwd)/eval_data"
export CV_ART_EMBED_DIR="$(pwd)/eval_data/_embed_all"
export CV_ART_OBJ_DIR="$(pwd)/eval_data/_obj_all"
python iconography_model/src/eval/evaluate.py
```

Results are saved to `iconography_model/runs/eval/eval_<tag>_<timestamp>.json`. To compare two runs:

```bash
python iconography_model/src/eval/compare_runs.py --before <before>.json --after <after>.json
```
