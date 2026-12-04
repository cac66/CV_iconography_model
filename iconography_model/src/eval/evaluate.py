import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # GPU 3번으로 고정함

"""모델 평가.

포함:
  - Detector: mAP@0.5 (T1_deart test split, ultralytics 자체 val)
  - Subject classifier: mAP + top-1/top-3 accuracy (T2_iconclass test, T3_artdl test, E5_semart_title)
  - Abstention: STYLE_ONLY precision/recall (E6_abstention, 실제 이미지가 있는 행만)

E5_semart_title은 embedding/object score가 없으면 이 스크립트가 처음 실행될 때 자동으로 만든다
(이미 있으면 건너뜀).

실행: python3 src/eval/evaluate.py
결과: runs/eval/eval_<태그>_<타임스탬프>.json 에 저장 + 터미널에 요약 출력.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

from config import (
    CLASSIFIER_CKPT, DATA_ROOT, DETECTOR_WEIGHTS, DEVICE, RUNS_DIR,
)
from subject_classifier.dataset import SubjectDataset
from subject_classifier.model import SubjectClassifierMLP

# CV_ART_EMBED_DIR/CV_ART_OBJ_DIR 환경변수로 embeddings/object_scores 폴더 위치를 바꿀 수 있음
EMBED_DIR = Path(os.environ.get("CV_ART_EMBED_DIR", str(Path.home() / "cv_art_data" / "embeddings")))
OBJ_DIR = Path(os.environ.get("CV_ART_OBJ_DIR", str(Path.home() / "cv_art_data" / "object_scores")))
MAPPINGS_DIR = Path(__file__).resolve().parents[2] / "dataset" / "mappings"
STYLE_META = Path(__file__).resolve().parents[2] / "style_model" / "data" / "meta.json"

OUT_DIR = RUNS_DIR / "eval"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================
# Subject classifier: mAP + top-1/top-3 accuracy
# ============================================================
def load_classifier():
    ckpt = torch.load(CLASSIFIER_CKPT, map_location=DEVICE, weights_only=False)
    model = SubjectClassifierMLP(
        num_style_classes=len(ckpt["style_classes"]), num_subjects=len(ckpt["subject_ids"])
    ).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["subject_ids"], ckpt["style_classes"], ckpt["tau_subject"]


def ensure_e5_precomputed():
    manifest = DATA_ROOT / "E5_semart_title" / "manifest.csv"
    if not manifest.exists():
        log("E5_semart_title/manifest.csv가 없어 E5 평가는 건너뜀.")
        return False

    from subject_classifier.embed import precompute as embed_precompute
    from detector.precompute_object_scores import precompute as obj_precompute

    log("E5_semart_title embedding 확인/생성 중 (이미 있으면 바로 넘어감)...")
    embed_precompute(manifest, DATA_ROOT, EMBED_DIR)
    log("E5_semart_title object score 확인/생성 중 (이미 있으면 바로 넘어감)...")
    obj_precompute(manifest, DATA_ROOT, OBJ_DIR, DETECTOR_WEIGHTS,
                    DATA_ROOT / "T1_deart" / "deart_classes.json")
    return True


@torch.no_grad()
def evaluate_subject_classifier(name, manifest_csv, model, subject_ids, style_classes, artdl_subject_ids,
                                 ablate=None):
    if not Path(manifest_csv).exists():
        log(f"{name}: {manifest_csv} 없음 — 건너뜀")
        return None

    ds = SubjectDataset(manifest_csv, EMBED_DIR, OBJ_DIR, subject_ids, style_classes,
                         artdl_subject_ids=artdl_subject_ids, ablate=ablate)
    if len(ds) == 0:
        log(f"{name}: 평가할 행이 0개 — 건너뜀 (embedding/object score 먼저 확인)")
        return None

    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=4)
    all_probs, all_targets, all_masks = [], [], []
    for x, y, m in tqdm(loader, desc=f"{name} 평가"):
        logits = model(x.to(DEVICE))
        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_targets.append(y.numpy())
        all_masks.append(m.numpy())
    probs = np.concatenate(all_probs)
    targets = np.concatenate(all_targets)
    masks = np.concatenate(all_masks)

    # mask=1이고 양성 예시가 있는 subject만 AP 계산에 포함함
    aps = []
    for c in range(probs.shape[1]):
        valid = masks[:, c] > 0.5
        if valid.sum() == 0 or targets[valid, c].sum() == 0:
            continue
        aps.append(average_precision_score(targets[valid, c], probs[valid, c]))
    mAP = float(np.mean(aps)) if aps else None

    # top-1/top-3: multi-label이라 "예측 top-k 안에 정답이 하나라도 있는가"로 계산함
    top1_hits, top3_hits, n_scored = 0, 0, 0
    for i in range(len(targets)):
        true_idx = set(np.where(targets[i] > 0.5)[0])
        if not true_idx:
            continue
        n_scored += 1
        order = np.argsort(-probs[i])
        if order[0] in true_idx:
            top1_hits += 1
        if true_idx & set(order[:3].tolist()):
            top3_hits += 1

    result = dict(
        name=name, n_total=len(ds), n_scored_topk=n_scored, n_subjects_scored=len(aps),
        mAP=mAP,
        top1_acc=(top1_hits / n_scored if n_scored else None),
        top3_acc=(top3_hits / n_scored if n_scored else None),
    )
    log(f"{name}: n={len(ds)} mAP={mAP} top1={result['top1_acc']} top3={result['top3_acc']}")
    return result


# ============================================================
# Detector: mAP@0.5 (T1 test split)
# ============================================================
def evaluate_detector():
    if not DETECTOR_WEIGHTS.exists():
        log("Detector 가중치 없음 — 건너뜀")
        return None

    data_yaml = RUNS_DIR / "deart.yaml"
    deart_root = DATA_ROOT / "T1_deart"
    classes_json = deart_root / "deart_classes.json"
    if not data_yaml.exists():
        if not (deart_root / "manifest.csv").exists() or not classes_json.exists():
            log("T1_deart/manifest.csv 또는 deart_classes.json 없음 — Detector 평가 건너뜀")
            return None
        from detector.train_yolo import build_data_yaml
        data_yaml.parent.mkdir(parents=True, exist_ok=True)
        build_data_yaml(deart_root, classes_json, data_yaml)
        log(f"deart.yaml 생성: {data_yaml}")

    from ultralytics import YOLO
    model = YOLO(str(DETECTOR_WEIGHTS))
    metrics = model.val(data=str(data_yaml), split="test", imgsz=640, device=str(DEVICE))

    result = {
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
    }
    try:
        names = model.names
        per_class_ap50 = {
            names[int(cid)]: float(ap) for cid, ap in zip(metrics.box.ap_class_index, metrics.box.ap50)
        }
        result["per_class_ap50"] = per_class_ap50
    except Exception as e:
        log(f"[안내] per-class AP 추출 실패(무시하고 진행): {e}")

    log(f"Detector (T1 test): mAP@0.5={result['map50']:.4f}  mAP@0.5:0.95={result['map50_95']:.4f}")
    return result


# ============================================================
# Abstention: STYLE_ONLY precision/recall (E6, 실제 이미지가 있는 행만)
# ============================================================
def evaluate_abstention():
    manifest = DATA_ROOT / "E6_abstention" / "manifest.csv"
    if not manifest.exists():
        log("E6_abstention/manifest.csv 없음 — 건너뜀")
        return None

    import pandas as pd
    from pipeline import IconographyPipeline

    df = pd.read_csv(manifest)
    if "eval_tag" not in df.columns:
        log("E6_abstention/manifest.csv에 eval_tag 컬럼이 없음 — 건너뜀")
        return None

    log("파이프라인 로딩 중 (style + detector + subject classifier)...")
    pipeline = IconographyPipeline()

    tp = fp = fn = tn = 0
    n_skipped_missing_image = 0
    n_skipped_error = 0
    for _, row in tqdm(df.iterrows(), total=len(df), desc="E6 abstention 평가"):
        img_path = DATA_ROOT / row["path"] if isinstance(row.get("path"), str) else None
        if img_path is None or not img_path.exists():
            n_skipped_missing_image += 1
            continue
        try:
            image = Image.open(img_path).convert("RGB")
            result = pipeline.run(image)
        except Exception as e:
            log(f"스킵 (추론 실패): {row.get('image_id')} — {e}")
            n_skipped_error += 1
            continue
        predicted_abstain = result["subject"] is None or result["subject"]["abstain"]
        true_abstain = row["eval_tag"] == "STYLE_ONLY"

        if predicted_abstain and true_abstain:
            tp += 1
        elif predicted_abstain and not true_abstain:
            fp += 1
        elif not predicted_abstain and true_abstain:
            fn += 1
        else:
            tn += 1

    n_scored = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    result = dict(
        n_total=len(df), n_scored=n_scored, n_skipped_missing_image=n_skipped_missing_image,
        n_skipped_error=n_skipped_error,
        tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall,
    )
    log(f"Abstention: n_scored={n_scored} (이미지 없어서 건너뜀 {n_skipped_missing_image}, "
        f"에러로 건너뜀 {n_skipped_error}) precision={precision} recall={recall}")
    return result


def main():
    ap = argparse.ArgumentParser(description="모델 평가")
    ap.add_argument("--tag", default=None, help="이 평가 실행에 붙일 태그. 파일명과 결과 JSON의 'tag' 필드에 들어감")
    ap.add_argument("--ablate", choices=["zero_embedding", "zero_objects", "zero_style"], default=None,
                     help="subject classifier 입력의 해당 부분을 0으로 밀고 평가함")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%m%d_%H%M%S")
    tag = args.tag or "untagged"
    if args.ablate:
        tag = f"{tag}_ablate-{args.ablate}"
    results = {"run_id": run_id, "tag": tag, "subject_classifier": {}, "detector": None, "abstention": None}
    out_path = OUT_DIR / f"eval_{tag}_{run_id}.json"

    def save():
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        log(f"결과 저장(중간 포함): {out_path}")

    try:
        log("=== Detector 평가 (T1 test) ===")
        results["detector"] = evaluate_detector()
    except Exception as e:
        log(f"Detector 평가 실패 — 건너뜀: {e}")
    finally:
        save()

    try:
        if CLASSIFIER_CKPT.exists():
            log("=== Subject classifier 평가 ===")
            model, subject_ids, style_classes, tau_subject = load_classifier()
            results["tau_subject"] = tau_subject

            artdl_ids_path = MAPPINGS_DIR / "artdl_subject_ids_10.json"
            artdl_subject_ids = json.loads(artdl_ids_path.read_text(encoding="utf-8")) if artdl_ids_path.exists() else None

            ensure_e5_precomputed()

            def resolve_manifest(*candidates):
                for c in candidates:
                    if c.exists():
                        return c
                return candidates[0]

            for name, manifest in [
                ("T2_iconclass_test", resolve_manifest(
                    DATA_ROOT / "T2_iconclass" / "manifest_test.csv",
                    DATA_ROOT / "T2_iconclass_test" / "manifest.csv",
                )),
                ("T3_artdl_test", resolve_manifest(
                    DATA_ROOT / "T3_artdl" / "manifest_test.csv",
                    DATA_ROOT / "T3_artdl_test" / "manifest.csv",
                )),
                ("E5_semart_title", DATA_ROOT / "E5_semart_title" / "manifest.csv"),
            ]:
                results["subject_classifier"][name] = evaluate_subject_classifier(
                    name, manifest, model, subject_ids, style_classes, artdl_subject_ids, ablate=args.ablate
                )
                save()
        else:
            log(f"Subject classifier 체크포인트 없음: {CLASSIFIER_CKPT} — 건너뜀")
    except Exception as e:
        log(f"Subject classifier 평가 중 실패 — 지금까지 된 것만 저장하고 넘어감: {e}")
    finally:
        save()

    try:
        log("=== Abstention 평가 (E6) ===")
        results["abstention"] = evaluate_abstention()
    except Exception as e:
        log(f"Abstention 평가 실패 — 건너뜀: {e}")
    finally:
        save()


if __name__ == "__main__":
    main()
