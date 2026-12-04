import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # 기본 GPU 3번 고정. 반드시 import torch보다 먼저 실행해야 한다.

"""CLIP zero-shot "통일 baseline" — 재학습 없이 72-subject + 20-style을 텍스트 프롬프트로
분류해서, 우리 모델과 같은 지표(T2/T3/E5의 mAP/top1/top3, E6의 abstention precision/recall)로
비교한다. ArtDL/SemArt 등 선행 연구 모델 재현은 의존성/하드웨어 리스크가 커서(2026-12 검토)
보류하고, 이 CLIP zero-shot 하나로 baseline 비교를 통일한다.

출력 JSON은 evaluate.py와 같은 키 구조({"tag", "detector": None, "subject_classifier": {...},
"abstention": {...}})라 compare_runs.py를 그대로 쓸 수 있다.

T2/T3/E5는 rank 기반 지표(mAP/top1/top3)라 임계값이 필요 없어 그대로 공정 비교가 된다.
E6(abstention)만 "최대 유사도가 얼마 밑이면 기권"이라는 임계값(tau_clip)이 필요한데, 우리 모델의
tau_subject(0.45)를 그대로 재사용하면 안 된다 — sigmoid 출력과 CLIP cosine similarity는 스케일이
다르다. 그래서 tune_tau_subject.py와 같은 방식으로 T2_iconclass val(진짜 negative가 있는 유일한
split)에서 abstain-F1을 grid search해 tau_clip을 직접 보정한다.

실행: python3 eval/clip_zeroshot_baseline.py --tag clip_zeroshot
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score
from tqdm.auto import tqdm
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

from config import DATA_ROOT, DEVICE, MAPPINGS_DIR, RUNS_DIR, STYLE_MODEL_DATA_DIR
from dictionary import get_dictionary

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
OUT_DIR = RUNS_DIR / "eval"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve_manifest(*candidates):
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


class ClipZeroShot:
    def __init__(self, subject_ids, style_classes, model_id=CLIP_MODEL_ID):
        log(f"CLIP 로딩 중: {model_id}")
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to(DEVICE).eval()
        self.subject_ids = list(subject_ids)
        self.subject_index = {s: i for i, s in enumerate(self.subject_ids)}
        self.style_classes = list(style_classes)

        dictionary = get_dictionary()
        subject_prompts = [f"a painting of {sid.replace('_', ' ')}" for sid in self.subject_ids]
        style_prompts = [f"a painting in the {s.lower()} style" for s in self.style_classes]
        del dictionary  # 지금은 subject_id를 그대로 쓰지만, 추후 Description 기반 프롬프트로 바꿀 여지를 남겨둠

        self.subject_text_emb = self._embed_text(subject_prompts)  # (72, d), L2 정규화됨
        self.style_text_emb = self._embed_text(style_prompts)      # (20, d)

    @torch.no_grad()
    def _embed_text(self, prompts):
        # get_text_features()에 기대지 않는다 — embed.py(SigLIP)에서와 같은 이유로, 이 transformers
        # 버전에서는 편의 메서드가 pooling/projection 안 된 raw output을 돌려줘서 사고가 났다(똑같은
        # BaseModelOutputWithPooling이 그대로 반환됨). text_model의 pooler_output을 직접 꺼내
        # text_projection을 명시적으로 적용한다(CLIPModel.get_text_features 내부 구현과 동일한 과정).
        inputs = self.processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        pooled = self.model.text_model(**inputs).pooler_output
        feat = self.model.text_projection(pooled)
        return feat / feat.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def _embed_image(self, image: Image.Image):
        inputs = self.processor(images=image.convert("RGB"), return_tensors="pt").to(DEVICE)
        pooled = self.model.vision_model(pixel_values=inputs["pixel_values"]).pooler_output
        feat = self.model.visual_projection(pooled)
        return feat / feat.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def predict(self, image: Image.Image):
        """반환: subject_probs(72,) + style_top1/prob. 유사도([-1,1])를 [0,1]로 선형 변환해
        evaluate.py의 sigmoid 확률과 같은 범위로 맞춘다(의미는 다르지만 rank 지표엔 영향 없음)."""
        img_emb = self._embed_image(image)
        subject_sims = (img_emb @ self.subject_text_emb.T)[0].cpu().numpy()
        style_sims = (img_emb @ self.style_text_emb.T)[0].cpu().numpy()
        subject_probs = (subject_sims + 1.0) / 2.0
        style_probs = (style_sims + 1.0) / 2.0
        s_order = np.argsort(-style_probs)
        return dict(
            subject_probs=subject_probs,
            style_top1=self.style_classes[s_order[0]],
            style_top1_prob=float(style_probs[s_order[0]]),
        )


def load_image(path: Path):
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


def evaluate_subject_split(clip, name, manifest_csv, data_root, artdl_mask=None):
    """T2/T3/E5처럼 path+subject_ids(;구분) 컬럼이 있는 manifest에 CLIP zero-shot을 돌려
    evaluate.py의 evaluate_subject_classifier()와 같은 mAP/top1/top3를 낸다."""
    if not Path(manifest_csv).exists():
        log(f"{name}: {manifest_csv} 없음 — 건너뜀")
        return None
    df = pd.read_csv(manifest_csv)

    probs_list, targets_list, masks_list = [], [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"{name} (CLIP zero-shot)"):
        img_path = data_root / row["path"] if isinstance(row.get("path"), str) else None
        image = load_image(img_path) if img_path is not None else None
        if image is None:
            continue
        pred = clip.predict(image)
        probs_list.append(pred["subject_probs"])

        y = np.zeros(len(clip.subject_ids), dtype=np.float32)
        cell = row.get("subject_ids", "")
        if isinstance(cell, str) and cell:
            for s in cell.split(";"):
                s = s.strip()
                if s in clip.subject_index:
                    y[clip.subject_index[s]] = 1.0
        targets_list.append(y)

        if row.get("label_mask") == "artdl10" and artdl_mask is not None:
            masks_list.append(artdl_mask)
        else:
            masks_list.append(np.ones(len(clip.subject_ids), dtype=np.float32))

    if not probs_list:
        log(f"{name}: 평가할 이미지 0개 — 건너뜀")
        return None

    probs = np.stack(probs_list)
    targets = np.stack(targets_list)
    masks = np.stack(masks_list)

    aps = []
    for c in range(probs.shape[1]):
        valid = masks[:, c] > 0.5
        if valid.sum() == 0 or targets[valid, c].sum() == 0:
            continue
        aps.append(average_precision_score(targets[valid, c], probs[valid, c]))
    mAP = float(np.mean(aps)) if aps else None

    top1_hits = top3_hits = n_scored = 0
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
        name=name, n_total=len(df), n_scored_topk=n_scored, n_subjects_scored=len(aps), mAP=mAP,
        top1_acc=(top1_hits / n_scored if n_scored else None),
        top3_acc=(top3_hits / n_scored if n_scored else None),
    )
    log(f"{name}: n={len(df)} mAP={mAP} top1={result['top1_acc']} top3={result['top3_acc']}")
    return result


def calibrate_tau_clip(clip, grid=np.arange(0.30, 0.81, 0.02)):
    """tune_tau_subject.py와 같은 방식: T2_iconclass val(진짜 negative 포함하는 유일한 split)에서
    '최대 유사도 < tau → 기권'의 abstain-F1을 직접 sweep해 tau_clip을 고른다. 우리 모델의
    tau_subject(0.45, sigmoid 기준)를 그대로 쓰면 안 되므로(스케일이 다름) 반드시 CLIP 자체
    스케일로 다시 보정해야 한다."""
    manifest = resolve_manifest(
        DATA_ROOT / "T2_iconclass" / "manifest_val.csv",
        DATA_ROOT / "T2_iconclass_val" / "manifest.csv",
    )
    if not manifest.exists():
        log(f"tau_clip 보정용 {manifest} 없음 — 기본값 0.5 사용")
        return 0.5

    df = pd.read_csv(manifest)
    max_probs, true_negative = [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="tau_clip 보정 (T2 val)"):
        img_path = DATA_ROOT / row["path"] if isinstance(row.get("path"), str) else None
        image = load_image(img_path) if img_path is not None else None
        if image is None:
            continue
        pred = clip.predict(image)
        max_probs.append(float(pred["subject_probs"].max()))
        cell = row.get("subject_ids", "")
        true_negative.append(not (isinstance(cell, str) and cell.strip()))

    max_probs = np.array(max_probs)
    true_negative = np.array(true_negative, dtype=np.float32)

    best_tau, best_f1 = 0.5, -1.0
    for tau in grid:
        pred_abstain = (max_probs < tau).astype(np.float32)
        f1 = f1_score(true_negative, pred_abstain, zero_division=0)
        if f1 > best_f1:
            best_f1, best_tau = f1, float(tau)
    log(f"tau_clip 보정 완료: tau={best_tau:.2f} (val abstain-F1={best_f1:.4f}, n={len(max_probs)})")
    return best_tau


def evaluate_abstention(clip, tau_clip):
    manifest = DATA_ROOT / "E6_abstention" / "manifest.csv"
    if not manifest.exists():
        log(f"E6_abstention/manifest.csv 없음 — 건너뜀")
        return None
    df = pd.read_csv(manifest)
    if "eval_tag" not in df.columns:
        log("E6_abstention/manifest.csv에 eval_tag 컬럼 없음 — 건너뜀")
        return None

    tp = fp = fn = tn = 0
    n_skipped = 0
    for _, row in tqdm(df.iterrows(), total=len(df), desc="E6 abstention (CLIP zero-shot)"):
        img_path = DATA_ROOT / row["path"] if isinstance(row.get("path"), str) else None
        image = load_image(img_path) if img_path is not None else None
        if image is None:
            n_skipped += 1
            continue
        pred = clip.predict(image)
        predicted_abstain = bool(pred["subject_probs"].max() < tau_clip)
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
    result = dict(n_total=len(df), n_scored=n_scored, n_skipped=n_skipped, tau_clip=tau_clip,
                  tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall)
    log(f"Abstention(CLIP): n_scored={n_scored} tau_clip={tau_clip:.2f} precision={precision} recall={recall}")
    return result


def main():
    ap = argparse.ArgumentParser(description="CLIP zero-shot 통일 baseline 평가")
    ap.add_argument("--tag", default="clip_zeroshot")
    args = ap.parse_args()

    subject_ids = json.loads((MAPPINGS_DIR / "subject_ids_72.json").read_text(encoding="utf-8"))
    artdl_subject_ids = json.loads((MAPPINGS_DIR / "artdl_subject_ids_10.json").read_text(encoding="utf-8"))
    style_meta = json.loads((STYLE_MODEL_DATA_DIR / "meta.json").read_text(encoding="utf-8"))
    style_classes = [style_meta["id_to_style"][str(i)] for i in range(len(style_meta["id_to_style"]))]

    artdl_mask = np.zeros(len(subject_ids), dtype=np.float32)
    subject_index = {s: i for i, s in enumerate(subject_ids)}
    for s in artdl_subject_ids:
        if s in subject_index:
            artdl_mask[subject_index[s]] = 1.0

    clip = ClipZeroShot(subject_ids, style_classes)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%m%d_%H%M%S")
    results = {"run_id": run_id, "tag": args.tag, "subject_classifier": {}, "detector": None, "abstention": None}
    out_path = OUT_DIR / f"eval_{args.tag}_{run_id}.json"

    def save():
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        log(f"결과 저장(중간 포함): {out_path}")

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
        mask = artdl_mask if name == "T3_artdl_test" else None
        results["subject_classifier"][name] = evaluate_subject_split(clip, name, manifest, DATA_ROOT, artdl_mask=mask)
        save()

    tau_clip = calibrate_tau_clip(clip)
    results["abstention"] = evaluate_abstention(clip, tau_clip)
    save()


if __name__ == "__main__":
    main()
