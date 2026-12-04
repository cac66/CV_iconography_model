import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # GPU 3번으로 고정함

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from config import (
    CLASSIFIER_CKPT, DEVICE, TAU_STYLE, TAU_SUBJECT_OVERRIDE,
    LOGIT_ADJ_TAU, SUBJECT_PRIORS_JSON,
)
from subject_classifier.embed import SiglipEmbedder
from subject_classifier.model import SubjectClassifierMLP


class SubjectClassifierInfer:
    def __init__(self, ckpt_path=CLASSIFIER_CKPT, tau_style=TAU_STYLE, tau_subject_override=TAU_SUBJECT_OVERRIDE,
                 logit_adj_tau=LOGIT_ADJ_TAU, subject_priors_json=SUBJECT_PRIORS_JSON):
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        self.subject_ids = ckpt["subject_ids"]
        self.style_classes = ckpt["style_classes"]
        self.style_index = {s: i for i, s in enumerate(self.style_classes)}
        # 체크포인트에 저장된 tau_subject 대신 override 값을 씀(재학습 없이 abstain 기준 조정)
        self.tau_subject = ckpt["tau_subject"] if tau_subject_override is None else tau_subject_override
        self.tau_style = tau_style

        # subject 빈도 기반 logit adjustment. subject_priors.json이 없거나 tau=0이면 비활성화됨.
        # 클래스 평균을 뺀 중심화 버전을 써서, 상대적 재랭킹만 하고 전체 확신도 수준은 그대로 둠.
        self.logit_adj_bias = None
        if logit_adj_tau and Path(subject_priors_json).exists():
            priors = json.loads(Path(subject_priors_json).read_text(encoding="utf-8"))
            eps = 1e-6
            log_priors = np.array([np.log(priors.get(s, eps) + eps) for s in self.subject_ids], dtype=np.float32)
            log_priors_centered = log_priors - log_priors.mean()
            self.logit_adj_bias = torch.from_numpy(logit_adj_tau * log_priors_centered).to(DEVICE)

        self.model = SubjectClassifierMLP(
            num_style_classes=len(self.style_classes), num_subjects=len(self.subject_ids)
        ).to(DEVICE)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

        self.embedder = SiglipEmbedder()

    def _style_vector(self, style_top1, style_prob):
        onehot = np.zeros(len(self.style_classes), dtype=np.float32)
        uncertain = 0.0
        if style_prob is None or style_prob < self.tau_style:
            uncertain = 1.0
        elif style_top1 in self.style_index:
            onehot[self.style_index[style_top1]] = float(style_prob)
        else:
            uncertain = 1.0
        return onehot, uncertain

    @torch.no_grad()
    def predict(self, image: Image.Image, style_top1, style_prob, object_score_vector):
        embedding = self.embedder.embed(image)
        style_onehot, uncertain = self._style_vector(style_top1, style_prob)
        x = np.concatenate([
            embedding, style_onehot, [uncertain], np.asarray(object_score_vector, dtype=np.float32)
        ]).astype(np.float32)
        logits = self.model(torch.from_numpy(x).unsqueeze(0).to(DEVICE))[0]
        if self.logit_adj_bias is not None:
            logits = logits - self.logit_adj_bias
        probs = torch.sigmoid(logits).cpu().numpy()

        order = np.argsort(-probs)
        top3 = [(self.subject_ids[i], float(probs[i])) for i in order[:3]]
        abstain = bool(probs[order[0]] < self.tau_subject)
        return {
            "abstain": abstain,
            "top1": {"subject_id": top3[0][0], "score": top3[0][1]},
            "top3": [{"subject_id": s, "score": sc} for s, sc in top3],
            "scores": {self.subject_ids[i]: float(probs[i]) for i in range(len(self.subject_ids))},
        }


def demo(image_path: Path, ckpt_path: Path):
    clf = SubjectClassifierInfer(ckpt_path)
    image = Image.open(image_path)
    object_scores = np.zeros(70, dtype=np.float32)  # detector 미연결 시 0-vector
    result = clf.predict(image, style_top1="High Renaissance", style_prob=0.9, object_score_vector=object_scores)

    print("abstain:", result["abstain"])
    print("top3:", result["top3"])

    names = [r["subject_id"] for r in result["top3"]]
    scores = [r["score"] for r in result["top3"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(image); axes[0].axis("off"); axes[0].set_title(image_path.name)
    axes[1].barh(names[::-1], scores[::-1], color="steelblue")
    axes[1].set_xlim(0, 1)
    axes[1].set_title(f"Top-3 subjects (tau_subject={clf.tau_subject:.2f}, abstain={result['abstain']})")
    fig.tight_layout()
    out_path = image_path.parent / f"{image_path.stem}_subject_vis.png"
    fig.savefig(out_path)
    print("시각화 저장:", out_path)
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Subject classifier로 예시 이미지 추론 + 시각화")
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=CLASSIFIER_CKPT)
    args = ap.parse_args()

    if not args.ckpt.exists():
        print(f"[안내] 체크포인트가 없습니다: {args.ckpt}")
    else:
        demo(args.image, args.ckpt)
