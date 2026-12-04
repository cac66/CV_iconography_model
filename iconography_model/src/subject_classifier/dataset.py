import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # 기본 GPU 3번 고정. 반드시 import torch보다 먼저 실행해야 한다.

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# plan §6.2 입력 벡터: [image embedding 768 ; style top-1 one-hot*prob 20 ; uncertain flag 1 ; 객체 max score 70]
# plan §6.1: T3(ArtDL) 샘플은 label_mask='artdl10'으로, 10개 class에만 loss를 계산한다 (masked loss).


class SubjectDataset(Dataset):
    def __init__(self, manifest_csv, embeddings_dir, object_scores_dir,
                 subject_ids, style_classes, tau_style=0.35, artdl_subject_ids=None, ablate=None):
        """ablate: None(기본) | 'zero_embedding' | 'zero_objects' | 'zero_style'.
        2026-12 개선 아이디어 ④ 진단용 ablation — SigLIP embedding(구도 숏컷 의심)과
        object_score_vector(YOLO 증거) 중 어느 쪽이 top1/top3/mAP에 더 기여하는지 확인하기 위해,
        입력 벡터의 해당 부분을 0으로 밀어 넣고 평가한다. 학습에는 쓰지 않는다(evaluate.py --ablate 전용)."""
        self.df = pd.read_csv(manifest_csv)
        self.ablate = ablate
        self.embeddings_dir = Path(embeddings_dir)
        self.object_scores_dir = Path(object_scores_dir)

        # embed.py/precompute_object_scores.py는 원본 이미지가 없거나 깨진 행을 건너뛰고
        # .npy를 안 만든다 — 그대로 두면 DataLoader가 FileNotFoundError로 죽으므로 미리 걸러낸다.
        # 파일이 있어도 1차원 벡터가 아니면(예: 다른 작업에서 남은 쓰레기 .npy, 손상된 파일)
        # np.concatenate가 ValueError로 죽으므로, 존재 여부뿐 아니라 실제로 1차원인지도 확인한다.
        def _valid_vector(path):
            try:
                return np.load(path).ndim == 1
            except Exception:
                return False

        def _is_usable(iid):
            emb_path = self.embeddings_dir / f"{iid}.npy"
            obj_path = self.object_scores_dir / f"{iid}.npy"
            return emb_path.exists() and obj_path.exists() and _valid_vector(emb_path) and _valid_vector(obj_path)

        has_files = self.df["image_id"].apply(_is_usable)
        n_dropped = int((~has_files).sum())
        if n_dropped:
            print(f"{manifest_csv}: embedding/object score 없거나 형식이 이상한 행 {n_dropped}개 건너뜀")
        self.df = self.df[has_files].reset_index(drop=True)

        self.subject_ids = list(subject_ids)
        self.subject_index = {s: i for i, s in enumerate(self.subject_ids)}
        self.style_classes = list(style_classes)
        self.style_index = {s: i for i, s in enumerate(self.style_classes)}
        self.tau_style = tau_style
        self.artdl_mask = None
        if artdl_subject_ids:
            self.artdl_mask = np.zeros(len(self.subject_ids), dtype=np.float32)
            for s in artdl_subject_ids:
                if s in self.subject_index:
                    self.artdl_mask[self.subject_index[s]] = 1.0

    def __len__(self):
        return len(self.df)

    def _label_vector(self, subject_ids_cell):
        vec = np.zeros(len(self.subject_ids), dtype=np.float32)
        if isinstance(subject_ids_cell, str) and subject_ids_cell:
            for s in subject_ids_cell.split(";"):
                s = s.strip()
                if s in self.subject_index:
                    vec[self.subject_index[s]] = 1.0
        return vec

    def _style_vector(self, style_top1, style_prob):
        onehot = np.zeros(len(self.style_classes), dtype=np.float32)
        uncertain = 0.0
        if style_prob is None or pd.isna(style_prob) or float(style_prob) < self.tau_style:
            uncertain = 1.0
        elif style_top1 in self.style_index:
            onehot[self.style_index[style_top1]] = float(style_prob)
        else:
            uncertain = 1.0  # 22-class 밖 화풍 (plan §3)
        return onehot, np.array([uncertain], dtype=np.float32)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_id = row["image_id"]

        embedding = np.load(self.embeddings_dir / f"{image_id}.npy")
        object_scores = np.load(self.object_scores_dir / f"{image_id}.npy")

        style_onehot, uncertain = self._style_vector(row.get("style_top1"), row.get("style_prob"))

        if self.ablate == "zero_embedding":
            embedding = np.zeros_like(embedding)
        elif self.ablate == "zero_objects":
            object_scores = np.zeros_like(object_scores)
        elif self.ablate == "zero_style":
            style_onehot, uncertain = np.zeros_like(style_onehot), np.zeros_like(uncertain)

        x = np.concatenate([embedding, style_onehot, uncertain, object_scores]).astype(np.float32)

        y = self._label_vector(row.get("subject_ids", ""))

        if row.get("label_mask") == "artdl10" and self.artdl_mask is not None:
            mask = self.artdl_mask.copy()
        else:
            mask = np.ones(len(self.subject_ids), dtype=np.float32)

        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mask)
