import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # 기본 GPU 3번 고정. 반드시 import torch/ultralytics보다 먼저 실행해야 한다.

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/ (config.py 등)

import torch
from ultralytics import YOLO

import pandas as pd

from config import DATA_ROOT, DEART_CLASSES_JSON, RUNS_DIR

# plan §6.1: 주력 Detector는 Ultralytics YOLO11m을 DEArt 70-class로 fine-tune한다.
# plan §7: 입력 640, batch 16 / epoch 100 (early stopping), AMP(fp16).


def ensure_labels_alias(deart_root: Path):
    """ultralytics는 이미지 경로의 'images'를 'labels'로 바꿔서 라벨 파일을 찾는다. 그런데
    02_label_dedup.ipynb는 라벨을 'labels_yolo/'에 저장하므로, 이름이 안 맞아 라벨을 하나도
    못 찾고(에러 없이!) 전부 배경으로 학습되는 사고가 날 수 있다. 'labels' 심볼릭 링크를 만들어 맞춘다."""
    labels_link = deart_root / "labels"
    labels_target = deart_root / "labels_yolo"
    if labels_link.exists() or labels_link.is_symlink():
        return
    assert labels_target.exists(), f"{labels_target}가 없습니다 — 02_label_dedup.ipynb의 T1 YOLO txt 저장 셀을 먼저 돌리세요."
    os.symlink(labels_target, labels_link, target_is_directory=True)
    print(f"라벨 폴더 이름 불일치 보정: {labels_link} -> {labels_target} (심볼릭 링크)")


def build_split_lists(deart_root: Path, manifest_csv: Path, out_dir: Path):
    """02_label_dedup.ipynb가 만드는 images/는 split별로 나뉘지 않은 flat 폴더다(라벨도 마찬가지).
    ultralytics가 요구하는 images/train, images/val 같은 디렉토리 구조 대신, manifest.csv의 split
    컬럼으로 이미지 절대경로 목록(txt)을 만들어 그걸로 split을 지정한다."""
    df = pd.read_csv(manifest_csv)
    data_root = deart_root.parent
    split_txts = {}
    for split in ["train", "val", "test"]:
        sub = df[df["split"] == split]
        assert len(sub), f"manifest.csv에 split='{split}' 행이 없습니다: {manifest_csv}"
        txt_path = out_dir / f"{split}.txt"
        abs_paths = [str((data_root / p).resolve()) for p in sub["path"]]
        txt_path.write_text("\n".join(abs_paths), encoding="utf-8")
        split_txts[split] = txt_path
    return split_txts


def build_data_yaml(deart_root: Path, classes_json: Path, out_yaml: Path):
    """02_label_dedup.ipynb가 만든 flat images/ + labels_yolo/ + manifest.csv(split 컬럼) 레이아웃을 가정한다."""
    ensure_labels_alias(deart_root)
    classes = json.loads(classes_json.read_text(encoding="utf-8"))
    manifest_csv = deart_root / "manifest.csv"
    assert manifest_csv.exists(), f"{manifest_csv}가 없습니다 — 02_label_dedup.ipynb를 먼저 끝까지 돌리세요."
    split_txts = build_split_lists(deart_root, manifest_csv, out_yaml.parent)
    lines = [
        f"path: {deart_root}",
        f"train: {split_txts['train']}",
        f"val: {split_txts['val']}",
        f"test: {split_txts['test']}",
        f"nc: {len(classes)}",
        f"names: {classes}",
    ]
    out_yaml.write_text("\n".join(lines), encoding="utf-8")
    return out_yaml


def main():
    ap = argparse.ArgumentParser(description="DEArt 70-class YOLO11m fine-tuning (plan §6.1, §7)")
    ap.add_argument("--data_yaml", type=Path, default=None, help="미리 만든 data.yaml. 없으면 --deart_root로 자동 생성")
    ap.add_argument("--deart_root", type=Path, default=DATA_ROOT / "T1_deart")
    ap.add_argument("--classes_json", type=Path, default=DEART_CLASSES_JSON)
    ap.add_argument("--weights", default="yolo11m.pt", help="사전학습 가중치 (최초 1회 자동 다운로드)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--patience", type=int, default=15, help="early stopping patience")
    ap.add_argument("--project", type=Path, default=RUNS_DIR)
    ap.add_argument("--name", default="detector")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "GPU 3이 보이지 않습니다. CUDA_VISIBLE_DEVICES=3 설정과 서버 GPU 상태를 확인하세요."
    print(f"학습 GPU: cuda:0 (물리 GPU 3, visible device 1개) — {torch.cuda.get_device_name(0)}")

    data_yaml = args.data_yaml
    if data_yaml is None:
        data_yaml = args.project / "deart.yaml"
        data_yaml.parent.mkdir(parents=True, exist_ok=True)
        build_data_yaml(args.deart_root, args.classes_json, data_yaml)
        print(f"data.yaml 생성: {data_yaml}")

    # 이전 실행이 중단된 run(project/name/weights/last.pt)이 있으면 그 체크포인트에서 이어서 학습한다.
    # 단, ultralytics는 학습이 "정상적으로 끝나면" last.pt에서 optimizer/epoch 상태를 벗겨내
    # (strip_optimizer) 가볍게 만든다 — 그래서 last.pt가 있다고 무조건 "중단됐다"고 보면 안 된다.
    # 이미 완료된 run의 last.pt를 resume=True로 넘기면 ultralytics가 "resumable하지 않다"는
    # 경고만 찍고 100 epoch를 처음부터 다시 돌려버리는 사고가 실제로 났다 — optimizer 상태가
    # 남아있는지 직접 확인해서, 없으면(=이미 끝난 run) 재학습 자체를 건너뛴다.
    last_ckpt = args.project / args.name / "weights" / "last.pt"
    resume = False
    if last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        resume = isinstance(ckpt, dict) and ckpt.get("optimizer") is not None and ckpt.get("epoch", -1) >= 0
        if resume:
            print(f"중단된 학습 발견 — 체크포인트에서 재개: {last_ckpt}")
            model = YOLO(str(last_ckpt))
        else:
            print(f"{last_ckpt}는 optimizer/epoch 상태가 없음 — 이미 끝난 학습으로 보고 재학습을 건너뜀.")
            model = YOLO(str(last_ckpt))
            metrics = model.val(data=str(data_yaml), split="test", imgsz=args.imgsz, device=0)
            print("DEArt test mAP@0.5:", getattr(metrics.box, "map50", None))
            return
    else:
        model = YOLO(args.weights)

    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=0,           # CUDA_VISIBLE_DEVICES=3 로 가렸으므로 프로세스 내부 index는 0 (실제 물리 GPU 3)
        amp=True,
        patience=args.patience,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        plots=True,          # 학습 곡선·confusion matrix 등을 runs/detector/에 시각 자료로 저장 (예시 이미지 확인용)
        resume=resume,
    )

    metrics = model.val(data=str(data_yaml), split="test", imgsz=args.imgsz, device=0)
    print("DEArt test mAP@0.5:", getattr(metrics.box, "map50", None))


if __name__ == "__main__":
    main()
