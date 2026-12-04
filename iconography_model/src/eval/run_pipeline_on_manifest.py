import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # GPU 3번으로 고정함

"""'path' 컬럼이 있는 manifest(E1_iconart/E3_semart/E6_abstention 등) 전체에 전체
파이프라인(IconographyPipeline.run)을 돌려서 이미지별 결과를 CSV로 남긴다.

실행 예:
  python3 src/eval/run_pipeline_on_manifest.py \
      --manifest ~/cv_art_data/iconography_data/E3_semart/manifest.csv \
      --data_root ~/cv_art_data/iconography_data \
      --tag v2 \
      --out runs/eval/per_image_E3_semart_v2.csv
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from config import DATA_ROOT


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(manifest_csv: Path, data_root: Path, tag: str, out_csv: Path):
    from pipeline import IconographyPipeline

    df = pd.read_csv(manifest_csv)
    log(f"파이프라인 로딩 중... ({len(df)}장, tag={tag})")
    pipeline = IconographyPipeline()

    rows = []
    n_error = 0
    for _, row in tqdm(df.iterrows(), total=len(df), desc=manifest_csv.name):
        img_path = data_root / row["path"] if isinstance(row.get("path"), str) else None
        if img_path is None or not img_path.exists():
            continue
        try:
            image = Image.open(img_path).convert("RGB")
            result = pipeline.run(image)
        except Exception as e:
            log(f"스킵 (추론 실패): {row.get('image_id')} — {e}")
            n_error += 1
            continue

        subj = result.get("subject")
        top1 = subj["top1"] if subj else None
        rows.append(dict(
            image_id=row.get("image_id"),
            tag=tag,
            caption_mode=result["caption_mode"],
            style_label=result["style"]["label"],
            style_prob=round(result["style"]["prob"], 4),
            abstain=None if subj is None else subj["abstain"],
            top1_subject=None if top1 is None else top1["subject_id"],
            top1_score=None if top1 is None else round(top1["score"], 4),
            n_objects_displayed=len(result["objects"]),
        ))

    out_df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    log(f"완료: {len(out_df)}장 (에러로 스킵 {n_error}) -> {out_csv}")

    if "top1_subject" in out_df.columns:
        log("top1_subject 분포 상위 10개:")
        print(out_df["top1_subject"].value_counts().head(10).to_string())
    if "abstain" in out_df.columns:
        log(f"abstain 비율: {out_df['abstain'].mean():.4f}")


def main():
    ap = argparse.ArgumentParser(description="manifest 전체에 파이프라인을 돌려 이미지별 결과를 CSV로 저장")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--data_root", type=Path, default=DATA_ROOT)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run(args.manifest, args.data_root, args.tag, args.out)


if __name__ == "__main__":
    main()
