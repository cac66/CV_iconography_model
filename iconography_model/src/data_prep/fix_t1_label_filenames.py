import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # 기본 GPU 3번 고정 (이 스크립트는 GPU를 쓰지 않지만 관례를 맞춘다).

"""T1_deart의 manifest.csv `image_id` 컬럼 일부가 선행 0을 잃어서(예: '00002780' -> '2780'),
02_label_dedup.ipynb가 `labels_yolo/{image_id}.txt`로 저장한 라벨 파일명이 실제 이미지 파일명
(`path` 컬럼, 예: 'T1_deart/images/00002780.jpg')과 어긋나 있다.

ultralytics는 라벨을 "이미지 파일명" 기준으로 찾기 때문에(images -> labels, .jpg -> .txt),
이 이름 불일치가 있는 이미지는 라벨을 못 찾고 전부 "배경(객체 없음)"으로 처리된다 — 실제로 학습
로그의 "7050 backgrounds / 11937" 비율이 이 불일치 비율(8798/14931 ≈ 59%)과 정확히 일치했다.

라벨 내용 자체는 멀쩡하다(annotation을 source_id로 찾아 썼기 때문) — 파일명만 `path`에서
유도한 올바른 stem으로 바꿔주면 된다. 재계산 없이 rename만 하므로 빠르다.

실행: python3 fix_t1_label_filenames.py
"""

from pathlib import Path

import pandas as pd

DATA_ROOT = Path(os.environ.get('CV_ART_DATA_ROOT', str(Path.home() / 'cv_art_data' / 'iconography_data')))
T1_DIR = DATA_ROOT / 'T1_deart'
LABELS_DIR = T1_DIR / 'labels_yolo'
MANIFEST = T1_DIR / 'manifest.csv'
MANIFEST_RAW = T1_DIR / 'manifest_raw.csv'


def fix_one_manifest(path, labels_dir):
    if not path.exists():
        print(f'{path}가 없어서 건너뜀')
        return
    df = pd.read_csv(path, dtype={'image_id': str})
    already_ok = renamed = missing_both = conflict = 0
    for _, row in df.iterrows():
        correct_stem = Path(row['path']).stem  # 예: 'T1_deart/images/00002780.jpg' -> '00002780'
        wrong_id = str(row['image_id'])
        if correct_stem == wrong_id:
            already_ok += 1
            continue
        wrong_path = labels_dir / f'{wrong_id}.txt'
        correct_path = labels_dir / f'{correct_stem}.txt'
        if correct_path.exists():
            # 이미 올바른 이름의 라벨이 있다(중복 생성 등) — wrong_path는 쓰레기이므로 지운다.
            if wrong_path.exists():
                wrong_path.unlink()
            conflict += 1
            continue
        if wrong_path.exists():
            wrong_path.rename(correct_path)
            renamed += 1
        else:
            missing_both += 1  # 둘 다 없음 — box가 하나도 없던 이미지(빈 txt조차 안 만들어진 경우)일 수 있음

    print(f'{path.name}: 이미 올바른 이름 {already_ok} / 이번에 고침 {renamed} / '
          f'이미 올바른 파일 있어서 쓰레기 제거 {conflict} / 둘 다 없음(빈 라벨 추정) {missing_both} '
          f'(전체 {len(df)})')


if __name__ == '__main__':
    assert LABELS_DIR.exists(), f'{LABELS_DIR}가 없습니다.'
    # manifest.csv(최종, split 있는 버전)와 manifest_raw.csv(dedup 전 전체) 둘 다 고친다 —
    # 둘 다 labels_yolo를 같은 폴더에서 공유하므로 한 번만 고치면 되지만, 혹시 몰라 둘 다 확인한다.
    fix_one_manifest(MANIFEST, LABELS_DIR)
    fix_one_manifest(MANIFEST_RAW, LABELS_DIR)
    print('완료. runs/detector의 labels.cache(train/val)는 이 수정 전에 만들어진 거라 지워야 한다:')
    print(f'  rm -f {DATA_ROOT}/T1_deart/labels.cache {DATA_ROOT}/T1_deart/*.cache')
