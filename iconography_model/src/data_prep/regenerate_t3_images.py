import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # 기본 GPU 3번 고정 (이 스크립트는 GPU를 쓰지 않지만 관례를 맞춘다).

"""T3_artdl/images/가 통째로 비어 있는 문제를 고친다.

T3_artdl/manifest_raw.csv(와 거기서 파생된 manifest.csv)는 이미 정상인데, 실제 이미지 파일이
서버에 하나도 없다는 게 02_label_dedup.ipynb 학습 단계에서 드러났다(FileNotFoundError, 전체
19,754행 중 19,754행이 전부 없었음) — T2가 처음 겪었던 "Drive에서 이미지가 사라지는" 문제와
같은 종류로 보인다.

ArtDL.zip은 ~/cv_art_data/raw/artdl/ArtDL.zip에 이미 캐싱돼 있으므로(재다운로드 없음), 그걸
다시 풀어서 manifest_raw.csv에 있는 image_id들에 대해 리사이즈(긴 변 640px, JPEG quality 90)
후 T3_artdl/images/에 저장하는 것만 다시 한다 — 라벨/official_split 등 메타데이터는 이미
manifest_raw.csv에 있으므로 다시 계산하지 않는다.

실행: python3 regenerate_t3_images.py
"""

import time
import zipfile
from pathlib import Path

import pandas as pd
import requests
from PIL import Image
from tqdm.auto import tqdm

DATA_ROOT = Path(os.environ.get('CV_ART_DATA_ROOT', str(Path.home() / 'cv_art_data' / 'iconography_data')))
LOCAL_RAW = Path(os.environ.get('CV_ART_LOCAL_RAW', str(Path.home() / 'cv_art_data' / 'raw'))) / 'artdl'

T3_DIR = DATA_ROOT / 'T3_artdl'
T3_IMAGES = T3_DIR / 'images'
MANIFEST_RAW = T3_DIR / 'manifest_raw.csv'

ARTDL_ZIP_URL = 'https://zenodo.org/records/6473001/files/ArtDL.zip?download=1'
ZIP_PATH = LOCAL_RAW / 'ArtDL.zip'
EXTRACT_DIR = LOCAL_RAW / 'extract'

JPEG_QUALITY = 90
LONG_SIDE = 640


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def ensure_zip():
    if ZIP_PATH.exists():
        log(f'이미 있음: {ZIP_PATH} (재다운로드 안 함)')
        return
    log('캐시된 zip이 없어서 새로 받는다...')
    LOCAL_RAW.mkdir(parents=True, exist_ok=True)
    tmp_path = ZIP_PATH.with_suffix('.zip.part')
    with requests.get(ARTDL_ZIP_URL, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get('content-length', 0))
        with open(tmp_path, 'wb') as f, tqdm(total=total, unit='B', unit_scale=True, desc='ArtDL.zip') as pbar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                pbar.update(len(chunk))
    os.replace(tmp_path, ZIP_PATH)
    log('다운로드 완료')


def ensure_extracted():
    if EXTRACT_DIR.exists() and any(EXTRACT_DIR.iterdir()):
        log(f'이미 압축 해제됨: {EXTRACT_DIR}')
        return
    log(f'압축 해제 중: {ZIP_PATH} -> {EXTRACT_DIR}')
    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extractall(EXTRACT_DIR)
    log('압축 해제 완료')


def find_images_dir():
    """하드코딩하지 않고, 실제로 jpg/png가 가장 많이 들어있는 폴더를 찾는다
    (ArtDL 배포본 폴더명이 버전마다 다를 수 있어 E3/SemArt 로더와 같은 방식을 쓴다)."""
    best_dir, best_count = None, 0
    for root, _, files in os.walk(EXTRACT_DIR):
        n = sum(1 for fn in files if fn.lower().endswith(('.jpg', '.jpeg', '.png')))
        if n > best_count:
            best_dir, best_count = root, n
    if best_dir is None:
        raise FileNotFoundError(f'{EXTRACT_DIR} 안에서 이미지 폴더를 찾지 못했습니다.')
    log(f'이미지 폴더: {best_dir} ({best_count}개 파일)')
    return Path(best_dir)


def resize_long_side(img, long_side=LONG_SIDE):
    img = img.convert('RGB')
    w, h = img.size
    ratio = long_side / max(w, h)
    if ratio < 1.0:
        new_w, new_h = max(1, round(w * ratio)), max(1, round(h * ratio))
        img = img.resize((new_w, new_h), Image.LANCZOS)
    return img


def main():
    assert MANIFEST_RAW.exists(), f'{MANIFEST_RAW}가 없습니다 — 01_collect가 라벨/메타데이터는 이미 만들어 둔 상태여야 한다.'
    T3_IMAGES.mkdir(parents=True, exist_ok=True)

    ensure_zip()
    ensure_extracted()
    images_dir = find_images_dir()

    df = pd.read_csv(MANIFEST_RAW, dtype={'image_id': str, 'source_id': str})
    log(f'manifest_raw.csv: {len(df)}행')

    done, skipped_exists, skipped_missing = 0, 0, 0
    for _, row in tqdm(df.iterrows(), total=len(df), desc='T3 이미지 재생성'):
        image_id = row['image_id']
        out_path = T3_IMAGES / f'{image_id}.jpg'
        if out_path.exists():
            skipped_exists += 1
            continue
        src_candidates = [images_dir / f'{image_id}.jpg', images_dir / f'{image_id}.png']
        src_path = next((p for p in src_candidates if p.exists()), None)
        if src_path is None:
            skipped_missing += 1
            continue
        try:
            img = resize_long_side(Image.open(src_path))
        except Exception as e:
            log(f'스킵 (열기 실패): {image_id} — {e}')
            skipped_missing += 1
            continue
        tmp_path = out_path.with_suffix('.jpg.tmp')
        img.save(tmp_path, format='JPEG', quality=JPEG_QUALITY)
        os.replace(tmp_path, out_path)
        done += 1

    log(f'완료: 새로 생성 {done} / 이미 있어서 건너뜀 {skipped_exists} / 원본에서 못 찾아 건너뜀 {skipped_missing} (전체 {len(df)})')
    if skipped_missing:
        log('⚠ 원본 zip에도 없는 image_id가 있습니다 — ArtDL.csv의 image_id와 실제 이미지 파일명이 다른 포맷일 수 있으니 위에서 찾은 이미지 폴더 구조를 직접 한 번 확인해보세요.')


if __name__ == '__main__':
    main()
