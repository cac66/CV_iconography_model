import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # 기본 GPU 3번 고정. 반드시 import torch보다 먼저 실행해야 한다.

"""T2(Iconclass AI Test Set)를 서버에서 처음부터 다시 수집 + 가공한다.

Colab/Drive를 거치지 않고 서버 로컬 디스크에서 직접 돌려서, 지금까지 겪은 "Drive에 올린 이미지가
대량으로 사라지는" 문제 자체를 피한다. 끝까지 돌면 02_label_dedup.ipynb가 그대로 읽는
`T2_iconclass/manifest_filtered.csv`를 만든다 — 그 노트북의 T2 로더 셀은 고칠 필요가 없다.

단계마다 중간 결과를 파일로 남겨서, 중간에 끊겨도 다시 실행하면 이어서 진행된다:
  1. 원본 수집 (manifest_raw.csv, 500장마다 체크포인트)
  2. label 매칭 + negative 구성 (빠른 메모리 연산, 체크포인트 불필요)
  3. 회화 도메인 필터 — 채도 + CLIP (domain_filter_cache.csv, 2000장마다 체크포인트)
  4. subject당 cap + split
  5. manifest_filtered.csv 저장

실행: python3 collect_t2_server.py
"""

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

DATA_ROOT = Path(os.environ.get('CV_ART_DATA_ROOT', str(Path.home() / 'cv_art_data' / 'iconography_data')))
MAPPINGS_DIR = DATA_ROOT / 'mappings'
T2_DIR = DATA_ROOT / 'T2_iconclass'
T2_IMAGES = T2_DIR / 'images'
T2_IMAGES.mkdir(parents=True, exist_ok=True)

MANIFEST_RAW = T2_DIR / 'manifest_raw.csv'
DOMAIN_CACHE = T2_DIR / 'domain_filter_cache.csv'
MANIFEST_FILTERED = T2_DIR / 'manifest_filtered.csv'

JPEG_QUALITY = 90
LONG_SIDE = 640
MAX_T2_CANDIDATES = 90000
SAVE_EVERY_COLLECT = 500
SAVE_EVERY_DOMAIN = 2000
NEGATIVE_PREFIXES = [
    '25H', '61B', '41E',   # 풍경 / 초상 / 정물 (기존)
    # 2026-12 모델 개선 ②: 전투/해상/행렬 장면이 negative로 안 걸러져서 virgin_mary/paul/
    # adoration_magi 등으로 과잉 매핑되는 문제(model_update_2026-12-03.md) 대응. 아래 report_
    # candidate_negative_prefixes()로 raw 데이터에서 실제 빈도를 뽑아본 뒤, iconclass.org에서
    # 코드 의미를 직접 확인하고 여기 채운다 — 추측으로 코드를 넣으면 엉뚱한 카테고리가 섞여
    # negative set 자체가 오염되므로 비워둔다.
]
NEGATIVE_CAP = 3000
POSITIVE_CAP_PER_SUBJECT = 1000


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def report_candidate_negative_prefixes(top_n=40, prefix_len=3):
    """2026-12 모델 개선 ②: NEGATIVE_PREFIXES를 늘리기 전에, 지금 positive도 negative도 아니라서
    버려지고 있는 이미지들의 Iconclass 코드 앞 prefix_len자리 빈도를 뽑아 보여준다.

    여기 순위에 전투(45류)/해상·선박/행렬·군중 관련 코드가 보이면, iconclass.org
    (https://iconclass.org/<code>)에서 뜻을 확인한 뒤 위 NEGATIVE_PREFIXES 리스트에 추가하고
    이 파일을 다시 돌린다 — manifest_raw.csv는 이미 있어서 collect()는 즉시 스킵되고
    match_and_filter()부터 다시 돌아간다(먼저 MANIFEST_FILTERED를 지워야 한다).

    실행: python3 collect_t2_server.py --report_candidates
    """
    if not MANIFEST_RAW.exists():
        log(f'{MANIFEST_RAW} 없음 — 먼저 collect()를 한 번 돌려야 한다.')
        return
    kept = match_and_filter()  # positive/negative 판정까지 포함 (NEGATIVE_PREFIXES 현재값 기준)
    unused = kept[~(kept['is_positive'] | kept['is_negative'])] if 'is_negative' in kept.columns else kept
    # match_and_filter()는 이미 kept = positive|negative만 반환하므로, '버려진' 쪽을 보려면
    # 원본(raw)에서 직접 다시 걸러야 한다.
    t2_df = pd.read_csv(MANIFEST_RAW, dtype={'image_id': str})
    t2_df['raw_codes'] = t2_df['raw_codes'].fillna('').apply(lambda s: s.split(';') if s else [])
    kept_ids = set(kept['image_id'])
    discarded = t2_df[~t2_df['image_id'].isin(kept_ids)]

    from collections import Counter
    counter = Counter()
    for codes in discarded['raw_codes']:
        for c in codes:
            c = strip_qualifier_suffix(c)
            if c:
                counter[c[:prefix_len]] += 1

    log(f'버려진(positive도 negative도 아닌) 이미지 {len(discarded)}장 중 상위 {top_n}개 prefix:')
    for prefix, count in counter.most_common(top_n):
        print(f'  {prefix:8s} {count:6d}장   https://iconclass.org/{prefix}')


def resize_long_side(img, long_side=LONG_SIDE):
    img = img.convert('RGB')
    w, h = img.size
    ratio = long_side / max(w, h)
    if ratio < 1.0:
        new_w, new_h = max(1, round(w * ratio)), max(1, round(h * ratio))
        img = img.resize((new_w, new_h), Image.LANCZOS)
    else:
        ratio = 1.0
        new_w, new_h = w, h
    return img, ratio, (w, h), (new_w, new_h)


# ============================================================
# 1단계: 원본 수집
# ============================================================
def collect():
    from datasets import load_dataset

    log('biglam/brill_iconclass 로딩 중 (최초 1회만 ~3GB 다운로드, 이후엔 로컬 캐시 사용)...')
    ds = None
    for attempt in range(1, 4):
        try:
            ds = load_dataset('biglam/brill_iconclass', split='train')
            break
        except Exception as e:
            log(f'데이터셋 로딩 실패 (시도 {attempt}/3): {e}')
            if attempt == 3:
                raise
            time.sleep(30)

    rows = []
    if MANIFEST_RAW.exists():
        try:
            rows = list(pd.read_csv(MANIFEST_RAW, dtype={'image_id': str}).to_dict('records'))
        except pd.errors.EmptyDataError:
            pass
    done_ids = {r['image_id'] for r in rows}
    log(f'이미 수집된 이미지 {len(done_ids)}장 — 이어서 진행한다.')

    since_last_save = 0
    total = min(len(ds), MAX_T2_CANDIDATES)
    for i, item in enumerate(tqdm(ds, total=total, desc='T2 수집')):
        if i >= MAX_T2_CANDIDATES:
            break
        image_id = f'iconclass_{i:06d}'
        if image_id in done_ids:
            continue
        # 'label'이 실제 컬럼명이다 (biglam/brill_iconclass 스키마 확인됨).
        # 'codes'/'labels'는 과거 가정이었던 잘못된 이름 — fallback으로만 남겨둔다.
        codes = item.get('label') or item.get('codes') or item.get('labels') or []
        if not codes:
            continue
        img = item['image']
        if not isinstance(img, Image.Image):
            continue
        out_img, ratio, (ow, oh), (nw, nh) = resize_long_side(img)
        out_path = T2_IMAGES / f'{image_id}.jpg'
        out_img.save(out_path, format='JPEG', quality=JPEG_QUALITY)
        rows.append(dict(
            image_id=image_id, source='Iconclass_AI_Test_Set',
            source_id=item.get('id', image_id),
            path=f'T2_iconclass/images/{image_id}.jpg',
            orig_width=ow, orig_height=oh, width=nw, height=nh, resize_ratio=ratio,
            raw_codes=';'.join(codes),
        ))
        done_ids.add(image_id)
        since_last_save += 1
        if since_last_save >= SAVE_EVERY_COLLECT:
            pd.DataFrame(rows).to_csv(MANIFEST_RAW, index=False)
            since_last_save = 0

    pd.DataFrame(rows).to_csv(MANIFEST_RAW, index=False)
    log(f'수집 완료: {len(rows)}장 -> {MANIFEST_RAW}')


# ============================================================
# 2단계: label 매칭 + negative 구성
# ============================================================
def strip_qualifier_suffix(code_str):
    return re.sub(r'\(\+[^)]*\)', '', code_str).strip()


def match_and_filter():
    c2a = pd.read_csv(MAPPINGS_DIR / 'c2a_iconclass_to_subject.csv')
    subject_codes = c2a[['subject_id', 'iconclass_code']].values.tolist()

    t2_df = pd.read_csv(MANIFEST_RAW, dtype={'image_id': str})
    t2_df['raw_codes'] = t2_df['raw_codes'].fillna('').apply(lambda s: s.split(';') if s else [])

    def match_subjects(codes):
        cleaned = [strip_qualifier_suffix(c) for c in codes]
        hits = set()
        for subj_id, subj_code in subject_codes:
            base = re.split(r'[\(]', subj_code)[0]
            qual_m = re.search(r'\(([^)]+)\)', subj_code)
            qual = qual_m.group(1).upper() if qual_m else None
            for c in cleaned:
                if not c.startswith(base):
                    continue
                if qual is None or qual in c.upper():
                    hits.add(subj_id)
                    break
        return hits

    def is_negative_candidate(codes):
        cleaned = [strip_qualifier_suffix(c) for c in codes]
        return any(any(c.startswith(p) for p in NEGATIVE_PREFIXES) for c in cleaned)

    subject_hits_col, is_negative_col = [], []
    for codes in t2_df['raw_codes']:
        hits = match_subjects(codes)
        subject_hits_col.append(hits)
        is_negative_col.append(len(hits) == 0 and is_negative_candidate(codes))

    t2_df['subject_ids'] = [';'.join(sorted(h)) for h in subject_hits_col]
    t2_df['is_positive'] = [len(h) > 0 for h in subject_hits_col]
    t2_df['is_negative'] = is_negative_col

    kept = t2_df[t2_df['is_positive'] | t2_df['is_negative']].copy()
    log(f'label 매칭: raw {len(t2_df)} -> kept {len(kept)} '
        f'(positive {kept["is_positive"].sum()}, negative {kept["is_negative"].sum()})')

    neg_mask = kept['is_negative'] & ~kept['is_positive']
    if neg_mask.sum() > NEGATIVE_CAP:
        drop_idx = kept[neg_mask].sample(n=neg_mask.sum() - NEGATIVE_CAP, random_state=42).index
        kept = kept.drop(index=drop_idx)
    log(f'negative cap 후: {len(kept)}')
    return kept


# ============================================================
# 3단계: 회화 도메인 필터 (채도 + CLIP)
# ============================================================
def mean_saturation(path):
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        return None  # 읽기 실패 — 0.0이 아니라 None으로 남겨서 "모름"과 "진짜 저채도"를 구분한다.
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 1].mean())


def domain_filter(t2_kept):
    import torch
    from transformers import CLIPModel, CLIPProcessor

    clip_model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(
        'cuda' if torch.cuda.is_available() else 'cpu').eval()
    clip_proc = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
    device = next(clip_model.parameters()).device
    text_prompts = ['a photo of a painting', 'a photo of an engraving',
                    'a photo of a drawing', 'a photo of a manuscript page']

    @torch.no_grad()
    def clip_is_painting(paths, batch_size=64):
        results = []
        for i in range(0, len(paths), batch_size):
            batch_paths = paths[i:i + batch_size]
            imgs = [Image.open(p).convert('RGB') for p in batch_paths]
            inputs = clip_proc(text=text_prompts, images=imgs, return_tensors='pt', padding=True).to(device)
            outputs = clip_model(**inputs)
            sims = outputs.logits_per_image.cpu().numpy()
            results.extend((sims[:, 0] > sims[:, 1:].max(axis=1)).tolist())
        return results

    t2_kept = t2_kept.copy()
    t2_kept['abs_path'] = t2_kept['path'].apply(lambda p: str(DATA_ROOT / p))

    if DOMAIN_CACHE.exists():
        try:
            cache = pd.read_csv(DOMAIN_CACHE, dtype={'image_id': str})
        except pd.errors.EmptyDataError:
            cache = pd.DataFrame(columns=['image_id', 'saturation', 'clip_is_painting'])
    else:
        cache = pd.DataFrame(columns=['image_id', 'saturation', 'clip_is_painting'])

    done_ids = set(cache['image_id'])
    pending = t2_kept[~t2_kept['image_id'].astype(str).isin(done_ids)]
    log(f'도메인 필터: 캐시 {len(done_ids)}장, 새로 계산 {len(pending)}장')

    pending_records = pending[['image_id', 'abs_path']].to_dict('records')
    for i in tqdm(range(0, len(pending_records), SAVE_EVERY_DOMAIN), desc='도메인 필터'):
        chunk = pending_records[i:i + SAVE_EVERY_DOMAIN]
        chunk_paths = [r['abs_path'] for r in chunk]
        chunk_sat = [mean_saturation(p) for p in chunk_paths]
        chunk_clip = clip_is_painting(chunk_paths)
        new_rows = pd.DataFrame({
            'image_id': [r['image_id'] for r in chunk],
            'saturation': chunk_sat,
            'clip_is_painting': chunk_clip,
        })
        cache = pd.concat([cache, new_rows], ignore_index=True)
        cache.to_csv(DOMAIN_CACHE, index=False)

    t2_kept = t2_kept.merge(cache[['image_id', 'saturation', 'clip_is_painting']], on='image_id', how='left')
    sat_thresh = t2_kept['saturation'].quantile(0.10)
    # saturation이 None(읽기 실패)인 행은 억울하게 떨어뜨리지 않고 "모름"으로 통과시킨다.
    t2_kept['passes_domain_filter'] = (
        t2_kept['saturation'].isna() | (t2_kept['saturation'] > sat_thresh)
    )
    log(f'도메인 필터 통과: {t2_kept["passes_domain_filter"].sum()} / {len(t2_kept)} '
        f'(읽기 실패로 구제된 수: {t2_kept["saturation"].isna().sum()})')
    return t2_kept[t2_kept['passes_domain_filter']].copy()


# ============================================================
# 4단계: subject당 cap + split
# ============================================================
def cap_and_split(t2_kept):
    from sklearn.model_selection import train_test_split

    def safe_split(df, test_size, strat_col, random_state):
        # 'other'로 합쳐도 멤버가 1개뿐인 클래스가 남으면 stratify가 그 자체로 불가능하다.
        # 이런 극희귀 케이스는 stratify 없이 분할해서 전체 파이프라인이 죽지 않게 한다.
        try:
            return train_test_split(df, test_size=test_size, stratify=df[strat_col], random_state=random_state)
        except ValueError as e:
            log(f'stratify 실패({e}) -> {strat_col} 없이 분할')
            return train_test_split(df, test_size=test_size, random_state=random_state)

    def primary_subject(subj_ids_str):
        ids = subj_ids_str.split(';') if subj_ids_str else []
        return ids[0] if ids else ''

    t2_kept['primary_subject'] = t2_kept['subject_ids'].apply(primary_subject)

    capped_parts = []
    for subj, grp in t2_kept[t2_kept['is_positive']].groupby('primary_subject'):
        capped_parts.append(grp.sample(n=min(POSITIVE_CAP_PER_SUBJECT, len(grp)), random_state=42))
    positive_capped = pd.concat(capped_parts) if capped_parts else t2_kept[t2_kept['is_positive']]
    negative = t2_kept[~t2_kept['is_positive']]
    t2_final = pd.concat([positive_capped, negative]).drop_duplicates(subset='image_id')
    log(f'subject cap 후: {len(t2_final)}')

    def merge_rare(series, min_count):
        vc = series.value_counts()
        rare = vc[vc < min_count].index
        return series.where(~series.isin(rare), 'other')

    def top_division(row):
        return row['primary_subject'] if row['is_positive'] else 'negative'

    t2_final['strat_key'] = t2_final.apply(top_division, axis=1)
    t2_final['strat_key'] = merge_rare(t2_final['strat_key'], 3)

    train_df, temp_df = safe_split(t2_final, 0.2, 'strat_key', 42)
    temp_df = temp_df.copy()
    temp_df['strat_key'] = merge_rare(temp_df['strat_key'], 2)
    val_df, test_df = safe_split(temp_df, 0.5, 'strat_key', 42)
    for name, df_ in [('train', train_df), ('val', val_df), ('test', test_df)]:
        t2_final.loc[df_.index, 'split'] = name

    log(f'split: {t2_final["split"].value_counts().to_dict()}')
    return t2_final


def main():
    if MANIFEST_FILTERED.exists():
        df = pd.read_csv(MANIFEST_FILTERED)
        log(f'이미 완료됨: {MANIFEST_FILTERED} ({len(df)}행). '
            f'다시 만들려면 이 파일을 지우고 재실행하세요.')
        return

    collect()
    kept = match_and_filter()
    kept = domain_filter(kept)
    final = cap_and_split(kept)
    final = final.drop(columns=['abs_path'], errors='ignore')
    final.to_csv(MANIFEST_FILTERED, index=False)
    log(f'완료: {MANIFEST_FILTERED} ({len(final)}행)')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--report_candidates', action='store_true',
                     help='NEGATIVE_PREFIXES 확장 후보를 raw 데이터에서 뽑아 보여주고 종료 (수집/저장 없음)')
    args = ap.parse_args()
    if args.report_candidates:
        report_candidate_negative_prefixes()
    else:
        main()
