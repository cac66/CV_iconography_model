import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # 기본 GPU 3번 고정 (이 모듈은 torch를 직접 쓰지 않지만, 호출부 일관성을 위해 동일 규칙을 둔다)

import json
import re
from functools import lru_cache

import pandas as pd

from config import DICTIONARY_XLSX, MAPPINGS_DIR, STRONG_SYMBOL_CATEGORIES


def _split_semicolon(cell):
    if cell is None or (isinstance(cell, float)):
        return []
    return [c.strip() for c in str(cell).split(";") if c.strip()]


class ArtInsightDictionary:
    """ArtInsight_iconography_dictionary_EN.xlsx + dataset/mappings/* 를 묶어서 조회하는 단일 진입점.

    plan §6.3: 조회는 모두 정확 일치(exact match)로 한다. 자유 텍스트 매칭은 쓰지 않는다.
    """

    def __init__(self, xlsx_path=DICTIONARY_XLSX, mappings_dir=MAPPINGS_DIR):
        self.icon_df = pd.read_excel(xlsx_path, sheet_name="Iconography_Dictionary")
        self.subject_df = pd.read_excel(xlsx_path, sheet_name="Subject_Dictionary")

        self.c2a = pd.read_csv(mappings_dir / "c2a_iconclass_to_subject.csv")
        self.c2b = pd.read_csv(mappings_dir / "c2b_iconart_to_subject_deart.csv")
        self.c2c = pd.read_csv(mappings_dir / "c2c_artdl_to_subject.csv")
        self.c2d = pd.read_csv(mappings_dir / "c2d_auxiliary_object_to_iconclass.csv")
        self.c3a = pd.read_csv(mappings_dir / "c3a_subject_prompts.csv")
        with open(mappings_dir / "c3b_general_vocabulary.json", encoding="utf-8") as f:
            self.vocab = json.load(f)

        # Object key(밑줄 -> 공백)로 정확 일치 조회하기 위한 인덱스
        self._icon_by_key = {}
        for _, row in self.icon_df.iterrows():
            key = str(row["Object key"]).strip()
            self._icon_by_key.setdefault(key, []).append(row)

        self._subject_by_code = {
            str(row["Iconclass code"]).strip(): row for _, row in self.subject_df.iterrows()
        }
        self._subject_id_to_code = dict(zip(self.c2a["subject_id"], self.c2a["iconclass_code"]))

    # ---- Subject_Dictionary ----
    def lookup_subject(self, iconclass_code: str):
        """정확 일치. 없으면 None."""
        return self._subject_by_code.get(str(iconclass_code).strip())

    def visual_cues_for_subject(self, iconclass_code: str):
        row = self.lookup_subject(iconclass_code)
        if row is None:
            return []
        return _split_semicolon(row.get("Visual cues (DEArt classes)"))

    def subject_code_for_id(self, subject_id: str):
        return self._subject_id_to_code.get(subject_id)

    # ---- Iconography_Dictionary ----
    def is_strong_symbol(self, object_key: str) -> bool:
        rows = self._icon_by_key.get(object_key, [])
        return any(r.get("Output category") in STRONG_SYMBOL_CATEGORIES for r in rows)

    def lookup_object(self, object_key: str, subject_iconclass_code=None, style=None):
        """plan §4 '설명 행 선택 규칙'.

        같은 object_key에 행이 여러 개 있으면:
          1. Linked Iconclass codes에 예측 subject 코드가 있는 행
          2. Period / Movement가 style과 맞는 행
          3. 둘 다 없으면 설명 없이 이름만(None 반환, 호출부에서 이름만 표시)
        """
        rows = self._icon_by_key.get(object_key, [])
        if not rows:
            return None

        if subject_iconclass_code:
            for r in rows:
                codes = _split_semicolon(r.get("Linked Iconclass codes"))
                if subject_iconclass_code in codes:
                    return r

        if style:
            for r in rows:
                if str(r.get("Period / Movement", "")).strip().lower() == str(style).strip().lower():
                    return r

        return None

    # ---- C3: Grounding DINO prompt ----
    def subject_prompt(self, subject_id: str):
        hit = self.c3a[self.c3a["subject_id"] == subject_id]
        if hit.empty:
            return None
        prompt = hit.iloc[0]["grounding_dino_prompt"]
        # n_prompts=0인 subject(holy_family, fall_of_man, agnus_dei, leda_swan, centaurs)는
        # 이 칸이 빈 칸이라 pandas가 NaN(float)으로 읽는다 — 호출부가 "문자열 아니면 없음"으로
        # 다루므로 여기서 None으로 통일한다.
        return prompt if isinstance(prompt, str) else None

    def general_vocabulary_chunks(self, chunk_size=3):
        phrases = self.vocab.get("phrases") or self.vocab.get("items") or []
        if not phrases and "common_generic" in self.vocab:
            phrases = self.vocab["common_generic"]
        return [phrases[i:i + chunk_size] for i in range(0, len(phrases), chunk_size)]

    # ---- C2d: 보조 객체 -> iconclass 코드 ----
    def auxiliary_object_code(self, object_key: str):
        hit = self.c2d[self.c2d["object_key"] == object_key]
        if hit.empty:
            return None
        return hit.iloc[0]["iconclass_code"]


@lru_cache(maxsize=1)
def get_dictionary() -> "ArtInsightDictionary":
    return ArtInsightDictionary()


if __name__ == "__main__":
    d = get_dictionary()
    print(f"Iconography_Dictionary rows: {len(d.icon_df)}")
    print(f"Subject_Dictionary rows: {len(d.subject_df)}")
    sample_key = str(d.icon_df.iloc[0]["Object key"]).strip()
    print(f"sample lookup_object('{sample_key}') ->")
    print(d.lookup_object(sample_key))
