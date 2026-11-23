"""
Find you 매칭 엔진 - 백엔드(팀원 A)가 호출하는 단일 진입점

    from findyou.engine import MatchingEngine
    engine = MatchingEngine.load("models")          # 서버 시작 시 한 번

    engine.search(text="까만 물병")                   # 글만
    engine.search(image=photo_bytes)                  # 사진만
    engine.search(text="검정 카드지갑", image=photo)   # 글 + 사진

    engine.register_found_items(new_items)            # 새 습득물 등록 → 검색 대상에 추가
    engine.mark_returned("portal:V0001...-1")         # 반환 완료 → 검색 대상에서 제외
    engine.save()                                     # 변경 사항 저장

검색 결과
    {
      "no_match": False,           # 가장 비슷한 결과도 기준 점수 미만이면 True ("일치하는 습득물이 없어요")
      "best_score": 0.83,
      "analysis": {...} | None,    # 사진을 넣었을 때 사진 분석 (물품 종류·대분류·색상)
      "results": [ {rank, score, text_score, image_score, item_id, item_name, ...}, ... ]
    }

글 + 사진 결합
    점수 = 사진 점수(사진 유사도 + 분류·색상 가산점) + 0.3 × 글 의미 유사도.
    평가(같은 물건 150건)에서 순위 합산(RRF 1:1)은 약한 텍스트 순위가 강한 사진 순위를 끌어내려
    Top-3 82.7% 였고, 이 방식은 97.3% (사진만 95.3%) 였다.
    사진이 없는 습득물은 사진 점수를 NO_PHOTO_IMAGE_SCORE(0.5)로 두고 글 점수로만 경쟁한다
    (정답 습득물에 사진이 없을 수도 있으므로 후보에서 빼지 않음).

no_match 기준 점수
    eval_cases.json 평가로 정한다 (python -m findyou.evaluate --save-thresholds → models/thresholds.json).
    기준은 '정답을 맞힌 사례의 90% 는 계속 추천하도록' 잡는다.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np
import pandas as pd

from findyou.matching.analyzer import PhotoAnalyzer
from findyou.matching.image_index import ImageIndex, ImageInput
from findyou.matching.text_index import TextIndex, build_search_text, get_text_model

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLDS = {"text": 0.55, "image": 0.75, "fusion": 0.95}
FUSION_TEXT_WEIGHT = 0.3
NO_PHOTO_IMAGE_SCORE = 0.5


class MatchingEngine:
    def __init__(self, text_index: TextIndex, analyzer: Optional[PhotoAnalyzer], model_dir: Path):
        self.text = text_index
        self.analyzer = analyzer
        self.model_dir = Path(model_dir)
        th = self.model_dir / "thresholds.json"
        self.thresholds = {**DEFAULT_THRESHOLDS, **(json.loads(th.read_text(encoding="utf-8")) if th.exists() else {})}

    @classmethod
    def load(cls, model_dir: str | Path = "models", *, with_images: bool = True) -> "MatchingEngine":
        model_dir = Path(model_dir)
        text = TextIndex.load(model_dir / "text_index")
        analyzer = PhotoAnalyzer(ImageIndex.load(model_dir / "image_index")) if with_images else None
        return cls(text, analyzer, model_dir)

    def save(self) -> None:
        self.text.save(self.model_dir / "text_index")
        if self.analyzer:
            self.analyzer.index.save(self.model_dir / "image_index")

    # ------------------------------------------------------------------
    # 검색
    # ------------------------------------------------------------------
    def search(
        self,
        text: Optional[str] = None,
        image: Optional[ImageInput] = None,
        *,
        top_k: int = 10,
        filters: Optional[dict] = None,
        candidates: int = 100,
    ) -> dict:
        if not (text and text.strip()) and image is None:
            raise ValueError("text 또는 image 중 하나는 있어야 합니다.")
        filters = {"record_type": "found", **(filters or {})}

        text_res, image_res, analysis = [], [], None
        if text and text.strip():
            text_res = self.text.search(text, top_k=candidates, filters=filters)
        if image is not None:
            if self.analyzer is None:
                raise RuntimeError("이미지 인덱스 없이 로드되었습니다 (with_images=False).")
            analysis, image_res = self.analyzer.search(image, top_k=candidates, filters=filters)
            analysis = {k: v for k, v in analysis.items() if k != "vector"}

        if text_res and image_res:
            results = self._fuse(text_res, image_res)
            best = results[0]["score"] if results else 0.0
            no_match = best < self.thresholds["fusion"]
        elif text_res:
            results = [{**r, "text_score": r["score"], "image_score": None} for r in text_res]
            best = results[0]["score"] if results else 0.0
            no_match = best < self.thresholds["text"]
        else:
            results = [{**r, "text_score": None, "image_score": r["similarity"]} for r in image_res]
            best = image_res[0]["similarity"] if image_res else 0.0
            no_match = best < self.thresholds["image"]

        results = results[:top_k]
        for i, r in enumerate(results, 1):
            r["rank"] = i
        return {"no_match": bool(no_match or not results), "best_score": round(float(best), 4),
                "analysis": analysis, "results": results}

    @staticmethod
    def _fuse(text_res: list[dict], image_res: list[dict]) -> list[dict]:
        """점수 = 사진 점수 + FUSION_TEXT_WEIGHT × 글 의미 유사도."""
        text_sim = {r["item_id"]: r.get("similarity", r["score"]) for r in text_res}
        floor = min(text_sim.values()) if text_sim else 0.0  # 글 검색 후보 밖이면 후보 중 최저 유사도로 취급
        merged: dict[str, dict] = {}
        for r in image_res:
            ts = text_sim.get(r["item_id"], floor)
            merged[r["item_id"]] = {**r, "image_score": r["score"], "text_score": ts,
                                    "score": round(r["score"] + FUSION_TEXT_WEIGHT * ts, 4)}
        for r in text_res:
            if r["item_id"] not in merged:
                ts = text_sim[r["item_id"]]
                merged[r["item_id"]] = {**r, "image_score": None, "text_score": ts,
                                        "score": round(NO_PHOTO_IMAGE_SCORE + FUSION_TEXT_WEIGHT * ts, 4)}
        return sorted(merged.values(), key=lambda r: -r["score"])

    # ------------------------------------------------------------------
    # 등록 / 반환
    # ------------------------------------------------------------------
    def register_found_items(self, items: Union[pd.DataFrame, Iterable[dict]], *, download_photos: bool = True) -> dict:
        """새 습득물을 검색 대상에 추가한다.

        items: 공공데이터 API 원본 형식(atcId, fdPrdtNm, ... + source) 또는 통합 스키마(item_id, item_name, ...).
        - 정규화 → 개인정보 가리기 → 텍스트 인덱스 추가
        - 유효한 사진이 있으면 다운로드·검증·사진 가리기 → 이미지 인덱스 추가
        """
        from findyou.data.clean import flag_image_urls, mask_photos, validate_images
        from findyou.data.normalize import normalize_api, unify

        df = items.copy() if isinstance(items, pd.DataFrame) else pd.DataFrame(list(items))
        if df.empty:
            return {"text_added": 0, "image_added": 0}
        if "item_id" not in df.columns:  # API 원본 형식
            if "source" not in df.columns:
                df["source"] = "portal"
            df = unify([normalize_api(df)], drop_empty=False,
                       mask_corpus=self.text.store.meta["item_name"].dropna().astype(str))
        df = flag_image_urls(df)
        if download_photos and self.analyzer is not None and df["image_status"].eq("pending").any():
            df = mask_photos(validate_images(df))
        else:
            df.loc[df["image_status"] == "pending", "image_status"] = "unchecked"
            df["has_image"] = False

        # 텍스트
        df["text"] = build_search_text(df)
        vecs = get_text_model(self.text.model_name).encode(df["text"].tolist(), convert_to_numpy=True,
                                                           normalize_embeddings=True)
        self.text.store.add(vecs, df)
        self.text._concepts = None  # 동의어 위치 표 다시 계산

        # 사진
        n_img = 0
        if self.analyzer is not None:
            from findyou.matching.image_index import select_image_rows

            img_rows = select_image_rows(df)
            if len(img_rows):
                ivecs = np.stack([self.analyzer.index.encode_image(p) for p in img_rows["image_path"]])
                self.analyzer.index.store.add(ivecs, img_rows)
                self.analyzer.refresh_labels()
                n_img = len(img_rows)
        logger.info("습득물 등록: 텍스트 %d건, 사진 %d건", len(df), n_img)
        return {"text_added": int(len(df)), "image_added": int(n_img), "item_ids": df["item_id"].tolist()}

    def mark_returned(self, item_ids: Union[str, Iterable[str]]) -> int:
        """반환 완료 → 검색 대상에서 제외. 바뀐 행 수 반환 (텍스트 기준)."""
        ids = [item_ids] if isinstance(item_ids, str) else list(item_ids)
        n = self.text.store.set_active(ids, False)
        if self.analyzer:
            self.analyzer.index.store.set_active(ids, False)
        return n

    def mark_active(self, item_ids: Union[str, Iterable[str]]) -> int:
        """반환 취소 등으로 다시 검색 대상에 넣기."""
        ids = [item_ids] if isinstance(item_ids, str) else list(item_ids)
        n = self.text.store.set_active(ids, True)
        if self.analyzer:
            self.analyzer.index.store.set_active(ids, True)
        return n

    def compact(self) -> dict:
        """반환 완료된 항목을 인덱스에서 실제로 지운다 (가끔 한 번, 예: 하루 한 번)."""
        out = {"text_removed": self.text.store.compact()}
        self.text._concepts = None
        if self.analyzer:
            out["image_removed"] = self.analyzer.index.store.compact()
            self.analyzer.refresh_labels()
        return out
