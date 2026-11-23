"""텍스트/이미지 인덱스가 공유하는 FAISS 저장소 + 메타데이터 필터 + 결과 포맷."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Optional

import faiss
import numpy as np
import pandas as pd

from findyou.data.normalize import UNKNOWN, normalize_color, normalize_region

# 검색 결과로 돌려줄 컬럼 (팀원 A 백엔드가 그대로 JSON 응답에 쓸 수 있는 형태)
RESULT_COLUMNS = [
    "item_id", "source", "record_type", "date", "category_main", "category_sub",
    "item_name", "color", "region", "place", "building", "title", "image_url", "has_image",
]


class FaissStore:
    """FAISS IndexFlatIP(코사인 유사도) + 행 순서가 같은 메타데이터 DataFrame.

    벡터는 L2 정규화해서 넣으므로 내적(IP) = 코사인 유사도 (-1 ~ 1).
    수만 건 규모에서는 근사 인덱스(IVF/HNSW) 없이 Flat 으로도 검색이 수 ms 라 정확도를 우선한다.
    """

    def __init__(self, index: faiss.Index, meta: pd.DataFrame, config: dict):
        assert index.ntotal == len(meta), "인덱스 벡터 수와 메타데이터 행 수가 다릅니다."
        self.index = index
        self.meta = meta.reset_index(drop=True)
        self.config = config
        # 검색 대상 여부. 반환 완료된 습득물은 False 로 바꿔 검색에서 뺀다 (벡터는 남겨 두고 compact() 때 정리)
        if "active" not in self.meta.columns:
            self.meta["active"] = True

    # -- 추가 / 제외 -----------------------------------------------------------
    def add(self, vectors: np.ndarray, rows: pd.DataFrame) -> None:
        """새 습득물을 인덱스 끝에 추가. 같은 item_id 가 이미 있으면 기존 것은 비활성화(최신 정보로 교체)."""
        vectors = np.ascontiguousarray(np.atleast_2d(vectors), dtype="float32")
        assert len(vectors) == len(rows)
        if len(rows) == 0:
            return
        self.set_active(rows["item_id"].tolist(), False)
        faiss.normalize_L2(vectors)
        self.index.add(vectors)
        rows = rows.copy()
        rows["active"] = True
        self.meta = pd.concat([self.meta, rows.reindex(columns=self.meta.columns.union(rows.columns, sort=False))],
                              ignore_index=True)
        self.config["count"] = int(self.index.ntotal)

    def set_active(self, item_ids, active: bool) -> int:
        """item_id 들의 검색 대상 여부를 바꾼다. 바뀐 행 수 반환."""
        m = self.meta["item_id"].isin(list(item_ids)) & self.meta["active"].ne(active)
        self.meta.loc[m, "active"] = active
        return int(m.sum())

    def compact(self) -> int:
        """비활성 행을 실제로 지우고 인덱스를 다시 만든다. 지운 행 수 반환."""
        keep = np.flatnonzero(self.meta["active"].to_numpy(bool))
        removed = len(self.meta) - len(keep)
        if removed:
            vecs = self.index.reconstruct_n(0, self.index.ntotal)[keep]
            index = faiss.IndexFlatIP(vecs.shape[1])
            index.add(np.ascontiguousarray(vecs))
            self.index = index
            self.meta = self.meta.iloc[keep].reset_index(drop=True)
            self.config["count"] = int(index.ntotal)
        return removed

    def _restrict(self, allowed: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """allowed(필터 통과 위치) 와 '활성' 위치의 교집합. 둘 다 전체면 None (제한 없음)."""
        active = self.meta["active"].to_numpy(bool)
        if allowed is None:
            return None if active.all() else np.flatnonzero(active)
        allowed = np.asarray(allowed, dtype="int64")
        return allowed[active[allowed]]

    @classmethod
    def from_vectors(cls, vectors: np.ndarray, meta: pd.DataFrame, config: dict) -> "FaissStore":
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(index, meta, {**config, "dim": int(vectors.shape[1]), "count": int(len(meta))})

    # -- 저장/로드 ---------------------------------------------------------
    # faiss.write_index 는 C fopen 을 써서 Windows 한글 경로에서 실패한다 → 바이트로 직렬화해서 파이썬으로 저장
    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / "index.faiss").write_bytes(faiss.serialize_index(self.index).tobytes())
        self.meta.to_pickle(d / "meta.pkl")
        (d / "config.json").write_text(json.dumps(self.config, ensure_ascii=False, indent=2), encoding="utf-8")
        return d

    @classmethod
    def load(cls, directory: str | Path) -> "FaissStore":
        d = Path(directory)
        index = faiss.deserialize_index(np.frombuffer((d / "index.faiss").read_bytes(), dtype="uint8"))
        meta = pd.read_pickle(d / "meta.pkl")
        config = json.loads((d / "config.json").read_text(encoding="utf-8"))
        return cls(index, meta, config)

    # -- 검색 ---------------------------------------------------------------
    def search_ids(self, query_vec: np.ndarray, k: int, allowed: Optional[np.ndarray] = None):
        """(scores, positions) 원시 결과. allowed 가 있으면 그 위치들 안에서만 찾는다."""
        q = np.ascontiguousarray(query_vec, dtype="float32").reshape(1, -1)
        faiss.normalize_L2(q)
        params = None
        allowed = self._restrict(allowed)
        if allowed is not None:
            if len(allowed) == 0:
                return np.array([]), np.array([], dtype="int64")
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(np.asarray(allowed, dtype="int64")))
            k = min(k, len(allowed))
        k = min(k, self.index.ntotal)
        scores, idxs = self.index.search(q, k, params=params)
        keep = idxs[0] >= 0
        return scores[0][keep], idxs[0][keep]

    def search(self, query_vec: np.ndarray, top_k: int = 5, filters: Optional[dict] = None) -> list[dict]:
        q = np.ascontiguousarray(query_vec, dtype="float32").reshape(1, -1)
        faiss.normalize_L2(q)

        params = None
        allowed = self._restrict(np.flatnonzero(filter_mask(self.meta, **filters)) if filters else None)
        if allowed is not None:
            if len(allowed) == 0:
                return []
            if len(allowed) < len(self.meta):
                # 필터를 통과한(그리고 반환되지 않은) 행 안에서만 정확히 top_k 를 찾는다
                params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(allowed))
            top_k = min(top_k, len(allowed))
        top_k = min(top_k, self.index.ntotal)
        if top_k <= 0:
            return []

        scores, idxs = self.index.search(q, top_k, params=params)
        return format_results(self.meta, idxs[0], scores[0])


def _as_list(v) -> list:
    return list(v) if isinstance(v, (list, tuple, set)) else [v]


def filter_mask(
    meta: pd.DataFrame,
    *,
    record_type: Any = None,
    source: Any = None,
    category_main: Any = None,
    color: Any = None,
    region: Any = None,
    date_from: Any = None,
    date_to: Any = None,
    include_unknown: bool = True,
) -> np.ndarray:
    """메타데이터 필터. include_unknown=True 면 값이 '미상'/NaT 인 행도 통과시킨다
    (색상/지역/날짜를 모르는 습득물이 정답일 수 있으므로 재현율을 우선)."""
    m = pd.Series(True, index=meta.index)

    def apply(col, values, normalizer=None):
        nonlocal m
        if values is None:
            return
        vals = [normalizer(v) if normalizer else v for v in _as_list(values)]
        ok = meta[col].isin(vals)
        if include_unknown:
            ok |= meta[col].isna() | meta[col].eq(UNKNOWN)
        m &= ok

    apply("record_type", record_type)
    apply("source", source)
    apply("category_main", category_main)
    apply("color", color, normalize_color)
    apply("region", region, normalize_region)

    if date_from is not None or date_to is not None:
        d = pd.to_datetime(meta["date"], errors="coerce")
        ok = pd.Series(True, index=meta.index)
        if date_from is not None:
            ok &= d >= pd.Timestamp(date_from)
        if date_to is not None:
            ok &= d <= pd.Timestamp(date_to)
        if include_unknown:
            ok |= d.isna()
        m &= ok
    return m.to_numpy()


def _jsonable(v):
    if v is None or (not isinstance(v, (list, dict, str)) and pd.isna(v)):
        return None
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def format_results(meta: pd.DataFrame, idxs: Iterable[int], scores: Iterable[float]) -> list[dict]:
    out = []
    cols = [c for c in RESULT_COLUMNS if c in meta.columns]
    for rank, (i, s) in enumerate(zip(idxs, scores), 1):
        if i < 0:  # FAISS 는 결과가 모자라면 -1 을 채운다
            continue
        row = meta.iloc[int(i)]
        item = {c: _jsonable(row[c]) for c in cols}
        item["rank"] = rank
        item["score"] = round(float(s), 4)
        out.append(item)
    return out
