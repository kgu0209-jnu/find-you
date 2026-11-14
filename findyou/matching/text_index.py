"""
Phase 4-1. 텍스트 검색 - Sentence Transformers 임베딩 + FAISS

모델 선택
---------
기본값은 'jhgan/ko-sroberta-multitask' (KLUE RoBERTa 를 한국어 NLI/STS 로 문장 임베딩 학습시킨 모델).
'klue/roberta-small' 도 model_name 으로 넣으면 동작하지만, 문장 유사도 학습이 안 된 사전학습 모델이라
SentenceTransformer 가 평균 풀링만 붙여 쓰게 되고 "검정 지갑" ↔ "블랙 반지갑" 같은 유사도 품질이 크게 떨어진다.

사용법
------
    # 1) 인덱스 구축 (Phase 3 결과 파일 사용)
    python -m findyou.matching.text_index build --data data/processed/cleaned.csv --out models/text_index

    # 2) 검색
    python -m findyou.matching.text_index search --index models/text_index "지하철에서 잃어버린 검정 가죽 지갑"

    # 3) 코드에서
    from findyou.matching.text_index import TextIndex
    idx = TextIndex.load("models/text_index")
    idx.search("검정 백팩 노트북", top_k=5, filters={"record_type": "found", "date_from": "2026-11-01"})
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from findyou.data.normalize import UNKNOWN, build_text, load_unified, normalize_color
from findyou.matching.common import FaissStore, filter_mask, format_results
from findyou.matching.synonyms import detect_colors, expand_query, find_concept_terms, find_concepts

logger = logging.getLogger(__name__)

DEFAULT_TEXT_MODEL = "jhgan/ko-sroberta-multitask"

# 검색 텍스트에 쓰는 컬럼 (Phase 2 의 build_text 와 같은 규칙: 결측/미상 제외, 중복 단어 제거)
TEXT_SOURCE_COLUMNS = ["category_main", "category_sub", "item_name", "color", "region", "title", "keywords", "place"]

_MODEL_CACHE: dict[str, object] = {}

# 하이브리드 점수 가산점 (동의어 검색어 20개 평가로 고름)
W_CONCEPT = 0.15   # 같은 개념(동의어)이 물품명 본문에 있음
W_EXACT = 0.10     # 검색어와 똑같은 표현 (동의어보다 우선)
W_COLOR = 0.15     # 검색어의 색상과 등록 색상이 같음


def get_text_model(model_name: str = DEFAULT_TEXT_MODEL, device: Optional[str] = None):
    """모델은 무겁기 때문에 프로세스당 한 번만 로드한다 (백엔드 서버에서 요청마다 로드하지 않도록)."""
    key = f"{model_name}@{device}"
    if key not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer

        logger.info("텍스트 모델 로드: %s", model_name)
        _MODEL_CACHE[key] = SentenceTransformer(model_name, device=device)
    return _MODEL_CACHE[key]


def build_search_text(df: pd.DataFrame) -> pd.Series:
    """물품명/색상/분류명 등을 결합한 '검색용 텍스트'. Phase 2 에서 만든 text 컬럼이 비어 있으면 다시 만든다."""
    if "text" in df.columns and df["text"].notna().all() and df["text"].astype(str).str.len().gt(0).all():
        return df["text"].astype(str)
    return build_text(df)


def build_query_text(
    query: Optional[str] = None,
    *,
    item_name: Optional[str] = None,
    category: Optional[str] = None,
    color: Optional[str] = None,
    place: Optional[str] = None,
    description: Optional[str] = None,
) -> str:
    """사용자 입력(자유 문장 또는 등록 폼 항목) → 검색 문장.

    색상은 인덱스와 같은 표준 색상명으로 바꿔서 붙인다 (예: '블랙' → '검정').
    """
    parts = [category, item_name]
    if color:
        c = normalize_color(color)
        parts.append(c if c not in (UNKNOWN, "기타") else color)
    parts += [place, description, query]
    return " ".join(str(p).strip() for p in parts if p and str(p).strip())


class TextIndex:
    def __init__(self, store: FaissStore, model_name: str = DEFAULT_TEXT_MODEL):
        self.store = store
        self.model_name = model_name
        self._concepts: Optional[dict[str, dict[int, str]]] = None

    # -- 구축 ---------------------------------------------------------------
    @classmethod
    def build(
        cls,
        df: pd.DataFrame,
        *,
        model_name: str = DEFAULT_TEXT_MODEL,
        batch_size: int = 64,
        device: Optional[str] = None,
    ) -> "TextIndex":
        """모든 행(사진 유무 무관)을 텍스트 인덱스에 넣는다."""
        df = df.reset_index(drop=True).copy()
        df["text"] = build_search_text(df)
        df = df[df["text"].str.len() > 0].reset_index(drop=True)

        model = get_text_model(model_name, device)
        t0 = time.time()
        vecs = model.encode(
            df["text"].tolist(), batch_size=batch_size, show_progress_bar=True,
            convert_to_numpy=True, normalize_embeddings=True,
        )
        logger.info("텍스트 임베딩 %d건 완료 (%.1fs, dim=%d)", len(df), time.time() - t0, vecs.shape[1])

        store = FaissStore.from_vectors(vecs, df, {"kind": "text", "model_name": model_name})
        return cls(store, model_name)

    def save(self, directory: str | Path) -> Path:
        return self.store.save(directory)

    @classmethod
    def load(cls, directory: str | Path) -> "TextIndex":
        store = FaissStore.load(directory)
        return cls(store, store.config["model_name"])

    # -- 검색 ---------------------------------------------------------------
    def encode_query(self, text: str) -> np.ndarray:
        model = get_text_model(self.model_name)
        return model.encode([text], convert_to_numpy=True, normalize_embeddings=True)[0]

    def _concept_positions(self) -> dict[str, dict[int, tuple[set[str], bool]]]:
        """개념 → {행 위치: (일치한 표현들, 물품명 본문에서 일치했는지)}.

        '가방(지갑 및 텀블러 등 물품 소지)' 처럼 괄호 안은 '내용물 설명'인 경우가 많아,
        괄호 밖(본문) 일치와 괄호 안에서만 일치를 구분한다.
        동의어 사전이 바뀌어도 인덱스를 다시 만들 필요 없도록 로드 후 계산한다.
        """
        if self._concepts is None:
            m = self.store.meta
            name = m["item_name"].fillna("").astype(str)
            head = name.str.replace(r"\([^)]*\)|\[[^\]]*\]", " ", regex=True) + " " + m["category_sub"].fillna("").astype(str)
            cols = [c for c in ("item_name", "category_sub", "title", "keywords") if c in m.columns]
            full = m[cols].fillna("").astype(str).agg(" ".join, axis=1)
            out: dict[str, dict[int, tuple[set[str], bool]]] = {}
            for pos, (h, f) in enumerate(zip(head, full)):
                head_c = find_concept_terms(h)
                for concept, terms in find_concept_terms(f).items():
                    out.setdefault(concept, {})[pos] = (head_c.get(concept, terms), concept in head_c)
            self._concepts = out
        return self._concepts

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[dict] = None,
        *,
        hybrid: bool = True,
        expand: bool = False,
        w_concept: float = W_CONCEPT,
        w_color: float = W_COLOR,
        w_exact: float = W_EXACT,
        candidates: int = 100,
    ) -> list[dict]:
        """검색어 → 상위 top_k 결과.

        hybrid=False : 순수 의미 검색 (score = 코사인 유사도)
        hybrid=True  : 동의어 사전 반영
            - expand  : 검색어에 같은 개념의 동의어를 붙여 임베딩 ("물병" → "물병 텀블러 물통 보온병").
                        기본 False - 평가에서 임베딩이 첫 동의어 쪽으로 쏠려 "물병" 물품이 "텀블러" 아래로 밀렸다.
            - 후보    : 의미 검색 상위 + '같은 개념의 습득물' 중 의미 유사도 상위 (FAISS IDSelector 로 그 안에서만 검색)
            - 점수    : 의미 유사도 + w_concept(개념 일치) + w_color(검색어 색상과 일치)
        결과에 similarity(의미 유사도), bonus(가산점), matched(일치한 동의어)를 함께 담는다.
        """
        query = (query or "").strip()
        if not query:
            raise ValueError("검색어가 비어 있습니다.")
        if not hybrid:
            return self.store.search(self.encode_query(query), top_k=top_k, filters=filters)

        q_text, q_concepts = expand_query(query) if expand else (query, find_concepts(query))
        q_colors = detect_colors(query)
        qv = self.encode_query(q_text)
        meta = self.store.meta

        allowed = np.flatnonzero(filter_mask(meta, **filters)) if filters else None
        n_cand = max(candidates, top_k * 5)
        sims: dict[int, float] = {}
        s, p = self.store.search_ids(qv, n_cand, allowed)
        sims.update(zip(p.tolist(), s.tolist()))

        cpos = self._concept_positions()
        matched: dict[int, set[str]] = {}
        concept_bonus: dict[int, float] = {}
        if q_concepts:
            pool, exact = set(), set()
            for c, q_term in q_concepts.items():
                for pos, (terms, in_head) in cpos.get(c, {}).items():
                    pool.add(pos)
                    matched.setdefault(pos, set()).update(terms)
                    # 본문 일치는 전부, 괄호 안(내용물 설명)에서만 일치는 절반
                    b = w_concept * (1.0 if in_head else 0.5)
                    # 검색어와 같은 표현이면 추가 (예: '반지갑' 검색 → '카드지갑'보다 '반지갑' 우선)
                    if in_head and q_term in terms:
                        b += w_exact
                        exact.add(pos)
                    concept_bonus[pos] = max(concept_bonus.get(pos, 0.0), b)
            # 개념 후보(동의어 일치) 중 의미 유사도 상위 + 검색어와 같은 표현인 물품은 순위와 관계없이 후보에 넣는다
            # ('가방' 개념은 수백 건이라, '배낭' 이 의미 유사도 상위 100 밖으로 밀리는 경우가 있었음)
            for group, k in ((pool, n_cand), (exact, max(n_cand, len(exact)))):
                arr = np.fromiter(group, dtype="int64")
                if allowed is not None:
                    arr = np.intersect1d(arr, allowed)
                s, p = self.store.search_ids(qv, k, arr)
                sims.update(zip(p.tolist(), s.tolist()))

        colors = meta["color"].to_numpy()
        scored = []
        for pos, sim in sims.items():
            bonus = concept_bonus.get(pos, 0.0) + (w_color if q_colors and colors[pos] in q_colors else 0.0)
            scored.append((sim + bonus, sim, bonus, pos))
        scored.sort(key=lambda x: -x[0])
        scored = scored[:top_k]

        results = format_results(meta, [x[3] for x in scored], [x[0] for x in scored])
        for r, (_, sim, bonus, pos) in zip(results, scored):
            r["similarity"] = round(sim, 4)
            r["bonus"] = round(bonus, 4)
            r["matched"] = sorted(matched.get(pos, []))
        return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Find you 텍스트 인덱스")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--data", default="data/processed/cleaned.csv")
    b.add_argument("--out", default="models/text_index")
    b.add_argument("--model", default=DEFAULT_TEXT_MODEL)
    b.add_argument("--batch-size", type=int, default=64)

    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("--index", default="models/text_index")
    s.add_argument("-k", "--top-k", type=int, default=5)
    s.add_argument("--record-type", choices=["found", "lost"])
    s.add_argument("--color")
    s.add_argument("--region")
    s.add_argument("--date-from")
    s.add_argument("--date-to")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.cmd == "build":
        idx = TextIndex.build(load_unified(args.data), model_name=args.model, batch_size=args.batch_size)
        print(f"텍스트 인덱스 {idx.store.index.ntotal}건 → {idx.save(args.out)}")
    else:
        filters = {k: v for k, v in dict(record_type=args.record_type, color=args.color, region=args.region,
                                         date_from=args.date_from, date_to=args.date_to).items() if v}
        idx = TextIndex.load(args.index)
        for r in idx.search(args.query, args.top_k, filters or None):
            print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
