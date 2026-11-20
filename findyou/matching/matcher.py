"""
분실물 등록 → 사진 분석 → 습득물 매칭

    from findyou.matching.matcher import load_matcher
    m = load_matcher()                                   # 서버 시작 시 한 번
    report = m.analyze_report(photo=사진, text="지하철에서 우산 잃어버렸어요", lost_date="2026-11-03")
    report["auto_fill"]      # {'item_type': '우산', 'category': '기타물품', 'color': '검정', ...} → 등록 화면 자동 입력
    report["photo"]["description"]   # "검정색 장우산으로 보입니다."
    result = m.match(report, top_k=10)
    result["matches"]        # 점수순 습득물 + 일치 이유
    result["by_type"]        # {'우산': 8, '가방': 2} 종류별 묶음

1) 분실물 분석 (analyze_report)
    - 사진: 물품 종류·세부 종류·색상·재질·무늬 + 자연어 설명 (describer)
    - 설명글: 동의어 사전으로 물품 종류, 색상 단어 추출
    - 최종 값 결정 순서: 사용자가 직접 고른 값 > 설명글 > 사진 분석
      (어디서 왔는지 report["sources"] 에 남겨, 화면에서 '사진으로 추정됨' 같이 표시 가능)

2) 습득물 쪽 종류 (로드 시)
    - 물품명에서 동의어 사전으로 찾은 종류 (예: '장우산(검정)' → 우산)
    - 없으면 사진 분석 종류 (확신도 낮음 제외)
    → 같은 종류끼리 묶어 '겹치는 물품'을 종류별로 구별

3) 매칭 점수 (match)
    글 유사도와 사진 유사도는 값의 범위가 달라서(관련 있는 글 ≈0.4~0.7, 사진 ≈0.75~0.9) 그대로 더하면
    사진이 있는 물품만 유리해진다. 그래서 각각 '아무 물품끼리 비교했을 때의 분포'로 표준화(z-점수)한 뒤
    평균을 내고, 종류·색상 일치 가산점을 더한다.
        점수 = 평균(z_글, z_사진) + 1.0×[종류 일치] + 0.5×[색상 일치]
    날짜: 분실일 하루 전 ~ 60일 후에 습득된 물품만 (습득일이 분실일보다 앞설 수는 없으므로)
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd

from findyou.data.normalize import UNKNOWN, normalize_color
from findyou.matching.analyzer import ITEM_TYPES, PhotoAnalyzer
from findyou.matching.describer import CONCEPT_TO_TYPE, PhotoDescriber
from findyou.matching.image_index import ImageIndex, ImageInput, load_image
from findyou.matching.synonyms import detect_colors, find_concepts
from findyou.matching.text_index import TextIndex

TYPE_TO_CATEGORY = {t[0]: t[1] for t in ITEM_TYPES}

W_TYPE = 1.0          # 종류 일치 가산점 (z 단위)
W_COLOR = 0.5         # 색상 일치 가산점
DATE_BEFORE_DAYS = 1  # 분실일 하루 전 습득까지 허용 (신고 날짜 착오 대비)
DATE_AFTER_DAYS = 60


def _type_from_text(text: str) -> Optional[str]:
    for c in find_concepts(text or ""):
        if c in CONCEPT_TO_TYPE:
            return CONCEPT_TO_TYPE[c]
    return None


class LostItemMatcher:
    def __init__(self, text_index: TextIndex, analyzer: PhotoAnalyzer, describer: PhotoDescriber,
                 photo_desc_path: str | Path = "data/processed/photo_descriptions.csv", seed: int = 0):
        self.t = text_index
        self.a = analyzer
        self.d = describer
        tmeta = text_index.store.meta
        self.meta = tmeta
        self._tvecs = text_index.store.index.reconstruct_n(0, text_index.store.index.ntotal)
        imeta = analyzer.index.store.meta
        self._ivecs = analyzer.index.store.index.reconstruct_n(0, analyzer.index.store.index.ntotal)
        self._ipos = {iid: i for i, iid in enumerate(imeta["item_id"])}
        self._tpos = {iid: i for i, iid in enumerate(tmeta["item_id"])}

        # -- 습득물 종류 (물품명 → 없으면 사진) --------------------------------
        desc = pd.read_csv(photo_desc_path) if Path(photo_desc_path).exists() else pd.DataFrame(columns=["item_id"])
        desc = desc.set_index("item_id")
        names = tmeta["item_name"].fillna("") + " " + tmeta["category_sub"].fillna("")
        types, srcs, pdesc = [], [], []
        for iid, n in zip(tmeta["item_id"], names):
            t = _type_from_text(n)
            src = "물품명"
            row = desc.loc[iid] if iid in desc.index else None
            if t is None and row is not None and row["confidence"] != "낮음":
                t, src = row["item_type"], "사진"
            types.append(t)
            srcs.append(src if t else None)
            pdesc.append(row["description"] if row is not None else None)
        self.found_type = np.array(types, dtype=object)
        self.found_type_src = np.array(srcs, dtype=object)
        self.found_photo_desc = np.array(pdesc, dtype=object)

        # -- 유사도 분포 (z-점수 표준화용): 무작위 물품끼리 비교한 값의 평균·표준편차 ----
        rng = np.random.default_rng(seed)
        self.t_mu, self.t_sd = self._background(self._tvecs, rng)
        self.i_mu, self.i_sd = self._background(self._ivecs, rng)

    @staticmethod
    def _background(vecs: np.ndarray, rng, n: int = 300) -> tuple[float, float]:
        q = vecs[rng.choice(len(vecs), min(n, len(vecs)), replace=False)]
        s = (q @ vecs.T).ravel()
        s = s[s < 0.999]  # 자기 자신 제외
        return float(s.mean()), float(s.std())

    # ------------------------------------------------------------------
    # 1) 분실물 분석
    # ------------------------------------------------------------------
    def analyze_report(self, *, photo: Optional[ImageInput] = None, text: Optional[str] = None,
                       lost_date: Optional[str] = None, place: Optional[str] = None,
                       item_type: Optional[str] = None, color: Optional[str] = None) -> dict:
        """분실물 등록 정보 → 분석 결과 + 등록 화면 자동 입력값.

        item_type, color 는 사용자가 등록 화면에서 직접 고른 값 (있으면 최우선).
        """
        text = (text or "").strip()
        report: dict = {"text": text, "lost_date": lost_date, "place": place, "photo": None}
        vec = None
        if photo is not None:
            img = load_image(photo)
            vec = self.a.index.encode_image(img)
            an = self.a.analyze_vector(vec, img=img)
            report["photo"] = self.d.describe_vector(vec, an)
            report["_photo_img"] = img
        report["_photo_vec"] = vec

        text_type = _type_from_text(text)
        text_colors = sorted(detect_colors(text))
        ph = report["photo"]

        sources = {}
        if item_type:
            t, sources["item_type"] = item_type, "직접 선택"
        elif text_type:
            t, sources["item_type"] = text_type, "설명글"
        elif ph and ph["confidence"] != "낮음":
            t, sources["item_type"] = ph["item_type"], "사진 분석"
        else:
            t = None
        if color:
            c, sources["color"] = normalize_color(color), "직접 선택"
        elif text_colors:
            c, sources["color"] = text_colors[0], "설명글"
        elif ph and ph["color_p"] >= 0.35:
            c, sources["color"] = ph["color"], "사진 분석"
        else:
            c = None
        cat = TYPE_TO_CATEGORY.get(t) if t else (ph["category"] if ph else None)
        if cat:
            sources["category"] = sources.get("item_type", "사진 분석")

        report["auto_fill"] = {
            "item_type": t, "category": cat, "color": c,
            "subtype": ph["subtype"] if ph and ph["item_type"] == t and ph["subtype_p"] >= 0.5 else None,
            "description": ph["description"] if ph else None,
        }
        report["sources"] = sources
        # 검색 문장: 사용자 설명 + 사진 요약 ("검정색 장우산")
        report["query_text"] = " ".join(x for x in [text, ph["short"] if ph else None] if x)
        return report

    # ------------------------------------------------------------------
    # 2) 매칭
    # ------------------------------------------------------------------
    def match(self, report: dict, top_k: int = 10, *, candidates: int = 150,
              use_type: bool = True, use_color: bool = True) -> dict:
        filters = {"record_type": "found"}
        if report.get("lost_date"):
            d = pd.Timestamp(report["lost_date"])
            filters["date_from"] = (d - timedelta(days=DATE_BEFORE_DAYS)).strftime("%Y-%m-%d")
            filters["date_to"] = (d + timedelta(days=DATE_AFTER_DAYS)).strftime("%Y-%m-%d")

        ids: set[str] = set()
        qtext = report.get("query_text") or ""
        tq = None
        if qtext:
            tq = self.t.encode_query(qtext)
            ids.update(r["item_id"] for r in self.t.search(qtext, top_k=candidates, filters=filters))
        pv = report.get("_photo_vec")
        if pv is not None:
            ids.update(r["item_id"] for r in self.a.index.store.search(pv, top_k=candidates, filters=filters))
        if not ids:
            return {"matches": [], "by_type": {}, "filters": filters}

        want_t = report["auto_fill"]["item_type"] if use_type else None
        want_c = report["auto_fill"]["color"] if use_color else None
        rows = []
        for iid in ids:
            tp = self._tpos.get(iid)
            if tp is None:
                continue
            zs, reasons = [], []
            t_sim = i_sim = None
            if tq is not None:
                t_sim = float(self._tvecs[tp] @ tq)
                zs.append((t_sim - self.t_mu) / self.t_sd)
            ip = self._ipos.get(iid)
            if pv is not None and ip is not None:
                i_sim = float(self._ivecs[ip] @ pv)
                zs.append((i_sim - self.i_mu) / self.i_sd)
                reasons.append(f"사진 유사도 {i_sim:.2f}")
            if t_sim is not None:
                reasons.insert(0, f"글 유사도 {t_sim:.2f}")
            base = float(np.mean(zs))
            ftype = self.found_type[tp]
            bonus = 0.0
            if want_t and ftype == want_t:
                bonus += W_TYPE
                reasons.append(f"종류 일치({ftype}, {self.found_type_src[tp]} 기준)")
            fcolor = self.meta.at[tp, "color"]
            if want_c and fcolor == want_c:
                bonus += W_COLOR
                reasons.append(f"색상 일치({fcolor})")
            rows.append((base + bonus, base, bonus, tp, t_sim, i_sim, reasons))

        rows.sort(key=lambda x: -x[0])
        out = []
        for rank, (score, base, bonus, tp, t_sim, i_sim, reasons) in enumerate(rows[:top_k], 1):
            m = self.meta.iloc[tp]
            out.append({
                "rank": rank, "score": round(score, 3), "base": round(base, 3), "bonus": round(bonus, 3),
                "text_sim": None if t_sim is None else round(t_sim, 4),
                "image_sim": None if i_sim is None else round(i_sim, 4),
                "item_id": m["item_id"], "item_name": m["item_name"], "item_type": self.found_type[tp],
                "category_main": m["category_main"], "color": m["color"],
                "date": None if pd.isna(m["date"]) else pd.Timestamp(m["date"]).strftime("%Y-%m-%d"),
                "place": m["place"], "image_url": m["image_url"], "has_image": bool(m["has_image"]),
                "photo_description": self.found_photo_desc[tp], "reasons": reasons,
            })
        by_type = pd.Series([r["item_type"] or "종류 미상" for r in out]).value_counts().to_dict() if out else {}
        return {"matches": out, "by_type": by_type, "filters": filters, "n_candidates": len(rows)}


# ---------------------------------------------------------------------------
# 분실물 등록 저장소 (데모용 로컬 파일. 실제 서비스에서는 팀원 A 의 DB 에 저장)
# ---------------------------------------------------------------------------
class LostReportStore:
    def __init__(self, root: str | Path = "data/lost_reports"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.file = self.root / "reports.jsonl"

    def register(self, report: dict, contact: Optional[str] = None) -> str:
        """분석 결과까지 포함해 저장하고 lost_id 를 돌려준다. 사진은 jpg, 벡터는 리스트로 저장."""
        lost_id = "lost:" + uuid.uuid4().hex[:10]
        photo_path = None
        if report.get("_photo_img") is not None:
            photo_path = (self.root / f"{lost_id.split(':')[1]}.jpg").as_posix()
            cv2.imencode(".jpg", report["_photo_img"])[1].tofile(photo_path)
        rec = {
            "lost_id": lost_id, "registered_at": datetime.now().isoformat(timespec="seconds"),
            "text": report.get("text"), "lost_date": report.get("lost_date"), "place": report.get("place"),
            "contact": contact, "photo_path": photo_path,
            "auto_fill": report.get("auto_fill"), "sources": report.get("sources"),
            "photo_analysis": report.get("photo"), "query_text": report.get("query_text"),
            "photo_vector": None if report.get("_photo_vec") is None else [round(float(x), 6) for x in report["_photo_vec"]],
        }
        with open(self.file, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return lost_id

    def all(self) -> list[dict]:
        if not self.file.exists():
            return []
        with open(self.file, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def to_report(self, rec: dict) -> dict:
        """저장된 등록 정보 → match() 에 넣을 수 있는 형태 (새 습득물이 들어왔을 때 다시 매칭할 때 사용)."""
        return {**rec, "photo": rec.get("photo_analysis"),
                "_photo_vec": None if rec.get("photo_vector") is None else np.array(rec["photo_vector"], np.float32)}


def load_matcher(text_index_dir: str = "models/text_index", image_index_dir: str = "models/image_index") -> LostItemMatcher:
    """서버 시작 시 한 번 호출 (모델 로드 포함 20~40초)."""
    analyzer = PhotoAnalyzer(ImageIndex.load(image_index_dir))
    return LostItemMatcher(TextIndex.load(text_index_dir), analyzer, PhotoDescriber(analyzer))
