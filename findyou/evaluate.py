"""
매칭 성능 평가 - 키워드 검색 vs AI 검색

    python -m findyou.evaluate                 # data/export/eval_cases.json 으로 평가
    python -m findyou.evaluate --save-thresholds   # 정한 '일치 없음' 기준 점수를 models/thresholds.json 에 저장

비교하는 방법
    keyword        게시판식 키워드 검색: 검색어 단어가 물품명·분류·색상·장소에 몇 개 들어 있는지 (같으면 최신순)
    ai_text_sem    AI 텍스트 검색 (의미 유사도만)
    ai_text        AI 텍스트 검색 (의미 유사도 + 동의어·색상 가산점)
    *_date         위 방법 + 분실일 기준 습득일 필터 (분실일 -3일 ~ +7일, 실제 신고 양식에 분실일이 있음)
    ai_image       AI 사진 검색 (사진 분석으로 재정렬)
    ai_fusion      AI 글 + 사진 결합 (사진 점수 + 0.3 × 글 유사도)

지표
    Top-1 / Top-3   정답 습득물이 1위 / 3위 안에 든 비율 (재등록 등 같은 물건으로 표시된 ID 중 하나면 정답)
    MRR             정답 순위의 역수 평균
    오추천률         '정답 없음' 사례에서 '일치하는 습득물이 있다'고 추천해 버린 비율
    정답 추천률       '정답 있음' 사례에서 추천했고 정답이 3위 안에 든 비율
    비슷한 물건 역전   같은 대분류·색상의 다른 물건(hard negative)이 정답보다 위에 온 비율

'일치 없음' 기준 점수는 사례 절반(보정용)에서 정하고 나머지 절반(시험용)에서 측정한다 (같은 데이터로 정하고 재면 과대평가).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from findyou.engine import MatchingEngine

logger = logging.getLogger(__name__)

EXPORT_DIR = Path("data/export")
K = 50  # 정답 순위를 찾을 범위

_STOP = {"잃어버렸어요", "잃어버렸습니다", "분실했어요", "분실했습니다", "찾아요", "찾고", "있어요", "근처에서", "것",
         "같아요", "잃어버린", "색은", "이에요", "에서", "에"}
_JOSA = re.compile(r"(에서|에|을|를|이|가|은|는|이에요|예요|색은)$")


def keyword_tokens(q: str) -> list[str]:
    toks = []
    for t in re.split(r"[\s,.()]+", q or ""):
        if not t or re.fullmatch(r"\d+(월|일)?", t) or t in _STOP:
            continue
        t = _JOSA.sub("", t)
        if len(t) >= 2 and t not in _STOP:
            toks.append(t)
    return toks


class KeywordSearch:
    """비교 기준: 일반 게시판 검색처럼 단어 포함 여부만 본다 (동의어·의미 없음)."""

    def __init__(self, meta: pd.DataFrame):
        self.meta = meta
        cols = [c for c in ("item_name", "category_main", "category_sub", "color", "color_raw", "building", "place") if c in meta]
        self.text = meta[cols].fillna("").astype(str).agg(" ".join, axis=1).str.replace(" ", "", regex=False)
        self.order = pd.to_datetime(meta["date"], errors="coerce").rank(ascending=False, method="first").fillna(1e9)

    def date_mask(self, lo, hi) -> np.ndarray:
        d = pd.to_datetime(self.meta["date"], errors="coerce")
        return ((d >= lo) & (d <= hi)).to_numpy()

    def search(self, q: str, active: np.ndarray, top_k: int = K):
        toks = keyword_tokens(q)
        if not toks:
            return [], 0.0
        score = sum(self.text.str.contains(re.escape(t), regex=True).astype(int) for t in toks).to_numpy()
        score = np.where(active, score, -1)
        order = np.lexsort((self.order.to_numpy(), -score))[:top_k]
        order = [i for i in order if score[i] > 0]
        return [self.meta.at[i, "item_id"] for i in order], float(score[order[0]] / len(toks)) if order else 0.0


def _rank(ids: list[str], answers: list[str]) -> int | None:
    for i, iid in enumerate(ids, 1):
        if iid in answers:
            return i
    return None


def run(export_dir: Path = EXPORT_DIR, model_dir: str = "models") -> pd.DataFrame:
    cases = json.loads((export_dir / "eval_cases.json").read_text(encoding="utf-8"))["cases"]
    eng = MatchingEngine.load(model_dir)
    tmeta = eng.text.store.meta
    kw = KeywordSearch(tmeta)
    rows = []
    t0 = time.time()
    for n, c in enumerate(cases, 1):
        q, ans, neg = c["query"], c["answer_item_ids"], set(c["hard_negatives"])
        if c["exclude_item_ids"]:
            eng.mark_returned(c["exclude_item_ids"])
        try:
            img = str(export_dir / q["image"]) if q["image"] else None
            text = q["text"]
            found = tmeta["record_type"].eq("found").to_numpy() & tmeta["active"].to_numpy(bool)
            out = {}
            lo = hi = None
            if q.get("lost_date"):  # 실제 신고 양식의 '분실일'. 습득일이 분실일 -3일 ~ +7일인 것만 후보로
                d = pd.Timestamp(q["lost_date"])
                lo, hi = d - pd.Timedelta(days=3), d + pd.Timedelta(days=7)
            date_f = {"date_from": lo, "date_to": hi} if lo is not None else {}
            if text:
                out["keyword"] = kw.search(text, found)
                if lo is not None:
                    out["keyword_date"] = kw.search(text, found & kw.date_mask(lo, hi))
                r = eng.text.search(text, top_k=K, filters={"record_type": "found"}, hybrid=False)
                out["ai_text_sem"] = ([x["item_id"] for x in r], r[0]["score"] if r else 0.0)
                r = eng.text.search(text, top_k=K, filters={"record_type": "found"})
                out["ai_text"] = ([x["item_id"] for x in r], r[0]["score"] if r else 0.0)
                if lo is not None:
                    r = eng.text.search(text, top_k=K, filters={"record_type": "found", **date_f})
                    out["ai_text_date"] = ([x["item_id"] for x in r], r[0]["score"] if r else 0.0)
            if img:
                an, r = eng.analyzer.search(img, top_k=K, filters={"record_type": "found"})
                out["ai_image"] = ([x["item_id"] for x in r], r[0]["similarity"] if r else 0.0)
            if text and img:
                res = eng.search(text=text, image=img, top_k=K)
                out["ai_fusion"] = ([x["item_id"] for x in res["results"]], res["best_score"])
            for method, (ids, best) in out.items():
                rk = _rank(ids, ans) if ans else None
                neg_above = bool(ans) and any(i in neg for i in (ids[: rk - 1] if rk else ids[:3]))
                rows.append({"case_id": c["case_id"], "type": c["type"], "method": method, "answerable": bool(ans),
                             "rank": rk, "best": best, "neg_above": neg_above,
                             "split": "calib" if int(c["case_id"][1:]) % 2 == 0 else "test"})
        finally:
            if c["exclude_item_ids"]:
                eng.mark_active(c["exclude_item_ids"])
        if n % 50 == 0:
            logger.info("  %d/%d (%.0fs)", n, len(cases), time.time() - t0)
    return pd.DataFrame(rows)


def _decide(best, th):
    return best >= th


RETAIN = 0.9


def calibrate(df: pd.DataFrame, retain: float = RETAIN) -> dict:
    """보정용 절반에서 '정답을 3위 안에 맞힌 사례'의 retain(90%)가 계속 추천되도록 기준 점수를 정한다.

    (정답추천률과 오추천률의 평균을 최대화하는 방식은, 텍스트처럼 정답률이 낮은 방법에서
     '아무것도 추천하지 않음'이 최선이 되어 오추천률 0% 라는 의미 없는 결과가 나왔다)
    """
    th = {}
    cal = df[(df["split"] == "calib") & df["answerable"] & df["rank"].notna() & (df["rank"] <= 3)]
    for method, g in cal.groupby("method"):
        th[method] = float(np.quantile(g["best"].astype(float), 1 - retain))
    return th


def summarize(df: pd.DataFrame, th: dict) -> pd.DataFrame:
    out = []
    test = df[df["split"] == "test"]
    for (ctype, method), g in df.groupby(["type", "method"]):
        pos = g[g["answerable"]]
        row = {"사례": ctype, "방법": method, "n": len(g)}
        if len(pos):
            r = pos["rank"]
            row.update({"Top-1": (r == 1).mean(), "Top-3": (r <= 3).mean(),
                        "MRR": r.map(lambda x: 1 / x if (x and x == x) else 0).mean(), "비슷한물건역전": pos["neg_above"].mean()})
        gt = test[(test["type"] == ctype) & (test["method"] == method)]
        if method in th and len(gt):
            p, n = gt[gt["answerable"]], gt[~gt["answerable"]]
            if len(p):
                row["정답추천률(시험)"] = np.mean([(r is not None and r <= 3) and _decide(b, th[method]) for r, b in zip(p["rank"], p["best"])])
            if len(n):
                row["오추천률(시험)"] = np.mean([_decide(b, th[method]) for b in n["best"]])
        out.append(row)
    return pd.DataFrame(out)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--export", default=str(EXPORT_DIR))
    p.add_argument("--models", default="models")
    p.add_argument("--save-thresholds", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    df = run(Path(args.export), args.models)
    th = calibrate(df)
    summ = summarize(df, th)
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string(index=False))
    print("\n추천 기준 점수:", {k: round(float(v), 3) for k, v in th.items()})

    out = Path(args.export)
    df.to_csv(out / "eval_raw.csv", index=False, encoding="utf-8-sig")
    summ.to_csv(out / "eval_summary.csv", index=False, encoding="utf-8-sig")
    if args.save_thresholds:
        thr = {"text": float(th.get("ai_text", 0.55)), "image": float(th.get("ai_image", 0.75)),
               "fusion": float(th.get("ai_fusion", 0.95))}
        Path(args.models, "thresholds.json").write_text(json.dumps(thr, indent=1), encoding="utf-8")
        print("저장:", Path(args.models, "thresholds.json"), thr)


if __name__ == "__main__":
    main()
