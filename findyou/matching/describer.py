"""
사진 설명 생성기 - 사진을 분석해서 "어떤 물건이고 무슨 색인지" 한국어 문장으로 설명한다.

    "검정색 접이식 우산으로 보입니다. 천 재질이고 무늬는 없습니다."
    "정확히 판단하기 어렵지만 회색 또는 은색의 무선이어폰이나 보조배터리로 보입니다."

분석 항목
    물품 종류  CLIP 제로샷(33종) + 이웃 투표 (비슷한 습득물 사진들의 '물품명'에서 동의어 사전으로 찾은 종류)
    세부 종류  종류별 세부 후보 (우산 → 장우산/접이식, 지갑 → 반지갑/장지갑/카드지갑 …) CLIP 제로샷
    색상       analyzer 와 같음 (CLIP 제로샷 + 이웃 투표)
    재질       가죽/천/플라스틱/금속/종이/비닐 CLIP 제로샷 - 확신이 있을 때만 문장에 넣음
    무늬       체크/줄무늬/꽃무늬/캐릭터/로고 CLIP 제로샷 - 확신이 있을 때만 문장에 넣음

문장 표현은 확률에 따라 달라진다
    확신 높음  "~로 보입니다"
    중간       "~로 보이며, ~일 수도 있습니다"
    낮음       "정확히 판단하기 어렵지만 ~나 ~로 보입니다"

사용법
    python -m findyou.matching.describer one 사진.jpg
    python -m findyou.matching.describer build      # 인덱스의 모든 사진 → data/processed/photo_descriptions.csv
    python -m findyou.matching.describer evaluate   # 물품명을 정답 삼아 정확도 측정
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from findyou.matching.analyzer import ITEM_TYPES, PhotoAnalyzer, _softmax
from findyou.matching.image_index import ImageIndex, ImageInput, load_image
from findyou.matching.synonyms import find_concepts

logger = logging.getLogger(__name__)

OUT_PATH = Path("data/processed/photo_descriptions.csv")

# 물품 종류 → 동의어 사전 개념 (이웃 투표와 정확도 평가에서 '물품명'을 정답 라벨로 쓰기 위한 연결)
TYPE_TO_CONCEPT = {
    "우산": "우산", "안경": "안경", "선글라스": "안경", "텀블러": "텀블러", "열쇠": "열쇠", "자동차열쇠": "열쇠",
    "목도리": "목도리", "모자": "모자", "옷": "외투", "장갑": "장갑", "무선이어폰": "이어폰", "헤드폰": "헤드폰",
    "보조배터리": "보조배터리", "충전기": "충전기", "스마트워치": "시계", "태블릿": "태블릿", "노트북": "노트북",
    "휴대폰": "휴대폰", "카드": "카드", "지갑": "지갑", "가방": "가방", "쇼핑백": "쇼핑백", "책": "책",
    "현금": "현금", "전자담배": "전자담배", "화장품": "화장품", "파우치": "화장품", "인형": "인형",
    "신발": "신발", "귀금속": "귀금속", "필통": "필통",
}
CONCEPT_TO_TYPE = {}
for _t, _c in TYPE_TO_CONCEPT.items():
    CONCEPT_TO_TYPE.setdefault(_c, _t)
CONCEPT_TO_TYPE["상의"] = "옷"
CONCEPT_TO_TYPE["하의"] = "옷"
CONCEPT_TO_TYPE["신분증"] = "카드"

# 세부 종류: (한국어, CLIP 표현)
SUBTYPES: dict[str, list[tuple[str, list[str]]]] = {
    "우산": [("장우산", ["a long straight umbrella", "a stick umbrella"]),
            ("접이식 우산", ["a compact folding umbrella", "a short folded umbrella"]),
            ("투명 비닐우산", ["a clear plastic umbrella", "a transparent umbrella"])],
    "지갑": [("반지갑", ["a bifold wallet", "a short folded wallet"]),
            ("장지갑", ["a long wallet", "a long zip wallet"]),
            ("카드지갑", ["a slim card holder", "a card case"]),
            ("동전지갑", ["a small coin purse"])],
    "가방": [("백팩", ["a backpack"]), ("숄더백", ["a shoulder bag", "a handbag"]),
            ("토트백", ["a tote bag", "an eco bag"]), ("크로스백", ["a crossbody bag", "a messenger bag"]),
            ("캐리어", ["a suitcase", "a rolling luggage"]), ("파우치형 가방", ["a small pouch bag"])],
    "무선이어폰": [("이어폰 충전 케이스", ["an earbuds charging case", "an airpods case"]),
              ("이어폰 한쪽", ["a single wireless earbud"])],
    "모자": [("야구모자", ["a baseball cap"]), ("비니", ["a knitted beanie"]), ("버킷햇", ["a bucket hat"])],
    "옷": [("패딩", ["a puffer jacket", "a padded coat"]), ("코트", ["a long wool coat"]),
          ("후드티", ["a hoodie"]), ("니트", ["a knit sweater"]), ("셔츠", ["a shirt"]), ("바지", ["pants", "trousers"])],
    "휴대폰": [("아이폰", ["an iphone"]), ("갤럭시 휴대폰", ["a samsung galaxy phone"]), ("폴더블폰", ["a foldable flip phone"])],
    "카드": [("신용·체크카드", ["a credit card", "a bank card"]), ("교통카드", ["a transportation card", "a t-money card"]),
            ("신분증", ["an id card", "a driver's license", "a student id card"])],
    "열쇠": [("열쇠", ["a metal key", "a bunch of keys"]), ("열쇠고리", ["a keychain"])],
    "텀블러": [("텀블러", ["a tumbler with a lid"]), ("물병", ["a plastic water bottle"]), ("보온병", ["a thermos flask"])],
}

MATERIALS = [("가죽", ["leather"]), ("천", ["fabric", "cloth"]), ("플라스틱", ["plastic"]),
             ("금속", ["metal"]), ("종이", ["paper"]), ("비닐", ["vinyl", "a plastic bag material"])]
PATTERNS = [("무늬 없음", ["plain solid color", "no pattern"]), ("체크무늬", ["plaid", "checkered pattern"]),
            ("줄무늬", ["striped pattern"]), ("꽃무늬", ["floral pattern"]),
            ("캐릭터 그림", ["a cartoon character print"]), ("로고·글자", ["a brand logo", "printed text"])]

# 색상 → 문장용 표현
COLOR_WORD = {"검정": "검정색", "흰색": "흰색", "회색": "회색", "빨강": "빨간색", "주황": "주황색", "노랑": "노란색",
              "초록": "초록색", "파랑": "파란색", "하늘": "하늘색", "남색": "남색", "보라": "보라색", "분홍": "분홍색",
              "갈색": "갈색", "베이지": "베이지색", "카키": "카키색", "금색": "금색", "은색": "은색"}

TYPE_KNN_WEIGHT = 0.75     # 물품 종류: 이웃 투표 비율. 사진 2,959장 평가: 제로샷만 64% → 0.75 혼합 80% (3위 안 92%)
CONF_HIGH, CONF_MID = 0.6, 0.35
ATTR_MIN = 0.6             # 재질/무늬는 이 확률 이상일 때만 문장에 넣는다 (정답 라벨이 없어 보수적으로)


# ---------------------------------------------------------------------------
# 한국어 조사
# ---------------------------------------------------------------------------
def _has_batchim(word: str) -> Optional[int]:
    """마지막 글자의 받침 (없으면 0, 한글이 아니면 None)."""
    ch = word.strip()[-1:] if word.strip() else ""
    if not ch or not ("가" <= ch <= "힣"):
        return None
    return (ord(ch) - 0xAC00) % 28


def josa(word: str, pair: str) -> str:
    """word + 알맞은 조사. pair: '으로/로', '이/가', '은/는', '과/와', '이나/나'"""
    with_b, without_b = pair.split("/")
    b = _has_batchim(word)
    if pair == "으로/로":
        return word + ("로" if b in (0, 8, None) else "으로")  # ㄹ받침(8)도 '로'
    return word + (with_b if b else without_b)


# ---------------------------------------------------------------------------
# 설명기
# ---------------------------------------------------------------------------
class PhotoDescriber:
    def __init__(self, analyzer: PhotoAnalyzer, *, type_knn_weight: float = TYPE_KNN_WEIGHT):
        self.a = analyzer
        self.type_knn_weight = type_knn_weight
        enc = analyzer._text_vec
        self.sub_vecs = {t: np.stack([enc([f"a photo of {p}." for p in prompts]) for _, prompts in subs])
                         for t, subs in SUBTYPES.items()}
        self.mat_vecs = np.stack([enc([f"an object made of {p}." for p in ps]) for _, ps in MATERIALS])
        self.pat_vecs = np.stack([enc([f"an object with {p}." for p in ps]) for _, ps in PATTERNS])

        # 이웃 투표용 라벨: 인덱스 사진마다 물품명에서 찾은 '물품 종류'
        meta = analyzer.index.store.meta
        names = meta["item_name"].fillna("").astype(str) + " " + meta["category_sub"].fillna("").astype(str)
        tidx = {t: i for i, t in enumerate(analyzer.type_names)}
        labels = []
        for n in names:
            cs = find_concepts(n)
            t = next((CONCEPT_TO_TYPE[c] for c in cs if c in CONCEPT_TO_TYPE), None)
            labels.append(float(tidx[t]) if t in tidx else np.nan)
        self._meta_type_idx = np.array(labels)

    # -- 확률 ---------------------------------------------------------------
    def type_probs(self, vec: np.ndarray, pairs) -> np.ndarray:
        zs = self.a.zeroshot_type_probs(vec)
        knn = self.a._vote(pairs, self._meta_type_idx, len(self.a.type_names))
        has_knn = not np.allclose(knn, knn[0])  # 이웃 중 라벨 있는 사진이 하나도 없으면 균등 → 제로샷만
        w = self.type_knn_weight if has_knn else 0.0
        p = (1 - w) * zs + w * knn
        return p / p.sum()

    @staticmethod
    def _probs(vecs: np.ndarray, vec: np.ndarray, scale: float = 50.0) -> np.ndarray:
        return _softmax(vecs @ vec, scale=scale)

    # -- 공개 API -----------------------------------------------------------
    def describe_vector(self, vec: np.ndarray, analysis: Optional[dict] = None,
                        exclude: Optional[int] = None) -> dict:
        an = analysis or self.a.analyze_vector(vec, exclude=exclude)
        pairs = an["_pairs"]
        tp = self.type_probs(vec, pairs)
        order = np.argsort(-tp)
        t1, t2 = self.a.type_names[order[0]], self.a.type_names[order[1]]
        p1, p2 = float(tp[order[0]]), float(tp[order[1]])

        sub, sub_p = None, 0.0
        if t1 in SUBTYPES:
            sp = self._probs(self.sub_vecs[t1], vec)
            j = int(sp.argmax())
            sub, sub_p = SUBTYPES[t1][j][0], float(sp[j])

        (c1, cp1), (c2, cp2) = an["color"][0], an["color"][1]
        mp = self._probs(self.mat_vecs, vec)
        pp = self._probs(self.pat_vecs, vec)
        mat, mat_p = MATERIALS[int(mp.argmax())][0], float(mp.max())
        pat, pat_p = PATTERNS[int(pp.argmax())][0], float(pp.max())

        # -- 문장 만들기 ------------------------------------------------------
        color_txt = COLOR_WORD.get(c1, c1)
        if cp1 - cp2 < 0.15:  # 두 색이 비슷하게 나오면 둘 다 말한다
            color_txt = f"{COLOR_WORD.get(c1, c1)} 또는 {COLOR_WORD.get(c2, c2)}"
        name = sub if (sub and sub_p >= 0.5) else t1
        if name == "옷" and sub:
            name = sub if sub_p >= 0.4 else "옷"

        if p1 >= CONF_HIGH:
            main = f"{color_txt} {josa(name, '으로/로')} 보입니다."
        elif p1 >= CONF_MID:
            main = f"{color_txt} {josa(name, '으로/로')} 보이며, {t2}일 수도 있습니다."
        else:
            main = f"정확히 판단하기 어렵지만 {color_txt}의 {josa(t1, '이나/나')} {josa(t2, '으로/로')} 보입니다."

        has_mat = mat_p >= ATTR_MIN
        has_pat = pat != "무늬 없음" and pat_p >= ATTR_MIN
        pat_txt = f"{josa(pat, '이/가')} 있습니다." if has_pat else ""
        if has_mat and has_pat:
            detail = f" {mat} 재질이고, {pat_txt}"
        elif has_mat:
            detail = f" 재질은 {josa(mat, '으로/로')} 추정됩니다."
        elif has_pat:
            detail = f" {pat_txt}"
        else:
            detail = ""

        short = f"{COLOR_WORD.get(c1, c1)} {name}"
        conf = "높음" if p1 >= CONF_HIGH else ("중간" if p1 >= CONF_MID else "낮음")
        return {
            "description": (main + detail).strip(),
            "short": short,
            "item_type": t1, "item_type_p": round(p1, 3),
            "item_type_2": t2, "item_type_2_p": round(p2, 3),
            "subtype": sub, "subtype_p": round(sub_p, 3),
            "category": an["category"][0][0], "category_p": an["category"][0][1],
            "color": c1, "color_p": cp1, "color_2": c2,
            "material": mat, "material_p": round(mat_p, 3),
            "pattern": pat, "pattern_p": round(pat_p, 3),
            "confidence": conf,
        }

    def describe(self, image: ImageInput) -> dict:
        img = load_image(image)
        vec = self.a.index.encode_image(img)
        return self.describe_vector(vec, self.a.analyze_vector(vec, img=img))

    def describe_index(self) -> pd.DataFrame:
        """이미지 인덱스의 모든 사진 설명 (벡터는 FAISS 에서 꺼내고, 이웃 투표에서 자기 자신은 제외)."""
        store = self.a.index.store
        vecs = store.index.reconstruct_n(0, store.index.ntotal)
        rows = []
        t0 = time.time()
        for i, v in enumerate(vecs):
            d = self.describe_vector(v, exclude=i)
            rows.append({"item_id": store.meta.at[i, "item_id"], **d})
            if (i + 1) % 500 == 0:
                logger.info("  %d/%d (%.0fs)", i + 1, len(vecs), time.time() - t0)
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 정확도 평가: 물품명에서 찾은 종류를 정답으로 사용 (물품명에 종류가 드러난 사진만)
# ---------------------------------------------------------------------------
def evaluate(describer: PhotoDescriber) -> dict:
    a = describer.a
    store = a.index.store
    vecs = store.index.reconstruct_n(0, store.index.ntotal)
    truth = describer._meta_type_idx
    has = ~np.isnan(truth)
    zs = np.stack([a.zeroshot_type_probs(v) for v in vecs])
    knn = np.stack([a._vote(a._neighbors(v, exclude=i), truth, len(a.type_names)) for i, v in enumerate(vecs)])
    names = np.array(a.type_names)
    concept_of = np.array([TYPE_TO_CONCEPT.get(t, t) for t in names])
    out = {"n": int(has.sum())}
    for w in (0.0, 0.25, 0.5, 0.75):
        p = (1 - w) * zs + w * knn
        pred = p.argmax(1)
        # '안경'과 '선글라스'처럼 같은 개념이면 정답 처리
        ok = concept_of[pred[has]] == concept_of[truth[has].astype(int)]
        top3 = np.mean([concept_of[int(t)] in set(concept_of[np.argsort(-row)[:3]]) for t, row in zip(truth[has], p[has])])
        out[f"knn_w={w}"] = (round(float(ok.mean()), 3), round(float(top3), 3))
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description="사진 설명 생성")
    sub = p.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("one")
    o.add_argument("image")
    sub.add_parser("build").add_argument("--out", default=str(OUT_PATH))
    sub.add_parser("evaluate")
    p.add_argument("--index", default="models/image_index")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    d = PhotoDescriber(PhotoAnalyzer(ImageIndex.load(args.index)))
    if args.cmd == "one":
        r = d.describe(args.image)
        print(r["description"])
        print({k: v for k, v in r.items() if k != "description"})
    elif args.cmd == "evaluate":
        for k, v in evaluate(d).items():
            print(k, v)
    else:
        df = d.describe_index()
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"{len(df)}건 → {out}")
        print(df["confidence"].value_counts().to_string())


if __name__ == "__main__":
    main()
