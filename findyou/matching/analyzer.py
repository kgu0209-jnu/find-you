"""
사진 분석기 - 올린 사진이 '무엇'이고 '무슨 색'인지 추정 + 검색용 벡터 생성

출력 (PhotoAnalyzer.analyze)
    vector      CLIP 이미지 벡터 (512차원, 이미지 인덱스 검색에 그대로 사용)
    item_type   물품 종류 상위 3개   예) [("우산", 0.71), ("가방", 0.08), ...]
    category    대분류 상위 3개      예) [("기타물품", 0.83), ("가방", 0.09), ...]  ← 데이터의 category_main 과 같은 체계
    color       표준 색상 상위 3개   예) [("검정", 0.64), ("회색", 0.17), ...]       ← normalize.COLOR_CANON 과 같은 체계
    query_text  텍스트 검색에 바로 쓸 수 있는 문장 예) "검정 우산"

방법
    분류: ① CLIP 제로샷 - 사진 벡터와 "a photo of an umbrella" 같은 문장 벡터의 유사도
          ② 이웃 투표 - 이미지 인덱스에서 비슷한 습득물 사진들의 실제 대분류로 투표
          두 확률을 섞는다 (CATEGORY_ZS_WEIGHT). 이웃 투표는 데이터의 라벨 체계(예: 우산=기타물품)를 그대로 따르고,
          제로샷은 배경이 같아 이웃이 엉뚱할 때를 보완한다.
    색상: ① CLIP 제로샷 - "a photo of a black object"
          ② 이웃 투표 - 비슷한 습득물 사진들의 실제 색상 라벨
          ③ OpenCV - GrabCut 으로 배경을 걷어내고 물체 픽셀의 대표색(k-means)을 Lab 색공간에서 가장 가까운 표준색에 매핑
          후보 색은 '데이터에 실제로 있는 색'으로 제한한다 (lost112 는 남색/베이지/카키를 쓰지 않아서,
          그런 색을 예측하면 검색 필터에서 아무것도 못 찾음). 섞는 비율은 COLOR_WEIGHTS.
    가중치 기본값은 실제 습득물 사진 3,413장으로 정확도를 재서 정했다 (evaluate()).
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from findyou.matching.image_index import ImageIndex, ImageInput, load_image

# (한국어 물품 종류, 데이터의 대분류, CLIP 프롬프트용 영어 표현들)
ITEM_TYPES: list[tuple[str, str, list[str]]] = [
    ("우산", "기타물품", ["an umbrella", "a folded umbrella", "a long umbrella"]),
    ("안경", "기타물품", ["eyeglasses", "a pair of glasses"]),
    ("선글라스", "기타물품", ["sunglasses"]),
    ("안경케이스", "기타물품", ["a glasses case"]),
    ("텀블러", "기타물품", ["a tumbler", "a water bottle", "a thermos"]),
    ("전자담배", "기타물품", ["an electronic cigarette", "a vape device"]),
    ("열쇠", "기타물품", ["a key", "a bunch of keys"]),
    ("파우치", "기타물품", ["a small pouch", "a cosmetic pouch"]),
    ("목도리", "기타물품", ["a scarf", "a muffler"]),
    ("담요", "기타물품", ["a blanket"]),
    ("화장품", "기타물품", ["a cosmetic product", "a tube of facial cleanser"]),
    ("인형", "기타물품", ["a stuffed toy", "a doll", "a keychain toy"]),
    ("모자", "의류", ["a hat", "a baseball cap", "a beanie"]),
    ("옷", "의류", ["a jacket", "a coat", "a padded jacket", "a sweater", "a hoodie", "a shirt", "pants", "a skirt", "clothes"]),
    ("장갑", "의류", ["gloves"]),
    ("신발", "의류", ["a pair of shoes", "sneakers", "boots", "slippers", "sandals"]),
    ("귀금속", "귀금속", ["a necklace", "a ring", "earrings", "a bracelet", "jewelry"]),
    ("필통", "기타물품", ["a pencil case"]),
    ("무선이어폰", "전자기기", ["wireless earbuds", "an airpods case", "an earbud charging case", "a single wireless earbud"]),
    ("보조배터리", "전자기기", ["a portable power bank", "a battery pack"]),
    ("스마트워치", "전자기기", ["a smartwatch"]),
    ("헤드폰", "전자기기", ["headphones"]),
    ("충전기", "전자기기", ["a phone charger", "a charging cable"]),
    ("태블릿", "전자기기", ["a tablet computer", "an ipad"]),
    ("노트북", "컴퓨터", ["a laptop computer"]),
    ("휴대폰", "휴대폰", ["a smartphone", "a mobile phone", "an iphone"]),
    ("카드", "카드", ["a credit card", "a bank card", "a transportation card", "a plastic card"]),
    ("지갑", "지갑", ["a wallet", "a leather wallet", "a card wallet", "a purse"]),
    ("가방", "가방", ["a bag", "a backpack", "a handbag", "a tote bag", "a shoulder bag"]),
    ("쇼핑백", "쇼핑백", ["a shopping bag", "a paper bag", "a plastic bag with items"]),
    ("서류", "서류", ["documents", "papers", "an envelope"]),
    ("책", "도서용품", ["a book", "a notebook"]),
    ("운동용품", "스포츠용품", ["a ball", "a golf club", "a tennis racket", "sports equipment"]),
    ("자동차열쇠", "자동차", ["a car key", "a car key fob"]),
    ("현금", "현금", ["cash", "banknotes"]),
    ("상품권", "유가증권", ["a gift certificate", "a gift voucher"]),
]

PROMPT_TEMPLATES = ["a photo of {}.", "a photo of a lost {}.", "a close-up photo of {}."]

# 표준 색상 → (CLIP 영어 표현, OpenCV 매핑용 대표 RGB)
COLOR_SPECS: dict[str, tuple[str, tuple[int, int, int]]] = {
    "검정": ("black", (25, 25, 28)),
    "흰색": ("white", (240, 240, 238)),
    "회색": ("gray", (128, 128, 130)),
    "빨강": ("red", (200, 30, 35)),
    "주황": ("orange", (240, 130, 30)),
    "노랑": ("yellow", (240, 215, 40)),
    "초록": ("green", (40, 140, 60)),
    "파랑": ("blue", (30, 80, 200)),
    "하늘": ("light blue", (125, 190, 235)),
    "남색": ("navy blue", (25, 35, 90)),
    "보라": ("purple", (125, 60, 170)),
    "분홍": ("pink", (240, 150, 190)),
    "갈색": ("brown", (115, 70, 35)),
    "베이지": ("beige", (220, 200, 160)),
    "카키": ("khaki", (120, 115, 70)),
    "금색": ("gold", (200, 165, 60)),
    "은색": ("silver", (190, 190, 196)),
}
COLOR_TEMPLATES = ["a photo of a {} object.", "a {} colored item."]

# 실제 습득물 사진 3,413장 평가(evaluate)로 고른 값
CATEGORY_ZS_WEIGHT = 0.25          # 대분류: 제로샷 0.25 + 이웃 투표 0.75
COLOR_WEIGHTS = {"clip": 0.5, "knn": 0.5, "opencv": 0.0}
KNN_K = 15


# ---------------------------------------------------------------------------
# OpenCV 색상 추정
# ---------------------------------------------------------------------------
def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, np.uint8).reshape(-1, 1, 3)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)


_COLOR_NAMES = list(COLOR_SPECS)
_COLOR_REF_LAB = _rgb_to_lab(np.array([COLOR_SPECS[c][1] for c in _COLOR_NAMES]))


def foreground_mask(img: np.ndarray) -> np.ndarray:
    """GrabCut 으로 가장자리 10% 바깥을 배경으로 가정하고 물체 영역 마스크를 구한다."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    rect = (int(w * 0.1), int(h * 0.1), int(w * 0.8), int(h * 0.8))
    try:
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(img, mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
        fg = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    except cv2.error:
        fg = np.zeros((h, w), bool)
    if fg.mean() < 0.03:  # 분리 실패 → 가운데 영역 사용
        fg = np.zeros((h, w), bool)
        fg[int(h * 0.25):int(h * 0.75), int(w * 0.25):int(w * 0.75)] = True
    return fg


def opencv_color_probs(img: np.ndarray, temperature: float = 12.0) -> np.ndarray:
    """물체 픽셀의 대표색 → 표준 색상별 확률 (Lab 거리 기반 softmax)."""
    h, w = img.shape[:2]
    s = 160 / max(h, w)
    small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    fg = foreground_mask(small)
    pix = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[fg].reshape(-1, 3).astype(np.float32)
    if len(pix) < 10:
        return np.full(len(_COLOR_NAMES), 1 / len(_COLOR_NAMES))
    k = min(3, len(pix))
    _, labels, centers = cv2.kmeans(pix, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
                                    2, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=k).astype(np.float32)
    # 가장 큰 덩어리 색 위주로, 나머지 덩어리도 비율만큼 반영
    probs = np.zeros(len(_COLOR_NAMES), np.float32)
    for c, n in zip(centers, counts):
        d = np.linalg.norm(_COLOR_REF_LAB - c, axis=1)
        p = np.exp(-(d - d.min()) / temperature)
        probs += (n / counts.sum()) * p / p.sum()
    return probs / probs.sum()


def _softmax(x: np.ndarray, scale: float = 100.0) -> np.ndarray:
    z = (x - x.max()) * scale
    e = np.exp(z)
    return e / e.sum()


def _top(names: list[str], probs: np.ndarray, n: int = 3) -> list[tuple[str, float]]:
    order = np.argsort(-probs)[:n]
    return [(names[i], round(float(probs[i]), 3)) for i in order]


# ---------------------------------------------------------------------------
# 분석기
# ---------------------------------------------------------------------------
class PhotoAnalyzer:
    def __init__(self, image_index: ImageIndex, *, category_zs_weight: float = CATEGORY_ZS_WEIGHT,
                 color_weights: Optional[dict] = None, knn_k: int = KNN_K, min_color_count: int = 5):
        self.index = image_index
        self.category_zs_weight = category_zs_weight
        self.color_weights = color_weights or dict(COLOR_WEIGHTS)
        self.knn_k = knn_k

        self.type_names = [t[0] for t in ITEM_TYPES]
        self.categories = sorted({t[1] for t in ITEM_TYPES} | set(image_index.store.meta["category_main"].dropna()))
        self._type_to_cat = np.zeros((len(ITEM_TYPES), len(self.categories)), np.float32)
        for i, t in enumerate(ITEM_TYPES):
            self._type_to_cat[i, self.categories.index(t[1])] = 1.0

        self.type_vecs = np.stack([self._text_vec([tpl.format(p) for p in t[2] for tpl in PROMPT_TEMPLATES])
                                   for t in ITEM_TYPES])
        meta = image_index.store.meta
        counts = meta["color"].value_counts()
        self.color_names = [c for c in _COLOR_NAMES if counts.get(c, 0) >= min_color_count] or list(_COLOR_NAMES)
        self._color_sel = np.array([_COLOR_NAMES.index(c) for c in self.color_names])
        self.color_vecs = np.stack([self._text_vec([tpl.format(COLOR_SPECS[c][0]) for tpl in COLOR_TEMPLATES])
                                    for c in self.color_names])
        self.refresh_labels()

    def refresh_labels(self) -> None:
        """이웃 투표용 라벨 표를 메타데이터에서 다시 만든다 (습득물 추가·정리 후 호출)."""
        meta = self.index.store.meta
        self._meta_cat_idx = meta["category_main"].map({c: i for i, c in enumerate(self.categories)}).to_numpy(float)
        self._meta_color_idx = meta["color"].map({c: i for i, c in enumerate(self.color_names)}).to_numpy(float)

    def _text_vec(self, texts: list[str]) -> np.ndarray:
        """여러 문장 벡터의 평균 (프롬프트 앙상블) → 정규화."""
        import torch

        model, _, tokenizer, device = self.index._model()
        with torch.no_grad():
            f = model.encode_text(tokenizer(texts).to(device))
            f = f / f.norm(dim=-1, keepdim=True)
        v = f.mean(0).cpu().numpy()
        return v / np.linalg.norm(v)

    # -- 부분 확률 (평가에서도 재사용) ---------------------------------------
    def zeroshot_type_probs(self, vec: np.ndarray) -> np.ndarray:
        return _softmax(self.type_vecs @ vec)

    def zeroshot_category_probs(self, vec: np.ndarray) -> np.ndarray:
        return self.zeroshot_type_probs(vec) @ self._type_to_cat

    def _neighbors(self, vec: np.ndarray, exclude: Optional[int] = None):
        q = vec.astype(np.float32).reshape(1, -1)
        scores, idxs = self.index.store.index.search(q, self.knn_k + 1)
        pairs = [(s, i) for s, i in zip(scores[0], idxs[0]) if i >= 0 and i != exclude]
        return pairs[: self.knn_k]

    @staticmethod
    def _vote(pairs, label_idx: np.ndarray, n: int) -> np.ndarray:
        probs = np.zeros(n, np.float32)
        for s, i in pairs:
            li = label_idx[i]
            if not np.isnan(li):
                probs[int(li)] += np.exp((s - 1) * 20)  # 가까운 이웃일수록 큰 표
        return probs / probs.sum() if probs.sum() > 0 else np.full(n, 1 / n, np.float32)

    def knn_category_probs(self, vec: np.ndarray, exclude: Optional[int] = None, pairs=None) -> np.ndarray:
        pairs = pairs if pairs is not None else self._neighbors(vec, exclude)
        return self._vote(pairs, self._meta_cat_idx, len(self.categories))

    def knn_color_probs(self, vec: np.ndarray, exclude: Optional[int] = None, pairs=None) -> np.ndarray:
        pairs = pairs if pairs is not None else self._neighbors(vec, exclude)
        return self._vote(pairs, self._meta_color_idx, len(self.color_names))

    def opencv_color_probs(self, img: np.ndarray) -> np.ndarray:
        p = opencv_color_probs(img)[self._color_sel]
        return p / p.sum()

    def combine_color(self, clip_p, knn_p, cv_p=None, weights: Optional[dict] = None) -> np.ndarray:
        w = weights or self.color_weights
        p = w.get("clip", 0) * clip_p + w.get("knn", 0) * knn_p
        if cv_p is not None and w.get("opencv", 0):
            p = p + w["opencv"] * cv_p
        return p / p.sum()

    def zeroshot_color_probs(self, vec: np.ndarray) -> np.ndarray:
        return _softmax(self.color_vecs @ vec)

    # -- 공개 API -----------------------------------------------------------
    def analyze(self, image: ImageInput, exclude: Optional[int] = None) -> dict:
        """exclude: 인덱스 안의 사진을 질의로 쓸 때 그 사진의 위치. 이웃 투표에서 자기 라벨을 빼서
        정답을 미리 보는 일을 막는다 (뷰어에서 목록 사진을 클릭할 때 사용)."""
        img = load_image(image)
        return self.analyze_vector(self.index.encode_image(img), img=img, exclude=exclude)

    def analyze_vector(self, vec: np.ndarray, img: Optional[np.ndarray] = None,
                       exclude: Optional[int] = None) -> dict:
        """이미 계산된 CLIP 벡터로 분석 (인덱스 사진을 한꺼번에 분석할 때 다시 임베딩하지 않도록)."""
        pairs = self._neighbors(vec, exclude)
        type_p = self.zeroshot_type_probs(vec)
        w = self.category_zs_weight
        cat_p = w * (type_p @ self._type_to_cat) + (1 - w) * self.knn_category_probs(vec, pairs=pairs)
        cv_p = self.opencv_color_probs(img) if (img is not None and self.color_weights.get("opencv")) else None
        color_p = self.combine_color(self.zeroshot_color_probs(vec), self.knn_color_probs(vec, pairs=pairs), cv_p)

        item_type = _top(self.type_names, type_p)
        color = _top(self.color_names, color_p)
        return {
            "vector": vec,
            "item_type": item_type,
            "category": _top(self.categories, cat_p),
            "color": color,
            "query_text": f"{color[0][0]} {item_type[0][0]}",
            # 재정렬에 쓰는 전체 확률
            "category_probs": dict(zip(self.categories, cat_p.round(4).tolist())),
            "color_probs": dict(zip(self.color_names, color_p.round(4).tolist())),
            "_pairs": pairs,  # 이웃 (describer 가 재사용)
        }

    def search(self, image: ImageInput, top_k: int = 8, *, rerank: bool = True,
               filters: Optional[dict] = None, candidates: int = 50,
               exclude: Optional[int] = None) -> tuple[dict, list[dict]]:
        """사진 분석 + 비슷한 습득물 검색 (분석한 분류/색상으로 재정렬). (analysis, results) 반환."""
        analysis = self.analyze(image, exclude=exclude)
        res = self.index.store.search(analysis["vector"], top_k=max(top_k, candidates) + 1, filters=filters)
        if exclude is not None:
            ex_id = self.index.store.meta.at[exclude, "item_id"]
            res = [r for r in res if r["item_id"] != ex_id]
        if rerank:
            res = rerank_by_attributes(res, analysis["category_probs"], analysis["color_probs"])
        else:
            for r in res:
                r["similarity"], r["bonus"] = r["score"], 0.0
        res = res[:top_k]
        for i, r in enumerate(res, 1):
            r["rank"] = i
        return analysis, res


# 재정렬 가중치: 인덱스 사진 600장 평가에서 상위5 같은 대분류 66.5% → 73.3%, 같은 색상 35.9% → 약 47%,
# 같은 물건을 다시 찍은 사진으로 찾을 때 원본 1위 유지 99/100
RERANK_W_CATEGORY = 0.15
RERANK_W_COLOR = 0.08


def rerank_by_attributes(results: list[dict], category_probs: dict, color_probs: dict,
                         w_category: float = RERANK_W_CATEGORY, w_color: float = RERANK_W_COLOR) -> list[dict]:
    """최종 점수 = 사진 유사도 + w_cat × P(결과의 대분류) + w_color × P(결과의 색상).

    분석 결과를 '확률'로 반영하므로, 분석이 애매하면(확률이 고르게 퍼짐) 순위가 거의 안 바뀌고
    확신이 높을 때만 크게 바뀐다. 결과에는 원래 유사도(similarity)와 가산점(bonus)을 함께 남긴다.
    """
    out = []
    for r in results:
        bonus = (w_category * category_probs.get(r.get("category_main"), 0.0)
                 + w_color * color_probs.get(r.get("color"), 0.0))
        out.append({**r, "similarity": r["score"], "bonus": round(bonus, 4), "score": round(r["score"] + bonus, 4)})
    out.sort(key=lambda r: -r["score"])
    for i, r in enumerate(out, 1):
        r["rank"] = i
    return out


# ---------------------------------------------------------------------------
# 정확도 평가 (실제 습득물 사진의 라벨과 비교)
# ---------------------------------------------------------------------------
def evaluate(analyzer: PhotoAnalyzer, n_color_samples: int = 600, seed: int = 0) -> dict:
    """대분류/색상 정확도를 방법별로 비교해 가중치를 고르는 데 쓴다.

    - 대분류: 인덱스의 모든 사진 (벡터는 FAISS 에서 꺼내므로 다시 계산하지 않음), 이웃 투표는 자기 자신 제외
    - 색상: OpenCV 는 사진을 열어야 해서 n_color_samples 장만
    """
    meta = analyzer.index.store.meta
    vecs = analyzer.index.store.index.reconstruct_n(0, analyzer.index.store.index.ntotal)
    truth_cat = meta["category_main"].to_numpy()

    zs = np.stack([analyzer.zeroshot_category_probs(v) for v in vecs])
    knn = np.stack([analyzer.knn_category_probs(v, exclude=i) for i, v in enumerate(vecs)])
    cats = np.array(analyzer.categories)
    out: dict = {"category": {}, "color": {}}
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        p = w * zs + (1 - w) * knn
        top1 = (cats[p.argmax(1)] == truth_cat).mean()
        top3 = np.mean([t in cats[np.argsort(-row)[:3]] for t, row in zip(truth_cat, p)])
        out["category"][w] = (round(float(top1), 3), round(float(top3), 3))

    rng = np.random.default_rng(seed)
    meta_c = meta[meta["color"].isin(analyzer.color_names)]
    sample = rng.choice(meta_c.index.to_numpy(), min(n_color_samples, len(meta_c)), replace=False)
    names = np.array(analyzer.color_names)
    parts: dict = {"clip": [], "knn": [], "opencv": []}
    truth_c = []
    for i in sample:
        img = cv2.imdecode(np.fromfile(meta.at[i, "image_path"], np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        parts["clip"].append(analyzer.zeroshot_color_probs(vecs[i]))
        parts["knn"].append(analyzer.knn_color_probs(vecs[i], exclude=i))
        parts["opencv"].append(analyzer.opencv_color_probs(img))
        truth_c.append(meta.at[i, "color"])
    parts = {k: np.array(v) for k, v in parts.items()}
    truth_c = np.array(truth_c)
    grid = [{"clip": 1}, {"knn": 1}, {"opencv": 1}, {"clip": .5, "knn": .5}, {"clip": .6, "knn": .4},
            {"clip": .4, "knn": .6}, {"clip": .4, "knn": .4, "opencv": .2}]
    for wts in grid:
        p = sum(w * parts[k] for k, w in wts.items())
        top1 = (names[p.argmax(1)] == truth_c).mean()
        top3 = np.mean([t in names[np.argsort(-row)[:3]] for t, row in zip(truth_c, p)])
        out["color"][str(wts)] = (round(float(top1), 3), round(float(top3), 3))
    out["n_category"], out["n_color"] = len(vecs), len(truth_c)
    return out
