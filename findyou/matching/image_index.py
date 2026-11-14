"""
Phase 4-2. 이미지 검색 - OpenCV 전처리 + OpenCLIP 임베딩 + FAISS

분기 처리
---------
- 이미지 인덱스: has_image == True 이고 image_dup_of 가 비어 있는(대표) 습득물만.
- 사진이 없는 데이터(CSV, 기본 이미지 API 데이터)는 텍스트 인덱스(text_index.py)에서만 검색된다.

전처리 (OpenCV)
---------------
1. 파일/URL/bytes 에서 BGR 로 읽기 (Phase 3 에서 저장한 data/images/*.jpg 를 우선 사용)
2. 긴 변 기준으로 줄인 뒤 정사각형으로 패딩 (letterbox)
   CLIP 기본 전처리는 가운데를 잘라내기(center crop) 때문에, 세로로 긴 우산/가로로 긴 지갑 사진의
   가장자리가 잘린다. 미리 정사각형으로 패딩하면 물건 전체가 남는다.
3. RGB PIL 이미지로 바꿔 OpenCLIP 전처리(정규화) 적용

모델
----
기본: ViT-B-32 / laion2b_s34b_b79k (이미지 ↔ 이미지 검색).
한국어 텍스트로 사진을 찾고 싶으면 (예: "검정 가죽 지갑" → 습득물 사진) 다국어 모델을 쓴다:
    --model xlm-roberta-base-ViT-B-32 --pretrained laion5b_s13b_b90k

사용법
------
    python -m findyou.matching.image_index build --data data/processed/cleaned.csv --out models/image_index
    python -m findyou.matching.image_index search --index models/image_index path/to/lost_photo.jpg
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np
import pandas as pd

from findyou.data.clean import IMAGE_DIR, decode_image, http_fetch
from findyou.data.normalize import load_unified
from findyou.matching.common import FaissStore

logger = logging.getLogger(__name__)

DEFAULT_CLIP_MODEL = "ViT-B-32"
DEFAULT_CLIP_PRETRAINED = "laion2b_s34b_b79k"
MULTILINGUAL_MODELS = {"xlm-roberta-base-ViT-B-32", "xlm-roberta-large-ViT-H-14"}

ImageInput = Union[str, Path, bytes, np.ndarray]

_MODEL_CACHE: dict[str, tuple] = {}


def get_clip_model(model_name: str = DEFAULT_CLIP_MODEL, pretrained: str = DEFAULT_CLIP_PRETRAINED,
                   device: Optional[str] = None):
    """(model, preprocess, tokenizer, device) - 프로세스당 한 번만 로드."""
    import torch
    import open_clip

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = f"{model_name}/{pretrained}@{device}"
    if key not in _MODEL_CACHE:
        logger.info("OpenCLIP 모델 로드: %s (%s) on %s", model_name, pretrained, device)
        model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device=device)
        model.eval()
        tokenizer = open_clip.get_tokenizer(model_name)
        _MODEL_CACHE[key] = (model, preprocess, tokenizer, device)
    return _MODEL_CACHE[key]


# ---------------------------------------------------------------------------
# OpenCV 로드/전처리
# ---------------------------------------------------------------------------
def load_image(src: ImageInput, *, cache_dir: Path = IMAGE_DIR) -> np.ndarray:
    """경로 / URL / bytes / ndarray → BGR ndarray. URL 은 Phase 3 와 같은 규칙으로 캐시한다."""
    if isinstance(src, np.ndarray):
        img = src
    elif isinstance(src, (bytes, bytearray)):
        img = decode_image(bytes(src))
    else:
        s = str(src)
        if s.startswith(("http://", "https://")):
            cached = cache_dir / (hashlib.sha1(s.encode()).hexdigest() + ".jpg")
            if cached.exists():
                img = cv2.imdecode(np.fromfile(str(cached), np.uint8), cv2.IMREAD_COLOR)
            else:
                img = decode_image(http_fetch(s))
                if img is not None:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imencode(".jpg", img)[1].tofile(str(cached))
        else:
            # cv2.imread 는 Windows 한글 경로를 못 읽어서 np.fromfile + imdecode 사용
            img = decode_image(np.fromfile(s, np.uint8).tobytes())
    if img is None:
        raise ValueError(f"이미지를 읽을 수 없습니다: {str(src)[:100]}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def preprocess_cv2(img: np.ndarray, size: int = 224, pad_color: tuple[int, int, int] = (255, 255, 255)):
    """긴 변을 size 로 맞추고 정사각형 패딩 → RGB PIL.Image.

    패딩색은 흰색: 습득물 사진은 흰/밝은 배경 위에서 찍은 경우가 많아 경계가 덜 튄다.
    """
    from PIL import Image

    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas = cv2.copyMakeBorder(resized, top, size - nh - top, left, size - nw - left,
                                cv2.BORDER_CONSTANT, value=pad_color)
    return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


# ---------------------------------------------------------------------------
# 인덱스
# ---------------------------------------------------------------------------
def select_image_rows(df: pd.DataFrame) -> pd.DataFrame:
    """이미지 인덱스 대상: 유효 사진 + 중복 사진의 대표만."""
    m = df["has_image"].astype(bool)
    if "image_dup_of" in df.columns:
        m &= df["image_dup_of"].isna()
    return df[m].reset_index(drop=True)


class ImageIndex:
    def __init__(self, store: FaissStore):
        self.store = store
        self.model_name = store.config["model_name"]
        self.pretrained = store.config["pretrained"]

    def _model(self):
        return get_clip_model(self.model_name, self.pretrained)

    # -- 임베딩 -------------------------------------------------------------
    @staticmethod
    def _encode_images(pil_images: list, model_tuple) -> np.ndarray:
        import torch

        model, preprocess, _, device = model_tuple
        batch = torch.stack([preprocess(im) for im in pil_images]).to(device)
        with torch.no_grad():
            feats = model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype("float32")

    @classmethod
    def build(
        cls,
        df: pd.DataFrame,
        *,
        model_name: str = DEFAULT_CLIP_MODEL,
        pretrained: str = DEFAULT_CLIP_PRETRAINED,
        batch_size: int = 32,
        device: Optional[str] = None,
    ) -> "ImageIndex":
        rows = select_image_rows(df)
        n_skip = len(df) - len(rows)
        logger.info("이미지 인덱스 대상 %d건 (사진 없음/중복 %d건은 텍스트 인덱스에서만 검색)", len(rows), n_skip)
        if rows.empty:
            raise ValueError("유효한 사진이 있는 행이 없습니다. Phase 3(clean) 결과의 has_image 를 확인하세요.")

        mt = get_clip_model(model_name, pretrained, device)
        vecs, keep = [], []
        buf_imgs, buf_idx = [], []
        t0 = time.time()

        def flush():
            if buf_imgs:
                vecs.append(cls._encode_images(buf_imgs, mt))
                keep.extend(buf_idx)
                buf_imgs.clear()
                buf_idx.clear()

        for i, row in rows.iterrows():
            src = row.get("image_path")
            if not isinstance(src, str) or not Path(src).exists():
                src = row["image_url"]  # 캐시가 없으면 다시 내려받음
            try:
                buf_imgs.append(preprocess_cv2(load_image(src)))
                buf_idx.append(i)
            except Exception as e:
                logger.warning("이미지 로드 실패, 건너뜀: %s (%s)", row["item_id"], e)
            if len(buf_imgs) >= batch_size:
                flush()
                logger.info("  %d/%d", len(keep), len(rows))
        flush()

        if not keep:
            raise ValueError("임베딩에 성공한 이미지가 없습니다.")
        meta = rows.loc[keep].reset_index(drop=True)
        logger.info("이미지 임베딩 %d건 완료 (%.1fs)", len(meta), time.time() - t0)
        store = FaissStore.from_vectors(np.vstack(vecs), meta,
                                        {"kind": "image", "model_name": model_name, "pretrained": pretrained})
        return cls(store)

    def save(self, directory: str | Path) -> Path:
        return self.store.save(directory)

    @classmethod
    def load(cls, directory: str | Path) -> "ImageIndex":
        return cls(FaissStore.load(directory))

    # -- 검색 ---------------------------------------------------------------
    def encode_image(self, image: ImageInput) -> np.ndarray:
        return self._encode_images([preprocess_cv2(load_image(image))], self._model())[0]

    def search(self, image: ImageInput, top_k: int = 5, filters: Optional[dict] = None) -> list[dict]:
        """사진(경로/URL/bytes/ndarray) → 비슷한 습득물 사진 top_k."""
        return self.store.search(self.encode_image(image), top_k=top_k, filters=filters)

    def search_by_text(self, query: str, top_k: int = 5, filters: Optional[dict] = None) -> list[dict]:
        """텍스트 → 사진 검색 (CLIP 교차 모달). 한국어는 다국어 모델에서만 의미 있다."""
        import torch

        if self.model_name not in MULTILINGUAL_MODELS:
            logger.warning("%s 는 영어 위주 모델이라 한국어 검색 품질이 낮습니다.", self.model_name)
        model, _, tokenizer, device = self._model()
        with torch.no_grad():
            f = model.encode_text(tokenizer([query]).to(device))
            f = f / f.norm(dim=-1, keepdim=True)
        return self.store.search(f.cpu().numpy()[0], top_k=top_k, filters=filters)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Find you 이미지 인덱스")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--data", default="data/processed/cleaned.csv")
    b.add_argument("--out", default="models/image_index")
    b.add_argument("--model", default=DEFAULT_CLIP_MODEL)
    b.add_argument("--pretrained", default=DEFAULT_CLIP_PRETRAINED)
    b.add_argument("--batch-size", type=int, default=32)

    s = sub.add_parser("search")
    s.add_argument("image", help="이미지 경로 또는 URL")
    s.add_argument("--index", default="models/image_index")
    s.add_argument("-k", "--top-k", type=int, default=5)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.cmd == "build":
        idx = ImageIndex.build(load_unified(args.data), model_name=args.model,
                               pretrained=args.pretrained, batch_size=args.batch_size)
        print(f"이미지 인덱스 {idx.store.index.ntotal}건 → {idx.save(args.out)}")
    else:
        for r in ImageIndex.load(args.index).search(args.image, args.top_k):
            print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
