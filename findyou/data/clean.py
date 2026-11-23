"""
Phase 3. 데이터 클리닝 - 중복 레코드 제거 + 빈/기본/중복 사진 처리

입력: Phase 2 의 통합 데이터프레임 (normalize.UNIFIED_COLUMNS)
출력: 같은 데이터프레임 + 아래 컬럼

    image_status  str   사진 상태 (아래 표). has_image = (image_status == "ok")
    image_path    str   다운로드한 이미지 로컬 경로 (Phase 4 이미지 임베딩에서 사용)
    image_hash    str   dHash 64bit (16진수) - 지각적 해시, 비슷한 사진이면 비트 차이가 작다
    image_dup_of  str   같은 사진을 쓰는 다른 습득물이 있으면 대표 item_id (본인이 대표면 NaN)

image_status 값
    ok             유효한 사진
    no_url         사진 URL 없음 (CSV 전부, API 일부)
    default_url    URL 에 no_img 등 기본 이미지 패턴 포함
    download_fail  다운로드 실패 (타임아웃, 404 등)
    decode_fail    이미지로 열 수 없음 (HTML 에러페이지 등)
    too_small      가로/세로가 너무 작음 (아이콘/썸네일)
    blank          거의 단색 (빈 사진)
    placeholder    URL 은 달라도 같은 그림이 많은 항목에 반복 → 기본 이미지로 판단

처리 순서
    1) dedup_records      : item_id(=source:atcId-fdSn) 완전 중복 제거, 습득물은 내용 중복도 제거
    2) flag_image_urls    : URL 만 보고 빠르게 판별 (네트워크 없이 가능)
    3) validate_images    : 실제 다운로드 → OpenCV 로 검사 → dHash 로 placeholder/중복 사진 탐지

사용법
    python -m findyou.data.clean --in data/processed/unified.csv --out data/processed/cleaned.csv
    python -m findyou.data.clean --in ... --no-download        # URL 판별만
"""

from __future__ import annotations

import argparse
import hashlib
import io
import logging
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import pandas as pd
import requests

from findyou.data.normalize import DEFAULT_IMAGE_PATTERNS, load_unified, save_unified

logger = logging.getLogger(__name__)

IMAGE_DIR = Path("data/images")

# 판정 기준값 (데이터를 보고 조정)
MIN_SIDE = 64              # 이보다 작은 변을 가진 이미지는 too_small
BLANK_STD = 6.0            # 그레이스케일 표준편차가 이보다 작으면 거의 단색 → blank
PLACEHOLDER_MIN_COUNT = 5  # 같은 해시가 이 개수 이상의 '서로 다른 물품명'에 쓰이면 placeholder
DUP_HAMMING = 4            # dHash 비트 차이가 이 이하이면 같은 사진으로 간주
SAVE_MAX_SIDE = 512        # 다운로드한 사진을 저장할 때 긴 변 최대 크기


# ---------------------------------------------------------------------------
# 1) 레코드 중복 제거
# ---------------------------------------------------------------------------
CONTENT_KEYS = ["source", "date", "category_main", "category_sub", "item_name", "color", "place", "title", "image_url"]


def dedup_records(df: pd.DataFrame, *, content_dedup_record_types: tuple[str, ...] = ("found",)) -> pd.DataFrame:
    """중복 레코드 제거.

    - item_id 완전 중복: 제거 (item_id 는 'source:atcId-fdSn' 이므로 관리ID+습득순번 중복과 같다)
    - 내용 중복: 관리ID 만 다르고 날짜/분류/물품명/색상/보관장소/제목 + '같은 실제 사진 URL' 까지 같으면
      같은 물건의 재등록으로 보고 제거.
      사진이 없거나 기본 이미지인 행은 제거하지 않는다. 같은 날 같은 경찰서에 '검정 지갑'이
      두 개 들어오는 일은 실제로 흔해서, 텍스트만 같다고 지우면 진짜 습득물을 잃는다.
      분실신고(CSV)도 내용이 같아도 서로 다른 신고이므로 유지한다.
    """
    n0 = len(df)
    df = df.drop_duplicates(subset="item_id", keep="first")
    n1 = len(df)

    keys = [k for k in CONTENT_KEYS if k in df.columns]
    url = df["image_url"].astype("string")
    real_photo = url.str.match(r"https?://", na=False) & ~url.str.contains(DEFAULT_IMAGE_PATTERNS, na=False)
    target = df["record_type"].isin(content_dedup_record_types) & real_photo
    dup_mask = target & df.duplicated(subset=keys, keep="first")
    df = df[~dup_mask].reset_index(drop=True)

    logger.info("중복 제거: item_id %d건, 내용 중복 %d건 (남은 %d건)", n0 - n1, int(dup_mask.sum()), len(df))
    return df


# ---------------------------------------------------------------------------
# 2) URL 기반 1차 판별
# ---------------------------------------------------------------------------
def flag_image_urls(df: pd.DataFrame) -> pd.DataFrame:
    """네트워크 없이 URL 만으로 image_status 를 매긴다 (ok 후보는 'pending')."""
    df = df.copy()
    url = df["image_url"].astype("string").str.strip()
    status = pd.Series("pending", index=df.index, dtype="object")
    status[url.isna() | (url == "") | ~url.str.match(r"https?://", na=False)] = "no_url"
    status[(status == "pending") & url.str.contains(DEFAULT_IMAGE_PATTERNS, na=False)] = "default_url"
    df["image_status"] = status
    df["has_image"] = status.eq("pending")  # 다운로드 검증 전 잠정값
    for col in ["image_path", "image_hash", "image_dup_of"]:
        if col not in df.columns:
            df[col] = pd.NA
    return df


# ---------------------------------------------------------------------------
# 3) 실제 이미지 검사 (OpenCV)
# ---------------------------------------------------------------------------
def decode_image(data: bytes) -> Optional[np.ndarray]:
    """bytes → BGR ndarray. OpenCV 가 못 여는 GIF 등은 Pillow 로 대체."""
    if not data:  # 서버가 200 + 빈 본문을 주는 경우가 있다 (imdecode 는 빈 버퍼에서 예외를 던짐)
        return None
    try:
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        arr = None
    if arr is not None:
        return arr
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as im:
            return cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def dhash(img: np.ndarray, size: int = 8) -> int:
    """Difference hash: 9x8 로 줄인 흑백 이미지에서 좌우 밝기 비교 → 64bit 정수."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def inspect_image(img: np.ndarray) -> str:
    """디코딩된 이미지의 품질 판정: ok / too_small / blank."""
    h, w = img.shape[:2]
    if min(h, w) < MIN_SIDE:
        return "too_small"
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < BLANK_STD:
        return "blank"
    return "ok"


def http_fetch(url: str, timeout: float = 15.0) -> bytes:
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": "findyou-image-checker/0.1"})
    resp.raise_for_status()
    ctype = resp.headers.get("Content-Type", "")
    if "text/html" in ctype:  # 에러 페이지
        raise ValueError(f"이미지가 아닌 응답: {ctype}")
    return resp.content


def _process_one(url: str, image_dir: Path, fetch: Callable[[str], bytes], use_cache: bool) -> dict:
    """URL 하나 처리 → {status, path, hash}. 다운로드한 원본은 jpg 로 저장."""
    path = image_dir / (hashlib.sha1(url.encode()).hexdigest() + ".jpg")
    img = None
    if use_cache and path.exists():
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)  # 한글 경로 대응
    if img is None:
        try:
            data = fetch(url)
        except Exception as e:
            return {"status": "download_fail", "path": None, "hash": None, "error": str(e)[:200]}
        img = decode_image(data)
        if img is None:
            return {"status": "decode_fail", "path": None, "hash": None}
        # 원본은 1000px 이상이 많다. CLIP 입력은 224px 라 긴 변 512px 로 줄여 저장해 디스크를 아낀다.
        h, w = img.shape[:2]
        if max(h, w) > SAVE_MAX_SIDE:
            s = SAVE_MAX_SIDE / max(h, w)
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok:
            buf.tofile(str(path))  # cv2.imwrite 는 Windows 한글 경로에서 실패하므로 tofile 사용

    status = inspect_image(img)
    return {"status": status, "path": path.as_posix() if status == "ok" else None, "hash": f"{dhash(img):016x}"}


def _load_thumb(path: str, size: int = 128) -> Optional[np.ndarray]:
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.int16)


def make_pixel_confirm(paths: dict[str, str], *, diff_thr: int = 25, max_frac: float = 0.001):
    """두 사진이 '정말 같은 사진'인지 픽셀 단위로 확인하는 함수를 만든다.

    dHash 는 이미지를 9x8 로 줄여 비교하기 때문에, 같은 배경(예: 기관의 흰 격자 촬영판) 위에
    작은 물건을 찍은 '서로 다른' 사진도 해시가 거의 같게 나온다. 그래서 해시 후보 쌍을
    128x128 흑백으로 다시 비교해, 밝기 차이(>25)가 나는 픽셀이 max_frac(0.1%, 약 16픽셀) 이상이면
    다른 사진으로 본다. 실제 데이터에서 진짜 재등록 사진은 차이가 0 이었고, 같은 촬영판 위의
    다른 이어폰 사진은 0.8~0.9% 였다.
    """
    cache: dict[str, Optional[np.ndarray]] = {}

    def thumb(k: str):
        if k not in cache:
            p = paths.get(k)
            cache[k] = _load_thumb(p) if p else None
        return cache[k]

    def confirm(a: str, b: str) -> bool:
        ta, tb = thumb(a), thumb(b)
        if ta is None or tb is None:
            return False
        return float((np.abs(ta - tb) > diff_thr).mean()) < max_frac

    return confirm


def _near_duplicate_groups(
    hashes: dict[str, int],
    max_dist: int,
    confirm: Optional[Callable[[str, str], bool]] = None,
) -> list[list[str]]:
    """해밍 거리 <= max_dist 이고 confirm(a, b) 를 통과한 쌍끼리 묶는다 (Union-Find).

    64bit 를 (max_dist+1) 조각으로 나누면, 거리가 max_dist 이하인 두 해시는 최소 한 조각이 완전히 같다
    (비둘기집 원리). 그 조각이 같은 쌍만 비교하므로 전체 쌍 비교(O(n^2))를 피할 수 있다.
    해시만으로 묶으면 '비슷한 사진의 사슬'이 하나의 큰 묶음이 되므로, confirm 으로 확인된 쌍만 연결한다.
    """
    keys = list(hashes)
    parent = {k: k for k in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    n_chunks = max_dist + 1
    chunk_bits = -(-64 // n_chunks)
    mask = (1 << chunk_bits) - 1
    for c in range(n_chunks):
        buckets: dict[int, list[str]] = defaultdict(list)
        for k in keys:
            buckets[(hashes[k] >> (c * chunk_bits)) & mask].append(k)
        for members in buckets.values():
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    a, b = members[i], members[j]
                    if find(a) == find(b):
                        continue
                    if (hashes[a] ^ hashes[b]).bit_count() <= max_dist and (confirm is None or confirm(a, b)):
                        parent[find(a)] = find(b)

    groups: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        groups[find(k)].append(k)
    return [g for g in groups.values() if len(g) > 1]


def validate_images(
    df: pd.DataFrame,
    *,
    image_dir: str | Path = IMAGE_DIR,
    fetch: Callable[[str], bytes] = http_fetch,
    max_workers: int = 8,
    use_cache: bool = True,
    placeholder_min_count: int = PLACEHOLDER_MIN_COUNT,
    dup_hamming: int = DUP_HAMMING,
) -> pd.DataFrame:
    """image_status == 'pending' 인 행의 사진을 내려받아 검사하고, 해시로 placeholder/중복 사진을 찾는다."""
    if "image_status" not in df.columns:
        df = flag_image_urls(df)
    else:
        df = df.copy()
    image_dir = Path(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)

    pending = df.index[df["image_status"] == "pending"]
    urls = df.loc[pending, "image_url"].astype(str).unique().tolist()
    logger.info("이미지 검사 대상: %d행 / 고유 URL %d개", len(pending), len(urls))

    results: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_process_one, u, image_dir, fetch, use_cache): u for u in urls}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                results[futs[fut]] = fut.result()
            except Exception as e:  # 사진 한 장의 예상 못 한 오류로 전체 작업이 멈추지 않도록
                logger.warning("이미지 처리 오류: %s (%s)", futs[fut], e)
                results[futs[fut]] = {"status": "decode_fail", "path": None, "hash": None}
            if i % 200 == 0:
                logger.info("  %d/%d", i, len(urls))

    for idx in pending:
        r = results[str(df.at[idx, "image_url"])]
        df.at[idx, "image_status"] = r["status"]
        df.at[idx, "image_path"] = r["path"]
        df.at[idx, "image_hash"] = r["hash"]

    # --- placeholder: URL 은 달라도 같은(비슷한) 그림이 서로 다른 물품에 반복 사용 ---
    ok = df.index[df["image_status"] == "ok"]
    hashes = {str(df.at[i, "item_id"]): int(df.at[i, "image_hash"], 16) for i in ok}
    id_to_idx = {str(df.at[i, "item_id"]): i for i in ok}
    paths = {k: str(df.at[i, "image_path"]) for k, i in id_to_idx.items()}
    groups = _near_duplicate_groups(hashes, dup_hamming, make_pixel_confirm(paths))

    n_placeholder = n_dup = 0
    for g in groups:
        idxs = [id_to_idx[k] for k in g]
        n_names = df.loc[idxs, "item_name"].nunique(dropna=True)
        if n_names >= placeholder_min_count:
            df.loc[idxs, "image_status"] = "placeholder"
            df.loc[idxs, "image_path"] = pd.NA
            n_placeholder += len(idxs)
        else:
            # 같은 물품 사진의 재등록 → 대표 1건만 남기고 나머지는 image_dup_of 로 표시
            # (행은 지우지 않는다. 텍스트 정보가 다를 수 있음. 이미지 인덱스에서만 대표만 쓰면 됨)
            rep = sorted(g)[0]
            for k in g:
                if k != rep:
                    df.at[id_to_idx[k], "image_dup_of"] = rep
                    n_dup += 1

    df["has_image"] = df["image_status"].eq("ok")
    logger.info("placeholder %d건, 중복 사진 %d건 표시", n_placeholder, n_dup)
    return df


# ---------------------------------------------------------------------------
# 전체 파이프라인
# ---------------------------------------------------------------------------
MASKED_IMAGE_DIR = Path("data/images_masked")


def mask_photos(df: pd.DataFrame, *, out_dir: str | Path = MASKED_IMAGE_DIR, use_cache: bool = True) -> pd.DataFrame:
    """유효한 사진마다 OCR 로 학번·연락처·카드번호 등 글자 영역을 찾아 블러 처리한 사본을 만든다.

    - 결과는 out_dir 에 같은 파일명으로 저장하고 image_path 를 그 사본으로 바꾼다 (원본은 그대로 둠)
    - image_masked_regions: 가린 글자 영역 수
    - 신분증·카드·증명서류 물품은 글자 영역을 전부 가린다 (pii.needs_full_text_mask)
    """
    from findyou.data.pii import mask_image, needs_full_text_mask

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    if "image_masked_regions" not in df.columns:
        df["image_masked_regions"] = pd.NA
    rows = df.index[df["image_status"].eq("ok") & df["image_path"].notna()]
    logger.info("사진 개인정보 가리기 대상: %d장", len(rows))
    done = 0
    for k, idx in enumerate(rows, 1):
        src = Path(str(df.at[idx, "image_path"]))
        dst = out_dir / src.name
        if use_cache and dst.exists() and not pd.isna(df.at[idx, "image_masked_regions"]):
            df.at[idx, "image_path"] = dst.as_posix()
            continue
        img = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_COLOR) if src.exists() else None
        if img is None:
            continue
        full = needs_full_text_mask(df.at[idx, "category_main"], df.at[idx, "item_name"])
        try:
            masked, n = mask_image(img, mask_all_text=full)
        except Exception as e:  # OCR 오류 한 장 때문에 전체가 멈추지 않도록
            logger.warning("OCR 실패 %s: %s", src.name, e)
            masked, n = img, 0
        cv2.imencode(".jpg", masked, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(dst))
        df.at[idx, "image_path"] = dst.as_posix()
        df.at[idx, "image_masked_regions"] = n
        done += 1
        if k % 200 == 0:
            logger.info("  %d/%d", k, len(rows))
    n_any = int(pd.to_numeric(df["image_masked_regions"], errors="coerce").fillna(0).gt(0).sum())
    logger.info("사진 가리기 완료: 새로 처리 %d장, 글자를 가린 사진 %d장", done, n_any)
    return df


def clean_dataset(df: pd.DataFrame, *, download: bool = True, mask: bool = True, **kwargs) -> pd.DataFrame:
    df = dedup_records(df)
    df = flag_image_urls(df)
    if download:
        df = validate_images(df, **kwargs)
        if mask:
            df = mask_photos(df)
    else:
        # 검증 없이 URL 만 믿는 경우: pending 을 ok 로 간주
        df.loc[df["image_status"] == "pending", "image_status"] = "ok"
        df["has_image"] = df["image_status"].eq("ok")
    return df


def image_report(df: pd.DataFrame) -> pd.DataFrame:
    return df.pivot_table(index="image_status", columns="source", values="item_id",
                          aggfunc="count", fill_value=0, margins=True, margins_name="합계")


def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Find you 데이터 클리닝 (중복/빈 사진)")
    p.add_argument("--in", dest="inp", default="data/processed/unified.csv")
    p.add_argument("--out", default="data/processed/cleaned.csv")
    p.add_argument("--image-dir", default=str(IMAGE_DIR))
    p.add_argument("--no-download", action="store_true", help="URL 패턴으로만 판별")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-mask", action="store_true", help="사진 개인정보 가리기(OCR) 생략")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    df = load_unified(args.inp)
    df = clean_dataset(df, download=not args.no_download, mask=not args.no_mask,
                       image_dir=args.image_dir, max_workers=args.workers)
    out = save_unified(df, args.out)
    print(f"\n{len(df)}건 → {out}\n")
    print(image_report(df).to_string())


if __name__ == "__main__":
    main()
