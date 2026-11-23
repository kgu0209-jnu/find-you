"""
Phase 2. 데이터 정규화 - API 습득물 데이터와 가방 분실물 합성데이터 CSV 를 하나의 스키마로 통일

통합 스키마 (UNIFIED_COLUMNS)
-----------------------------
item_id        str       소스 접두어가 붙은 고유 ID (portal:F2026...-1 / police:... / bag_csv:123)
source         str       portal | police | bag_csv
record_type    str       found(습득물, API) | lost(분실신고, CSV)
date           datetime  습득일자(API) / 분실일자(CSV, 없으면 신고일자 → 년/월/일)
category_main  str       대분류 (예: 가방)       API prdtClNm "가방 > 여성용가방" 앞부분 / CSV 물품대분류
category_sub   str       중분류 (예: 여성용가방) API prdtClNm 뒷부분 / CSV 물품중분류
item_name      str       물품명 API fdPrdtNm / CSV 는 물품명이 없어 물품중분류 사용
color          str       표준 색상명 (COLOR_CANON 중 하나, 매핑 실패 시 '기타', 결측 시 '미상')
color_raw      str       원본 색상 문자열
region         str       광역시도 약칭 (서울, 경기, ... 매핑 실패 시 '미상')
place          str       API 보관장소(depPlace) / CSV 분실지역 원문
title          str       API 게시제목(fdSbjt)
keywords       str       CSV 검색키워드 (공백 구분으로 정리)
image_url      str       API 사진 URL (CSV 는 없음)
has_image      bool      유효한 사진 URL 여부 (기본 이미지/빈 값이면 False) - Phase 3 에서 실제 이미지로 재검증
text           str       텍스트 임베딩용 문장 (결측 항목은 제외하고 이어붙임)

결측치 처리 방침
----------------
- 필터에 쓰는 범주형(color, region, category_main): NaN → '미상'. 필터/집계 시 명시적으로 다룰 수 있게 한다.
- 임베딩 텍스트(text): '미상'/NaN 은 넣지 않는다. "미상" 같은 토큰이 들어가면 서로 관계없는 항목끼리
  유사도가 올라가는 노이즈가 된다.
- date: 파싱 실패 시 NaT 로 두고 행은 유지 (텍스트 매칭은 가능, 날짜 필터에서만 제외).
- image_url: NaN/기본 이미지 → has_image=False, 텍스트 인덱스에만 사용.
- 행 삭제는 '검색에 쓸 정보가 하나도 없는 행'(item_name, category, keywords, title 모두 비어 있음)만.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

UNKNOWN = "미상"

UNIFIED_COLUMNS = [
    "item_id", "source", "record_type", "date",
    "category_main", "category_sub", "item_name",
    "color", "color_raw", "region", "place", "building", "place_org",
    "title", "keywords", "image_url", "has_image", "pii_masked", "text",
]

# ---------------------------------------------------------------------------
# 색상 표준화
# ---------------------------------------------------------------------------
# 표준 색상명 → 동의어/표기 변형 (모두 '색' 제거 + 소문자 + 공백 제거 후 비교)
COLOR_SYNONYMS: dict[str, list[str]] = {
    "검정":   ["검정", "검은", "검", "블랙", "black", "흑"],
    "흰색":   ["흰", "하양", "하얀", "백", "화이트", "white", "아이보리", "ivory", "크림"],
    "회색":   ["회", "그레이", "gray", "grey", "쥐"],
    "빨강":   ["빨강", "빨간", "적", "레드", "red", "와인", "버건디", "알리자린", "홍"],
    "주황":   ["주황", "오렌지", "orange"],
    "노랑":   ["노랑", "노란", "황", "옐로", "옐로우", "yellow"],
    "초록":   ["초록", "녹", "그린", "green", "연두", "올리브", "민트", "샤르트뢰즈", "역녹", "에메랄드", "선녹", "라임"],
    "파랑":   ["파랑", "파란", "청", "블루", "blue", "코발트", "짙은청록", "청록"],
    "하늘":   ["하늘", "스카이", "sky", "터키오이스", "터쿼이즈", "옥"],
    "남색":   ["남", "네이비", "navy", "곤"],
    "보라":   ["보라", "자주", "퍼플", "purple", "바이올렛"],
    "분홍":   ["분홍", "핑크", "pink", "코럴", "산호", "퓨시아", "마젠타", "자홍"],
    "갈색":   ["갈", "브라운", "brown", "밤", "고동", "카멜"],
    "베이지": ["베이지", "beige", "황토"],
    "카키":   ["카키", "khaki"],
    "금색":   ["금", "골드", "gold"],
    "은색":   ["은", "실버", "silver"],
    "투명":   ["투명", "clear"],
    "기타":   ["기타", "혼합", "알록달록", "무늬", "체크", "멀티"],
}
COLOR_CANON = list(COLOR_SYNONYMS)

# 긴 동의어부터 비교해야 '남'(남색)이 '남자' 같은 다른 단어보다 늦게 잡히는 등의 오매칭이 줄어든다.
_COLOR_LOOKUP = sorted(
    ((syn.lower(), canon) for canon, syns in COLOR_SYNONYMS.items() for syn in syns),
    key=lambda x: -len(x[0]),
)


def normalize_color(value) -> str:
    """색상 문자열 → 표준 색상명. 여러 색이면 첫 번째 색 기준.

    예) '검정색' → 검정, 'BLACK' → 검정, '네이비' → 남색, '흰색, 검정' → 흰색, NaN → 미상
    """
    if value is None or pd.isna(value):  # None / NaN / pd.NA 모두
        return UNKNOWN
    s = str(value).strip()
    if not s or s.lower() in {"nan", "none", "null", "-"}:
        return UNKNOWN
    first = re.split(r"[,/|+·&]|\s및\s|\s", s)[0] or s
    key = first.lower().replace(" ", "").replace("색상", "").rstrip("색")
    if not key:
        return UNKNOWN
    # 1) 정확히 일치
    for syn, canon in _COLOR_LOOKUP:
        if key == syn:
            return canon
    # 2) 앞부분 일치 (예: '진파랑' 은 안 잡히지만 '파란계열' 은 잡힘) → 그다음 포함 여부
    for syn, canon in _COLOR_LOOKUP:
        if key.startswith(syn):
            return canon
    for syn, canon in _COLOR_LOOKUP:
        if len(syn) >= 2 and syn in key:
            return canon
    return "기타"


# ---------------------------------------------------------------------------
# 지역 표준화 (광역시도 17개 약칭)
# ---------------------------------------------------------------------------
REGION_SYNONYMS: dict[str, list[str]] = {
    "서울": ["서울"], "부산": ["부산"], "대구": ["대구"], "인천": ["인천"],
    "광주": ["광주광역시", "광주시청", "광주 "], "대전": ["대전"], "울산": ["울산"], "세종": ["세종"],
    "경기": ["경기"], "강원": ["강원"], "충북": ["충북", "충청북"], "충남": ["충남", "충청남"],
    "전북": ["전북", "전라북"], "전남": ["전남", "전라남"], "경북": ["경북", "경상북"],
    "경남": ["경남", "경상남"], "제주": ["제주"],
}
# lost112 지역코드 (N_FD_LCT_CD) - API 호출 시 지역 필터를 걸었다면 역으로 지역명을 알 수 있다.
AREA_CODE_TO_REGION = {
    "LCA000": "서울", "LCH000": "부산", "LCI000": "대구", "LCJ000": "인천", "LCK000": "광주",
    "LCL000": "대전", "LCM000": "울산", "LCV000": "세종", "LCB000": "경기", "LCC000": "강원",
    "LCD000": "충북", "LCE000": "충남", "LCF000": "전북", "LCG000": "전남", "LCP000": "경북",
    "LCQ000": "경남", "LCR000": "제주",
}


def normalize_region(value) -> str:
    """'서울특별시 강남구' → 서울, '경기도' → 경기, '광주' 단독 → 광주(경기 광주시와 모호하지만 광역시로 간주)."""
    if value is None or pd.isna(value):  # None / NaN / pd.NA 모두
        return UNKNOWN
    s = str(value).strip()
    if not s:
        return UNKNOWN
    if s in REGION_SYNONYMS:  # 이미 약칭
        return s
    if s.startswith("광주") and not s.startswith("광주시"):  # 광주광역시 / 광주 북구 등
        return "광주"
    for canon, syns in REGION_SYNONYMS.items():
        if any(s.startswith(x.strip()) for x in syns):
            return canon
    for canon, syns in REGION_SYNONYMS.items():
        if canon != "광주" and any(x.strip() in s for x in syns):
            return canon
    return UNKNOWN


# ---------------------------------------------------------------------------
# 날짜 / 문자열 유틸
# ---------------------------------------------------------------------------
def parse_dates(series: pd.Series) -> pd.Series:
    """여러 형식의 날짜를 datetime64 로 통일. 실패 시 NaT.

    지원: 20261101 / 2026-11-01 / 2026.11.01 / 2026/11/01 / 2026-11-01 13:00:00 / 2026년 11월 1일
    """
    s = series.astype("string").str.strip()
    s = s.str.replace(r"[년월.\/]", "-", regex=True).str.replace("일", "", regex=False)
    s = s.str.replace(r"-\s+", "-", regex=True).str.rstrip("-")

    out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    compact = s.str.fullmatch(r"\d{8}", na=False)
    out[compact] = pd.to_datetime(s[compact], format="%Y%m%d", errors="coerce")
    rest = ~compact & s.notna() & (s != "")
    if rest.any():
        out[rest] = pd.to_datetime(s[rest], format="mixed", errors="coerce")
    # 시간 정보는 매칭에 쓰지 않으므로 날짜 단위로 자른다
    return out.dt.normalize()


def _clean_str(series: pd.Series) -> pd.Series:
    """앞뒤 공백 제거, 연속 공백 축소, 빈 문자열/'nan' 류 → NaN."""
    s = series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    return s.mask(s.str.lower().isin(["", "nan", "none", "null", "-"]))


def _col(df: pd.DataFrame, *names: str) -> pd.Series:
    """여러 후보 컬럼명 중 처음 존재하는 것을 반환 (CSV 버전마다 컬럼명이 조금 다를 수 있음)."""
    for n in names:
        if n in df.columns:
            return df[n]
    return pd.Series(pd.NA, index=df.index, dtype="string")


# 기본 이미지(사진 없음) URL 패턴 - lost112 는 사진이 없으면 no_img 계열 이미지를 내려준다
DEFAULT_IMAGE_PATTERNS = re.compile(r"no_?img|noimage|no_image|img02_no|default", re.I)


def _has_valid_image_url(url: pd.Series) -> pd.Series:
    u = url.fillna("")
    return u.str.match(r"https?://", na=False) & ~u.str.contains(DEFAULT_IMAGE_PATTERNS, na=False)


def build_text(df: pd.DataFrame) -> pd.Series:
    """임베딩용 문장 생성. 결측/미상은 제외하고, 겹치는 단어는 한 번만 넣는다.

    예) "가방 여성용가방 검정 서울 검정 가죽 숄더백 지하철 2호선 강남역"
    """
    parts = ["category_main", "category_sub", "item_name", "color", "region", "title", "keywords", "place"]

    def row_text(row) -> str:
        seen, tokens = set(), []
        for col in parts:
            v = row.get(col)
            if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
                continue
            v = str(v).strip()
            if not v or v == UNKNOWN or v == "기타" and col == "color":
                continue
            for tok in v.replace(">", " ").split():
                if tok not in seen:
                    seen.add(tok)
                    tokens.append(tok)
        return " ".join(tokens)

    return df.apply(row_text, axis=1)


# ---------------------------------------------------------------------------
# 소스별 정규화
# ---------------------------------------------------------------------------
# lost112 게시제목은 대부분 "물품명(블랙(검정)색)을 습득하여 보관하고 있습니다." 같은 정형 문장이다.
# 모든 행에 같은 문구가 들어가면 임베딩이 서로 비슷해져 변별력이 떨어지므로 정형 부분을 지운다.
_TITLE_BOILERPLATE = re.compile(r"\s*\((?:[^()]|\([^()]*\))*색\)|(?:을|를)?\s*습득(?:하여|하였습니다|함)?\s*(?:보관\s*(?:하고\s*있습니다|중입니다|중))?\.?")


def clean_api_title(series: pd.Series) -> pd.Series:
    return series.astype("string").str.replace(_TITLE_BOILERPLATE, " ", regex=True).str.strip()


def normalize_api(df: pd.DataFrame) -> pd.DataFrame:
    """Phase 1 collector 결과(포털기관/경찰관서) → 통합 스키마."""
    if df.empty:
        return pd.DataFrame(columns=UNIFIED_COLUMNS)

    source = _col(df, "source").fillna("api").astype(str)
    cat = _clean_str(_col(df, "prdtClNm"))
    cat_split = cat.str.split(">", n=1, expand=True).reindex(columns=[0, 1])

    out = pd.DataFrame(index=df.index)
    out["item_id"] = source + ":" + _col(df, "atcId").astype(str) + "-" + _col(df, "fdSn").fillna("1").astype(str)
    out["source"] = source
    out["record_type"] = "found"
    out["date"] = parse_dates(_col(df, "fdYmd"))
    out["category_main"] = _clean_str(cat_split[0])
    out["category_sub"] = _clean_str(cat_split[1])
    out["item_name"] = _clean_str(_col(df, "fdPrdtNm"))
    out["color_raw"] = _clean_str(_col(df, "clrNm"))
    out["color"] = out["color_raw"].map(normalize_color)
    out["place"] = _clean_str(_col(df, "depPlace"))
    out["title"] = _clean_str(clean_api_title(_col(df, "fdSbjt")))
    out["keywords"] = pd.Series(pd.NA, index=df.index, dtype="string")
    out["image_url"] = _clean_str(_col(df, "fdFilePathImg"))
    out["has_image"] = _has_valid_image_url(out["image_url"])

    # 지역: 수집 시 지역코드 필터를 걸었으면 그걸 쓰고, 아니면 보관장소/제목에서 추정
    region = _col(df, "N_FD_LCT_CD").map(AREA_CODE_TO_REGION)
    guessed = (out["place"].fillna("") + " " + out["title"].fillna("")).map(normalize_region)
    out["region"] = region.fillna(guessed).fillna(UNKNOWN)
    return out


def normalize_bag_csv(df: pd.DataFrame) -> pd.DataFrame:
    """경찰청 가방 분실물 신고 합성데이터 CSV → 통합 스키마."""
    if df.empty:
        return pd.DataFrame(columns=UNIFIED_COLUMNS)
    df = df.rename(columns=lambda c: str(c).strip().lstrip("﻿"))

    out = pd.DataFrame(index=df.index)
    no = _col(df, "번호")
    no = no.where(no.notna(), pd.Series(df.index.astype(str), index=df.index))
    out["item_id"] = "bag_csv:" + no.astype(str)
    out["source"] = "bag_csv"
    out["record_type"] = "lost"

    # 날짜: 분실일자 → 신고일자 → 년/월/일 순으로 채움
    lost_date = parse_dates(_col(df, "분실일자"))
    report_date = parse_dates(_col(df, "신고일자"))
    ymd = pd.to_datetime(
        dict(year=pd.to_numeric(_col(df, "년"), errors="coerce"),
             month=pd.to_numeric(_col(df, "월"), errors="coerce"),
             day=pd.to_numeric(_col(df, "일"), errors="coerce")),
        errors="coerce",
    ) if {"년", "월", "일"} <= set(df.columns) else pd.Series(pd.NaT, index=df.index)
    out["date"] = lost_date.fillna(report_date).fillna(ymd)

    out["category_main"] = _clean_str(_col(df, "물품대분류"))
    out["category_sub"] = _clean_str(_col(df, "물품중분류"))
    out["item_name"] = out["category_sub"]  # CSV 에는 개별 물품명이 없음
    out["color_raw"] = _clean_str(_col(df, "색상"))
    # 원본 색상 매핑 실패 시 '색상그룹' 으로 한 번 더 시도
    color = out["color_raw"].map(normalize_color)
    color_grp = _clean_str(_col(df, "색상그룹")).map(normalize_color)
    out["color"] = color.where(~color.isin([UNKNOWN, "기타"]), color_grp.where(color_grp != UNKNOWN, color))
    out["place"] = _clean_str(_col(df, "분실지역"))
    region = out["place"].map(normalize_region)
    region_grp = _clean_str(_col(df, "지역권역")).map(normalize_region)
    out["region"] = region.where(region != UNKNOWN, region_grp)
    out["title"] = pd.Series(pd.NA, index=df.index, dtype="string")
    out["keywords"] = _clean_str(_col(df, "검색키워드").astype("string").str.replace(r"[,;|#/]+", " ", regex=True))
    out["image_url"] = pd.Series(pd.NA, index=df.index, dtype="string")
    out["has_image"] = False
    return out


# ---------------------------------------------------------------------------
# 통합
# ---------------------------------------------------------------------------
def unify(frames: Iterable[pd.DataFrame], *, drop_empty: bool = True,
          mask_corpus: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """정규화된 DataFrame 들을 합치고 결측치 처리 + text 생성까지 마친 최종 데이터셋 반환."""
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame(columns=UNIFIED_COLUMNS)
    df = pd.concat(frames, ignore_index=True)

    # 범주형 결측 → '미상'
    for col in ["category_main", "color", "region"]:
        df[col] = df[col].fillna(UNKNOWN).replace("", UNKNOWN)
    df["has_image"] = df["has_image"].fillna(False).astype(bool)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # 건물(보관장소) 통일: '서울역(한국철도공사)' → building='서울역', place_org='한국철도공사'
    place = df["place"].astype("string")
    df["building"] = _clean_str(place.str.replace(r"\s*\([^)]*\)\s*", " ", regex=True))
    df["place_org"] = _clean_str(place.str.extract(r"\(([^)]*)\)", expand=False))

    # 개인정보 가리기 (물품명·제목·키워드 속 이름, 연락처, 학번, 카드번호 등)
    from findyou.data.pii import TextMasker

    # mask_corpus: 새 습득물 몇 건만 등록할 때 기존 전체 물품명을 넘겨 '흔한 단어' 판단을 정확하게 한다
    corpus = list(df["item_name"].dropna().astype(str)) + list(mask_corpus or [])
    masker = TextMasker(corpus)
    before = df[["item_name", "title", "keywords"]].astype("string").fillna("")
    for col in ["item_name", "title", "keywords"]:
        df[col] = df[col].map(lambda v: masker.mask(v) if isinstance(v, str) else v)
    df["pii_masked"] = (df[["item_name", "title", "keywords"]].astype("string").fillna("") != before).any(axis=1)
    if df["pii_masked"].any():
        logger.info("개인정보 가림: %d건", int(df["pii_masked"].sum()))

    df["text"] = build_text(df)

    if drop_empty:
        info_cols = ["item_name", "category_sub", "keywords", "title"]
        empty = df[info_cols].isna().all(axis=1) & df["category_main"].eq(UNKNOWN)
        if empty.any():
            logger.info("검색 정보가 없는 행 %d건 제거", int(empty.sum()))
        df = df[~empty]

    df = df.drop_duplicates(subset="item_id", keep="first").reset_index(drop=True)
    return df[UNIFIED_COLUMNS]


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """소스별 컬럼 결측률(%) 표. '미상' 도 결측으로 센다."""
    is_missing = df.isna() | df.eq(UNKNOWN)
    return (is_missing.groupby(df["source"]).mean() * 100).round(1).T


def build_unified_dataset(
    csv_path: Optional[str | Path] = None,
    api_paths: Iterable[str | Path] = (),
    api_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """CSV 파일 + API 수집 결과(파일 또는 DataFrame) → 통합 데이터셋.

    팀원 A/매칭 엔진은 이 함수 하나만 호출하면 된다.
    """
    from findyou.data.collector import load_bag_report_csv

    frames = []
    if csv_path:
        frames.append(normalize_bag_csv(load_bag_report_csv(csv_path)))
    api_frames = [pd.read_csv(p, dtype=str, encoding="utf-8-sig") for p in api_paths]
    if api_df is not None:
        api_frames.append(api_df)
    if api_frames:
        frames.append(normalize_api(pd.concat(api_frames, ignore_index=True)))
    return unify(frames)


def save_unified(df: pd.DataFrame, path: str | Path) -> Path:
    """.parquet(pyarrow 필요, 타입 보존) 또는 .csv 로 저장."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def load_unified(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    df = pd.read_csv(path, encoding="utf-8-sig",
                     dtype={"item_id": str, "image_hash": str, "image_dup_of": str})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["has_image"] = df["has_image"].astype(str).str.lower().eq("true")
    if "pii_masked" in df.columns:
        df["pii_masked"] = df["pii_masked"].astype(str).str.lower().eq("true")
    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Find you 데이터 정규화/통합")
    p.add_argument("--csv", help="가방 분실물 합성데이터 CSV 경로")
    p.add_argument("--api", nargs="*", default=[], help="collector 가 저장한 API CSV 경로들 (glob 가능)")
    p.add_argument("--out", default="data/processed/unified.csv")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import glob

    api_paths = [x for pat in args.api for x in (sorted(glob.glob(pat)) or [pat])]
    df = build_unified_dataset(args.csv, api_paths)
    out = save_unified(df, args.out)

    print(f"\n통합 {len(df)}건 → {out}")
    print(df.groupby(["source", "record_type"]).size().to_string())
    print(f"\n사진 있는 행: {int(df['has_image'].sum())}건")
    print("\n[결측률 %]\n" + missing_report(df).to_string())
    print("\n[샘플]\n" + df[["item_id", "date", "category_main", "color", "region", "text"]].head(5).to_string())


if __name__ == "__main__":
    main()
