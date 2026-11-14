"""
경찰청 습득물 공공데이터 수집 모듈 (Find you - 팀원 B)

수집 대상
---------
1. 경찰청 포털기관 습득물 정보조회 서비스 (data.go.kr 15057670)
   https://apis.data.go.kr/1320000/LosPtfundInfoInqireService/getPtLosfundInfoAccToClAreaPd
   - 지하철, 공항 등 포털기관이 접수한 습득물
2. 경찰청 습득물 정보조회 서비스 (data.go.kr 15058696)
   https://apis.data.go.kr/1320000/LosfundInfoInqireService/getLosfundInfoAccToClAreaPd
   - 경찰서가 접수한 습득물 (사진 대신 기본 이미지인 경우가 많음)
3. 경찰청 가방 분실물 신고 합성데이터 (data.go.kr 15162012)
   - API가 아니라 CSV 파일 다운로드만 제공되므로 load_bag_report_csv()로 읽는다.

사용법
------
    # 인증키는 환경변수로 설정 (data.go.kr 마이페이지의 '일반 인증키(Decoding)' 권장)
    #   PowerShell:  $env:DATA_GO_KR_SERVICE_KEY = "발급받은키"
    #   bash:        export DATA_GO_KR_SERVICE_KEY="발급받은키"
    # 또는 프로젝트 루트의 .env 파일에 DATA_GO_KR_SERVICE_KEY=... 작성 (python-dotenv 설치 시)

    from findyou.data.collector import collect_found_items
    df = collect_found_items("police", start_ymd="20261101", end_ymd="20261107")

    # 커맨드라인
    python -m findyou.data.collector --source all --start 20261101 --end 20261107 --out data/raw
"""

from __future__ import annotations

import argparse
import logging
import os
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterator, Optional
from urllib.parse import unquote

import pandas as pd
import requests

logger = logging.getLogger(__name__)

SERVICE_KEY_ENV = "DATA_GO_KR_SERVICE_KEY"


# ---------------------------------------------------------------------------
# API 정의
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ApiSpec:
    name: str          # 내부 식별자 (DataFrame의 source 컬럼 값)
    label: str         # 사람이 읽는 이름
    url: str           # 호출 URL (엔드포인트 + 오퍼레이션)
    color_param: str   # 색상 필터 파라미터명 (두 API가 서로 다름)


API_SPECS: dict[str, ApiSpec] = {
    "portal": ApiSpec(
        name="portal",
        label="경찰청 포털기관 습득물",
        url="https://apis.data.go.kr/1320000/LosPtfundInfoInqireService/getPtLosfundInfoAccToClAreaPd",
        color_param="CLR_CD",
    ),
    "police": ApiSpec(
        name="police",
        label="경찰청 경찰관서 습득물",
        url="https://apis.data.go.kr/1320000/LosfundInfoInqireService/getLosfundInfoAccToClAreaPd",
        color_param="FD_COL_CD",
    ),
}

# 응답 item 의 주요 필드 (문서 기준). 응답에 없는 필드도 빈 컬럼으로 만들어 스키마를 고정한다.
ITEM_FIELDS = [
    "atcId",          # 관리ID
    "fdSn",           # 습득순번
    "fdPrdtNm",       # 물품명
    "prdtClNm",       # 물품분류명 (예: "가방 > 여성용가방")
    "clrNm",          # 색상명
    "fdSbjt",         # 게시제목
    "fdFilePathImg",  # 습득물 사진 URL
    "depPlace",       # 보관장소
    "fdYmd",          # 습득일자
    "rnum",           # 일련번호
]

# data.go.kr 공통 에러 코드
#   00 정상 / 03 데이터 없음 은 에러가 아니다.
RETRYABLE_CODES = {"01", "02", "04", "05", "99"}   # 서버/DB/HTTP/타임아웃/알수없음 → 재시도
ERROR_MESSAGES = {
    "01": "APPLICATION_ERROR (어플리케이션 에러)",
    "02": "DB_ERROR (데이터베이스 에러)",
    "03": "NODATA_ERROR (데이터 없음)",
    "04": "HTTP_ERROR",
    "05": "SERVICETIME_OUT (서비스 연결 실패)",
    "10": "INVALID_REQUEST_PARAMETER_ERROR (잘못된 요청 파라미터)",
    "11": "NO_MANDATORY_REQUEST_PARAMETERS_ERROR (필수 파라미터 누락)",
    "12": "NO_OPENAPI_SERVICE_ERROR (해당 서비스 없음/폐기)",
    "20": "SERVICE_ACCESS_DENIED_ERROR (활용 신청 승인 안 됨)",
    "22": "LIMITED_NUMBER_OF_SERVICE_REQUESTS_EXCEEDS_ERROR (일일 트래픽 초과)",
    "30": "SERVICE_KEY_IS_NOT_REGISTERED_ERROR (등록되지 않은 인증키 - 인코딩 키 이중 인코딩 여부 확인)",
    "31": "DEADLINE_HAS_EXPIRED_ERROR (활용 기간 만료)",
    "32": "UNREGISTERED_IP_ERROR (등록되지 않은 IP)",
    "99": "UNKNOWN_ERROR",
}


# ---------------------------------------------------------------------------
# 예외
# ---------------------------------------------------------------------------
class PublicApiError(RuntimeError):
    """resultCode != '00' 인 응답, 또는 해석할 수 없는 응답."""

    def __init__(self, code: str, message: str, *, url: str = "", page: Optional[int] = None):
        self.code = code
        self.message = message
        self.url = url
        self.page = page
        desc = ERROR_MESSAGES.get(code, "")
        where = f" (page={page})" if page is not None else ""
        super().__init__(f"[{code}] {message} {desc}{where}".strip())

    @property
    def retryable(self) -> bool:
        return self.code in RETRYABLE_CODES


# ---------------------------------------------------------------------------
# 인증키
# ---------------------------------------------------------------------------
def get_service_key(env_var: str = SERVICE_KEY_ENV) -> str:
    """환경변수(또는 .env)에서 인증키를 읽는다.

    requests 가 파라미터를 URL 인코딩하므로 '디코딩 키'가 필요하다.
    사용자가 '인코딩 키'(%2B, %3D 등 포함)를 넣었으면 한 번 디코딩해서 이중 인코딩(에러 30)을 막는다.
    """
    try:  # python-dotenv 는 선택 사항
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    key = os.environ.get(env_var, "").strip()
    if not key:
        raise EnvironmentError(
            f"환경변수 {env_var} 가 설정되지 않았습니다. "
            "data.go.kr 마이페이지에서 발급받은 일반 인증키를 설정하세요."
        )
    if "%" in key:
        key = unquote(key)
    return key


# ---------------------------------------------------------------------------
# XML 파싱
# ---------------------------------------------------------------------------
def _text(node: Optional[ET.Element], tag: str) -> Optional[str]:
    if node is None:
        return None
    child = node.find(tag)
    if child is None or child.text is None:
        return None
    return child.text.strip()


def parse_response(xml_text: str, *, url: str = "", page: Optional[int] = None) -> tuple[list[dict], int]:
    """응답 XML 을 (items, totalCount) 로 변환한다.

    처리하는 응답 형태
      1) 정상:      <response><header><resultCode>00</resultCode>...</header><body><items><item>...</item></items>...
      2) 업무 에러: <response><header><resultCode>10</resultCode><resultMsg>...</resultMsg></header>
      3) 게이트웨이 에러(인증키 등):
         <OpenAPI_ServiceResponse><cmmMsgHeader><returnReasonCode>30</returnReasonCode>
                                  <returnAuthMsg>SERVICE_KEY_IS_NOT_REGISTERED_ERROR</returnAuthMsg>...
    """
    try:
        root = ET.fromstring(xml_text.encode("utf-8") if isinstance(xml_text, str) else xml_text)
    except ET.ParseError as e:
        snippet = xml_text[:200].replace("\n", " ") if isinstance(xml_text, str) else ""
        # 서버 장애 시 HTML 이 내려오는 경우가 있어 재시도 가능한 코드(04)로 분류
        raise PublicApiError("04", f"XML 파싱 실패: {e} / 응답 앞부분: {snippet}", url=url, page=page)

    # 3) 게이트웨이 에러
    if root.tag == "OpenAPI_ServiceResponse":
        header = root.find("cmmMsgHeader")
        code = _text(header, "returnReasonCode") or "99"
        msg = _text(header, "returnAuthMsg") or _text(header, "errMsg") or "UNKNOWN"
        raise PublicApiError(code.zfill(2), msg, url=url, page=page)

    header = root.find("header")
    code = _text(header, "resultCode")
    # 문서에 resultMag 로 오타가 있는 서비스가 있어 둘 다 확인
    msg = _text(header, "resultMsg") or _text(header, "resultMag") or ""

    if code is None:
        raise PublicApiError("99", "응답에 resultCode 가 없습니다.", url=url, page=page)
    if code == "03":  # 데이터 없음 → 빈 결과
        return [], 0
    if code != "00":
        raise PublicApiError(code, msg, url=url, page=page)

    body = root.find("body")
    total = int(_text(body, "totalCount") or 0)
    items: list[dict] = []
    if body is not None:
        for item in body.iter("item"):
            row = {child.tag: (child.text.strip() if child.text else None) for child in item}
            items.append(row)
    return items, total


# ---------------------------------------------------------------------------
# HTTP 호출
# ---------------------------------------------------------------------------
class FoundItemClient:
    """경찰청 습득물 API 클라이언트 (페이지네이션 + 재시도)."""

    def __init__(
        self,
        service_key: Optional[str] = None,
        *,
        timeout: float = 20.0,
        max_retries: int = 3,
        backoff: float = 1.5,
        sleep_between_pages: float = 0.1,
        session: Optional[requests.Session] = None,
    ):
        self.service_key = service_key or get_service_key()
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self.sleep_between_pages = sleep_between_pages
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", "findyou-collector/0.1")

    # -- 단일 페이지 ---------------------------------------------------------
    def fetch_page(self, spec: ApiSpec, params: dict, page_no: int, num_of_rows: int) -> tuple[list[dict], int]:
        query = {
            "serviceKey": self.service_key,
            "pageNo": page_no,
            "numOfRows": num_of_rows,
            **{k: v for k, v in params.items() if v not in (None, "")},
        }

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.get(spec.url, params=query, timeout=self.timeout)
                if resp.status_code >= 500:
                    raise PublicApiError("04", f"HTTP {resp.status_code}", url=spec.url, page=page_no)
                if resp.status_code >= 400:
                    # 4xx 는 대부분 키/파라미터 문제라 재시도해도 소용없음. 본문에 에러 XML 이 있으면 그걸 우선.
                    parse_response(resp.text, url=spec.url, page=page_no)
                    raise PublicApiError("10", f"HTTP {resp.status_code}", url=spec.url, page=page_no)
                resp.encoding = resp.encoding or "utf-8"
                return parse_response(resp.text, url=spec.url, page=page_no)

            except PublicApiError as e:
                if not e.retryable:
                    raise
                last_err = e
            except (requests.ConnectionError, requests.Timeout) as e:
                last_err = e

            wait = self.backoff ** attempt
            logger.warning("[%s] page %d 실패 (%d/%d): %s → %.1fs 후 재시도",
                           spec.name, page_no, attempt, self.max_retries, last_err, wait)
            time.sleep(wait)

        if isinstance(last_err, PublicApiError):
            raise last_err
        raise PublicApiError("05", f"재시도 {self.max_retries}회 실패: {last_err}", url=spec.url, page=page_no)

    # -- 전체 페이지 ---------------------------------------------------------
    def iter_items(
        self,
        spec: ApiSpec,
        params: dict,
        *,
        num_of_rows: int = 1000,
        max_pages: Optional[int] = None,
    ) -> Iterator[dict]:
        """pageNo 를 1부터 올리며 totalCount 만큼 item 을 순차 반환한다."""
        page_no = 1
        fetched = 0
        total: Optional[int] = None

        while True:
            items, page_total = self.fetch_page(spec, params, page_no, num_of_rows)
            if total is None:
                total = page_total
                pages = -(-total // num_of_rows) if total else 0
                logger.info("[%s] %s ~ %s totalCount=%d (약 %d 페이지)",
                            spec.name, params.get("START_YMD"), params.get("END_YMD"), total, pages)

            if not items:  # 빈 페이지 → 종료 (totalCount 가 실제보다 큰 경우 방어)
                break
            for it in items:
                yield it
            fetched += len(items)

            if fetched >= total:
                break
            if max_pages is not None and page_no >= max_pages:
                logger.info("[%s] max_pages=%d 도달, 중단 (%d/%d)", spec.name, max_pages, fetched, total)
                break
            page_no += 1
            if self.sleep_between_pages:
                time.sleep(self.sleep_between_pages)


# ---------------------------------------------------------------------------
# 공개 함수
# ---------------------------------------------------------------------------
def _to_ymd(d: str | date | datetime) -> str:
    if isinstance(d, (date, datetime)):
        return d.strftime("%Y%m%d")
    s = str(d).replace("-", "").replace(".", "").strip()
    datetime.strptime(s, "%Y%m%d")  # 형식 검증
    return s


def _date_chunks(start: str, end: str, chunk_days: int) -> Iterator[tuple[str, str]]:
    s = datetime.strptime(start, "%Y%m%d").date()
    e = datetime.strptime(end, "%Y%m%d").date()
    if s > e:
        raise ValueError(f"start({start}) 가 end({end}) 보다 늦습니다.")
    while s <= e:
        c_end = min(s + timedelta(days=chunk_days - 1), e)
        yield s.strftime("%Y%m%d"), c_end.strftime("%Y%m%d")
        s = c_end + timedelta(days=1)


def collect_found_items(
    source: str,
    start_ymd: str | date | None = None,
    end_ymd: str | date | None = None,
    *,
    category_main: Optional[str] = None,   # PRDT_CL_CD_01  예) PRA000(가방)
    category_sub: Optional[str] = None,    # PRDT_CL_CD_02
    color_code: Optional[str] = None,      # 포털기관=CLR_CD / 경찰관서=FD_COL_CD 로 자동 매핑
    area_code: Optional[str] = None,       # N_FD_LCT_CD   예) LCA000(서울)
    num_of_rows: int = 1000,
    chunk_days: int = 7,
    max_pages: Optional[int] = None,
    client: Optional[FoundItemClient] = None,
) -> pd.DataFrame:
    """습득물 API 하나(source='portal' | 'police')에서 기간 내 데이터를 모두 수집해 DataFrame 으로 반환.

    - 기간을 chunk_days 단위로 쪼개 호출한다. (한 번에 긴 기간을 요청하면 totalCount 가 커져
      깊은 페이지에서 타임아웃이 잦고, 중간에 실패하면 처음부터 다시 받아야 하기 때문)
    - 기간 미지정 시 최근 7일.
    - 반환 컬럼: ITEM_FIELDS + source, query_start, query_end, collected_at
    """
    if source not in API_SPECS:
        raise ValueError(f"source 는 {list(API_SPECS)} 중 하나여야 합니다: {source!r}")
    spec = API_SPECS[source]
    client = client or FoundItemClient()

    end = _to_ymd(end_ymd) if end_ymd else date.today().strftime("%Y%m%d")
    start = _to_ymd(start_ymd) if start_ymd else (
        datetime.strptime(end, "%Y%m%d").date() - timedelta(days=6)
    ).strftime("%Y%m%d")

    base_params = {
        "PRDT_CL_CD_01": category_main,
        "PRDT_CL_CD_02": category_sub,
        spec.color_param: color_code,
        "N_FD_LCT_CD": area_code,
    }

    rows: list[dict] = []
    for c_start, c_end in _date_chunks(start, end, chunk_days):
        params = {**base_params, "START_YMD": c_start, "END_YMD": c_end}
        for item in client.iter_items(spec, params, num_of_rows=num_of_rows, max_pages=max_pages):
            item["query_start"] = c_start
            item["query_end"] = c_end
            if area_code:  # 응답에 지역 필드가 없어서, 지역 필터로 받은 경우 정규화 단계에서 쓰도록 남긴다
                item["N_FD_LCT_CD"] = area_code
            rows.append(item)

    df = pd.DataFrame(rows)
    for col in ITEM_FIELDS + ["query_start", "query_end"]:
        if col not in df.columns:
            df[col] = pd.Series(dtype="object")
    df["source"] = spec.name
    df["collected_at"] = datetime.now().isoformat(timespec="seconds")

    # 기간 청크 경계 등에서 생기는 중복 제거 (관리ID + 습득순번 이 습득물 고유키)
    before = len(df)
    df = df.drop_duplicates(subset=["atcId", "fdSn"], keep="first").reset_index(drop=True)
    if before != len(df):
        logger.info("[%s] 중복 %d건 제거", spec.name, before - len(df))

    ordered = ["source"] + ITEM_FIELDS + ["query_start", "query_end", "collected_at"]
    extra = [c for c in df.columns if c not in ordered]  # 문서에 없는 필드도 버리지 않음
    return df[ordered + extra]


def collect_all_found_items(
    start_ymd: str | date | None = None,
    end_ymd: str | date | None = None,
    **kwargs,
) -> pd.DataFrame:
    """포털기관 + 경찰관서 습득물을 모두 수집해 하나의 DataFrame 으로 합친다 (원본 컬럼 유지, 정규화 전)."""
    client = kwargs.pop("client", None) or FoundItemClient()
    frames = []
    for source in API_SPECS:
        try:
            frames.append(collect_found_items(source, start_ymd, end_ymd, client=client, **kwargs))
        except PublicApiError as e:
            if e.code in {"20", "30", "31", "32"}:  # 인증/권한 문제는 다른 API 도 실패하므로 즉시 중단
                raise
            logger.error("[%s] 수집 실패, 건너뜀: %s", source, e)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_bag_report_csv(path: str | Path) -> pd.DataFrame:
    """경찰청 가방 분실물 신고 합성데이터 CSV 를 읽는다 (data.go.kr 파일 다운로드, API 없음).

    공공데이터 CSV 는 CP949 인 경우가 많아 인코딩을 순서대로 시도한다.
    """
    last_err: Optional[Exception] = None
    for enc in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            df = pd.read_csv(path, encoding=enc, dtype=str)
            df["source"] = "bag_csv"
            logger.info("CSV 로드: %s (%s, %d행)", path, enc, len(df))
            return df
        except UnicodeDecodeError as e:
            last_err = e
    raise ValueError(f"CSV 인코딩을 판별할 수 없습니다: {path} ({last_err})")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description="경찰청 습득물 API 수집기")
    p.add_argument("--source", choices=["portal", "police", "all"], default="all")
    p.add_argument("--start", help="시작일 YYYYMMDD (기본: 종료일-6일)")
    p.add_argument("--end", help="종료일 YYYYMMDD (기본: 오늘)")
    p.add_argument("--category", help="PRDT_CL_CD_01 (예: PRA000)")
    p.add_argument("--area", help="N_FD_LCT_CD (예: LCA000)")
    p.add_argument("--rows", type=int, default=1000, help="numOfRows (페이지당 건수, 1000까지 확인됨 - 클수록 호출 수 절약)")
    p.add_argument("--chunk-days", type=int, default=7)
    p.add_argument("--max-pages", type=int, default=None, help="기간 청크당 최대 페이지 (테스트용)")
    p.add_argument("--out", default="data/raw", help="저장 폴더")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    kwargs = dict(category_main=args.category, area_code=args.area, num_of_rows=args.rows,
                  chunk_days=args.chunk_days, max_pages=args.max_pages)
    if args.source == "all":
        df = collect_all_found_items(args.start, args.end, **kwargs)
    else:
        df = collect_found_items(args.source, args.start, args.end, **kwargs)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"found_{args.source}_{stamp}.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")  # 엑셀에서 한글 깨짐 방지
    print(f"{len(df)}건 저장 → {out_path}")
    if not df.empty:
        print(df.groupby("source").size().to_string())


if __name__ == "__main__":
    main()
