"""
Find you 매칭 엔진 체험용 데모 (인증키 없이도 실행 가능)

    python demo.py                      # 텍스트 검색 (검색어를 계속 입력)
    python demo.py --image 사진.jpg      # 이미지 검색 (내 사진과 비슷한 습득물 사진)
    python demo.py --rebuild            # 인덱스 다시 만들기 (데이터가 바뀌었을 때)

데이터 우선순위
    1) data/processed/cleaned.csv  (전체 파이프라인을 돌린 실제 데이터)
    2) 없으면 아래 SAMPLE_FOUND 샘플 습득물 15건
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from findyou.data.normalize import load_unified, normalize_api, unify

DATA = Path("data/processed/cleaned.csv")
TEXT_INDEX = Path("models/text_index")
IMAGE_INDEX = Path("models/image_index")

# (물품명, 분류, 색상, 게시제목, 보관장소, 습득일자)
SAMPLE_FOUND = [
    ("검정 가죽 반지갑", "지갑 > 남성용 지갑", "블랙", "검정 반지갑 습득", "서울강남경찰서", "2026-11-01"),
    ("갈색 장지갑", "지갑 > 여성용 지갑", "브라운", "갈색 장지갑을 습득", "부산진경찰서", "2026-11-02"),
    ("아이폰 15 프로", "휴대폰 > 아이폰", "검정", "아이폰 습득", "서울교통공사 강남역", "2026-11-03"),
    ("갤럭시 Z플립5", "휴대폰 > 삼성휴대폰", "보라", "갤럭시 습득", "인천국제공항", "2026-11-03"),
    ("에어팟 프로 2세대", "전자기기 > 무선이어폰", "흰색", "에어팟 습득", "서울교통공사 시청역", "2026-11-04"),
    ("노스페이스 검정 백팩", "가방 > 백팩", "검정", "백팩 습득 (노트북 들어있음)", "서울교통공사 신도림역", "2026-11-05"),
    ("루이비통 숄더백", "가방 > 여성용가방", "갈색", "숄더백 습득", "김포공항", "2026-11-05"),
    ("파란색 장우산", "우산 > 장우산", "파랑", "우산 습득", "부산교통공사 서면역", "2026-11-06"),
    ("신한카드", "카드 > 신용(체크)카드", "기타", "카드 습득", "대전중부경찰서", "2026-11-06"),
    ("자동차 열쇠 (현대)", "기타물품 > 열쇠", "검정", "차키 습득", "광주광역시 서부경찰서", "2026-11-07"),
    ("남색 패딩 점퍼", "의류 > 남성의류", "네이비", "패딩 습득", "대구 동대구역", "2026-11-07"),
    ("애플워치", "전자기기 > 스마트워치", "은색", "애플워치 습득", "서울교통공사 잠실역", "2026-11-08"),
    ("갤럭시 버즈2", "전자기기 > 무선이어폰", "검정", "버즈 습득", "서울교통공사 홍대입구역", "2026-11-08"),
    ("빨간 텀블러", "기타물품 > 생활용품", "빨강", "스타벅스 텀블러 습득", "서울교통공사 을지로입구역", "2026-11-09"),
    ("학생증이 든 카드지갑", "지갑 > 카드지갑", "분홍", "카드지갑 습득", "경기수원중부경찰서", "2026-11-09"),
]


def needs_rebuild(index_dir: Path, rebuild: bool) -> bool:
    """--rebuild 이거나, 인덱스가 없거나, 실제 데이터가 인덱스보다 최신이면 다시 만든다."""
    f = index_dir / "index.faiss"
    if rebuild or not f.exists():
        return True
    return DATA.exists() and DATA.stat().st_mtime > f.stat().st_mtime


def load_data() -> pd.DataFrame:
    if DATA.exists():
        print(f"실제 데이터 사용: {DATA}")
        return load_unified(DATA)
    print("data/processed/cleaned.csv 가 없어 샘플 습득물 15건으로 실행합니다.")
    api = pd.DataFrame([
        dict(source="police", atcId=f"DEMO{i}", fdSn="1", fdPrdtNm=n, prdtClNm=c, clrNm=col,
             fdSbjt=t, depPlace=pl, fdYmd=d, fdFilePathImg=None)
        for i, (n, c, col, t, pl, d) in enumerate(SAMPLE_FOUND)
    ])
    return unify([normalize_api(api)])


def print_results(results: list[dict]) -> None:
    if not results:
        print("  결과 없음")
    for r in results:
        print(f"  {r['rank']}. [{r['score']:.3f}] {r['item_name']}  "
              f"| {r.get('category_main')} | {r.get('color')} | {r.get('region')} | {r.get('date')} | {r.get('place')}")


def text_demo(rebuild: bool, top_k: int) -> None:
    from findyou.matching.text_index import TextIndex

    if needs_rebuild(TEXT_INDEX, rebuild):
        print("텍스트 인덱스 만드는 중... (첫 실행은 모델 다운로드로 1~2분 걸림)")
        TextIndex.build(load_data()).save(TEXT_INDEX)
    idx = TextIndex.load(TEXT_INDEX)
    print(f"\n텍스트 인덱스 {idx.store.index.ntotal}건 로드 완료.")
    print("잃어버린 물건을 설명해 보세요. 예) 지하철에서 검은 지갑 잃어버림 / 하얀 무선 이어폰")
    print("필터 예) 검정 가방 @color=검정 @from=2026-11-05   (종료: 빈 줄 또는 q)\n")

    while True:
        try:
            line = input("검색어> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line or line.lower() == "q":
            break
        words, filters = [], {}
        for w in line.split():
            if w.startswith("@") and "=" in w:
                k, v = w[1:].split("=", 1)
                filters[{"from": "date_from", "to": "date_to"}.get(k, k)] = v
            else:
                words.append(w)
        print_results(idx.search(" ".join(words), top_k=top_k, filters=filters or None))
        print()


def image_demo(image: str, rebuild: bool, top_k: int) -> None:
    from findyou.matching.image_index import ImageIndex

    if needs_rebuild(IMAGE_INDEX, rebuild):
        df = load_data()
        if not df.get("has_image", pd.Series(dtype=bool)).any():
            sys.exit("사진이 있는 데이터가 없습니다. 실제 API 데이터를 수집하고 clean 단계까지 실행한 뒤 다시 시도하세요.")
        ImageIndex.build(df).save(IMAGE_INDEX)
    idx = ImageIndex.load(IMAGE_INDEX)
    print(f"이미지 인덱스 {idx.store.index.ntotal}건에서 '{image}' 와 비슷한 사진 검색:")
    print_results(idx.search(image, top_k=top_k))


def main() -> None:
    p = argparse.ArgumentParser(description="Find you 매칭 데모")
    p.add_argument("--image", help="이미지 검색에 쓸 사진 경로 또는 URL")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("-k", "--top-k", type=int, default=5)
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING)

    if args.image:
        image_demo(args.image, args.rebuild, args.top_k)
    else:
        text_demo(args.rebuild, args.top_k)


if __name__ == "__main__":
    main()
