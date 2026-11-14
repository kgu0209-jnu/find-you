# Find you - 분실물 매칭 서비스

사용자가 잃어버린 물건을 **글이나 사진**으로 입력하면, 경찰청 공공데이터의 습득물 중 가장 비슷한 물품을 유사도 순으로 찾아 주는 서비스입니다.

이 저장소는 **데이터 + 매칭 엔진**(팀원 B 담당)입니다.
- 공공데이터 API 수집
- 데이터 정규화와 클리닝
- 텍스트·이미지 임베딩
- FAISS 검색
- 사진 분석과 재정렬

## 구조

```
findyou/
  data/
    collector.py    경찰청 습득물 API 수집 (페이지네이션, 재시도, 에러 처리)
    normalize.py    API + CSV 를 하나의 스키마로 통일 (날짜/색상/분류/지역)
    clean.py        중복 레코드 제거, 사진 다운로드·검증 (기본 이미지/빈 사진/중복 사진)
  matching/
    common.py       FAISS 저장소, 메타데이터 필터, 결과 포맷
    text_index.py   Sentence Transformers 텍스트 검색 + 동의어 하이브리드 점수
    synonyms.py     물품 동의어 사전 (텀블러=물병=물통 …)
    image_index.py  OpenCV 전처리 + OpenCLIP 이미지 검색
    analyzer.py     사진 → 물품 종류·대분류·색상 추정 + 재정렬
demo.py             터미널 검색 데모
viewer.py           웹 뷰어 (Gradio)
```

## 데이터 소스

| 데이터 | 형식 | 비고 |
|---|---|---|
| [경찰청 포털기관 습득물](https://www.data.go.kr/data/15057670/openapi.do) | XML API | 지하철·공항 등. 사진 일부 |
| [경찰청 습득물](https://www.data.go.kr/data/15058696/openapi.do) | XML API | 경찰서 접수. 기본 이미지 많음 |
| [경찰청 가방 분실물 신고 합성데이터](https://www.data.go.kr/data/15162012/fileData.do) | CSV | 텍스트만, 분실신고 (`record_type=lost`) |

## 설치

```bash
pip install -r requirements.txt
```

1. [공공데이터포털](https://www.data.go.kr)에서 위 두 API에 활용신청을 하고, 마이페이지에서 **일반 인증키(Decoding)** 를 복사합니다.
2. `.env.example`을 `.env`로 복사하고 키를 적습니다. `.env`는 git에 올라가지 않습니다.

```
DATA_GO_KR_SERVICE_KEY=발급받은키
```

## 실행 순서

```bash
# 1. 수집 (예: 1주일치)
python -m findyou.data.collector --source all --start 20261101 --end 20261107

# 2. 정규화 (가방 CSV 는 data/raw/ 에 직접 내려받아 둔다. 없으면 --csv 생략)
python -m findyou.data.normalize --csv data/raw/가방분실물.csv --api "data/raw/found_*.csv"

# 3. 클리닝 (사진 다운로드·검증)
python -m findyou.data.clean

# 4. 인덱스 구축
python -m findyou.matching.text_index build
python -m findyou.matching.image_index build

# 5. 확인
python viewer.py      # http://127.0.0.1:7860
python demo.py        # 터미널 검색
```

`data/`와 `models/`는 용량이 크고, 물품명에 실명 같은 개인정보가 섞여 있어서 저장소에 포함하지 않았습니다. 위 순서를 실행하면 각자 컴퓨터에 생성됩니다.

## 백엔드에서 사용하기 (팀원 A용)

```python
from findyou.matching.text_index import TextIndex
from findyou.matching.image_index import ImageIndex
from findyou.matching.analyzer import PhotoAnalyzer

# 서버 시작 시 한 번만 로드
text_index = TextIndex.load("models/text_index")
analyzer = PhotoAnalyzer(ImageIndex.load("models/image_index"))

# 글로 검색: 동의어·색상 반영, 필터 가능
results = text_index.search("까만 물병", top_k=10,
                            filters={"record_type": "found", "date_from": "2026-11-01"})

# 사진으로 검색: 사진 분석 + 분류·색상 재정렬
analysis, results = analyzer.search(image_bytes_or_path, top_k=8)
# analysis["category"], analysis["color"] → 등록 화면 자동 입력에 활용
```

결과는 JSON으로 바로 보낼 수 있는 dict 목록입니다.
- 공통 필드: `rank`, `score`, `similarity`, `bonus`, `item_id`, `item_name`, `category_main`, `color`, `date`, `place`, `image_url`
- 글로 검색에서만 오는 필드: `matched` (일치한 동의어)

## 성능 (포털기관 습득물 10,677건, 사진 3,413장 기준)

| 항목 | 결과 |
|---|---|
| 동의어 검색 (검색어 20개, 상위 10개 중 관련 물품) | 의미 검색만 5.8 → 하이브리드 **9.9** |
| 색상이 들어간 검색어 (상위 10개 중 같은 색) | 8.5 → **9.8** |
| 사진 → 대분류 추정 | 1위 **77%**, 3위 안 **95%** |
| 사진 → 색상 추정 | 1위 **57%**, 3위 안 **80%** |
| 같은 물건을 다시 찍은 사진으로 원본 찾기 | **99/100** (재정렬 적용) |
| 사진 검색 상위 5개 중 같은 대분류 | 66.5% → **73.3%** (재정렬) |
| 검색 속도 | 텍스트 약 27ms, 사진 약 60ms (CPU) |

## 알려진 한계

- **이미지 유사도는 배경 영향을 받습니다.** 같은 보관소의 촬영판이나 바닥 위에서 찍은 사진끼리 점수가 높게 나옵니다. 분류·색상 재정렬로 일부 보완했습니다.
- **색상 라벨이 등록자마다 다릅니다.** 비슷한 색끼리 헷갈리는 경우가 많습니다 (파랑↔남색, 검정↔회색).
- **동의어 사전에 없는 단어**는 의미 유사도로만 정렬됩니다. 사전은 `findyou/matching/synonyms.py`에서 추가하면 되고, 인덱스를 다시 만들 필요는 없습니다.
- **결과에 개인정보가 들어 있습니다.** 물품명에 주인 실명이 포함된 경우가 있으므로, 화면에 표시하기 전에 가려야 합니다.
