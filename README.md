# Find you - 분실물 매칭 서비스

사용자가 잃어버린 물건을 **글이나 사진**으로 입력하면, 경찰청 공공데이터의 습득물 중 가장 비슷한 물품을 유사도 순으로 찾아 주는 서비스입니다.

이 저장소는 **데이터 + 매칭 엔진**(팀원 B 담당)입니다. 화면과 백엔드(팀원 A 담당)는 아래 [백엔드에서 사용하기](#백엔드에서-사용하기)의 함수를 호출해서 씁니다.

## 목차
1. [진행 상황](#진행-상황)
2. [빠른 시작 (공유 데이터, 인증키 불필요)](#빠른-시작-공유-데이터-인증키-불필요)
3. [팀원 A 체크리스트](#팀원-a-체크리스트)
4. [백엔드에서 사용하기](#백엔드에서-사용하기)
5. [주의 사항](#주의-사항)
6. [데이터 직접 만들기 (인증키 발급 + 실행 순서)](#데이터-직접-만들기)
7. [동작 방식과 성능](#동작-방식과-성능)
8. [폴더 구조](#폴더-구조)

---

## 진행 상황

| 기능 | 상태 |
|---|---|
| 포털기관 습득물 API 수집 | ✅ 실제 데이터 10,677건 수집 (2026-11-01 ~ 11-07) |
| 경찰관서 습득물 API 수집 | ⚠️ 코드 완료, **실제 데이터 미검증** (인증키 미등록) |
| 가방 분실물 CSV | ⚠️ 파일은 공유 데이터에 포함, **아직 정규화·인덱스에 미반영** |
| 정규화 (날짜·색상·분류·지역 통일) | ✅ |
| 중복·빈 사진·기본 이미지 처리 | ✅ 사진 3,413장 유효 |
| 텍스트 검색 (동의어·색상 반영) | ✅ |
| 사진 검색 + 사진 분석 (종류·대분류·색상) | ✅ |
| 결과 속 개인정보(실명) 가리기 | ❌ 작업 전 |

---

## 빠른 시작 (공유 데이터, 인증키 불필요)

수집·클리닝·인덱스가 끝난 데이터를 압축 파일로 공유합니다. **구글 드라이브 링크는 팀원 B에게 받으세요.** 이 방법이면 인증키 없이 바로 검색할 수 있습니다.

```bash
git clone https://github.com/kgu0209-jnu/find-you.git
cd find-you
pip install -r requirements.txt
```

1. `find-you-data_YYYYMMDD.zip`을 **프로젝트 폴더에 그대로 압축 해제**합니다. 아래처럼 `data/`, `models/`가 `findyou/`와 나란히 있어야 합니다.
   ```
   find-you/
     data/      ← 압축 해제로 생김 (raw, processed, images)
     models/    ← 압축 해제로 생김 (text_index, image_index)
     findyou/
     viewer.py
   ```
2. 아래 명령을 실행하고 브라우저에서 http://127.0.0.1:7860 을 엽니다.
   ```bash
   python viewer.py
   ```
   - **사진으로 찾기**: 습득물 사진을 클릭하면 비슷한 습득물이 순위대로 나옵니다.
   - **내 사진 올리기**: 사진의 물품 종류·색상 분석 결과와 검색 결과가 나옵니다.
   - **글로 찾기**: 동의어·색상이 반영된 검색 결과가 나옵니다.

| 공유 데이터 | 내용 |
|---|---|
| 기간 | 포털기관 습득물 2026-11-01 ~ 11-07 (10,677건, 사진 3,413장) |
| 포함 | `data/raw` 원본, `data/processed` 정규화·클리닝 결과, `data/images` 사진(긴 변 512px), `models` 텍스트·이미지 인덱스 |
| 미포함 | 인증키(`.env`), 경찰관서 습득물 |

> 첫 실행은 모델 다운로드(약 1GB) 때문에 수 분이 걸립니다.

---

## 팀원 A 체크리스트

- [ ] Python 3.11 이상 (개발 환경: Python 3.13, Windows 11). 다른 프로젝트와 버전이 섞이지 않게 가상환경을 추천합니다:
  `python -m venv .venv` → Windows: `.venv\Scripts\activate` / Mac: `source .venv/bin/activate`
- [ ] `pip install -r requirements.txt` 실행 (torch 포함이라 처음엔 수 분 걸림). **pandas 3 이상, numpy 2 이상이어야 공유 인덱스가 열립니다.**
- [ ] 첫 실행 때 인터넷 연결 (모델 약 1GB 다운로드)
- [ ] 공유 데이터 zip을 프로젝트 폴더에 풀었다. **또는** [데이터 직접 만들기](#데이터-직접-만들기)를 따라 했다.
- [ ] `python viewer.py`로 세 탭이 모두 동작하는 것을 확인했다
- [ ] [백엔드에서 사용하기](#백엔드에서-사용하기)의 함수와 결과 필드를 확인했다
- [ ] [주의 사항](#주의-사항)을 읽었다 (특히 개인정보와 모델 로드)
- [ ] 새 데이터를 수집해야 할 때만: 본인 계정으로 인증키를 발급받았다 ([발급 방법](#1-api-인증키-발급))

---

## 백엔드에서 사용하기

```python
from findyou.matching.text_index import TextIndex
from findyou.matching.image_index import ImageIndex
from findyou.matching.analyzer import PhotoAnalyzer

# 서버 시작 시 한 번만 로드 (요청마다 로드하면 매번 20~30초)
text_index = TextIndex.load("models/text_index")
analyzer = PhotoAnalyzer(ImageIndex.load("models/image_index"))

# 글로 검색: 동의어·색상 반영, 필터 가능
results = text_index.search("까만 물병", top_k=10,
                            filters={"record_type": "found", "date_from": "2026-11-01"})

# 사진으로 검색: 사진 분석 + 분류·색상 재정렬 (이미지 bytes, 파일 경로, URL 모두 가능)
analysis, results = analyzer.search(image_bytes_or_path, top_k=8)
# analysis["category"], analysis["color"] → 등록 화면 자동 입력에 활용
```

| 옵션 | 설명 |
|---|---|
| `text_index.search(..., hybrid=False)` | 동의어·색상 가산점 없이 순수 의미 검색 |
| `analyzer.search(..., rerank=False)` | 분류·색상 재정렬 없이 순수 사진 유사도 |

### 결과 필드
결과는 JSON으로 바로 보낼 수 있는 dict 목록입니다.

| 필드 | 설명 |
|---|---|
| `rank` | 순위 (1부터) |
| `score` | 최종 점수 = `similarity` + `bonus` (정렬 기준) |
| `similarity` | 의미/사진 코사인 유사도 |
| `bonus` | 동의어·색상·분류 일치 가산점 |
| `matched` | 일치한 동의어 (글로 검색에서만) |
| `item_id` | 고유 ID (`portal:관리ID-습득순번`). 반환 요청 등에서 물품을 가리킬 때 사용 |
| `source` / `record_type` | 출처(`portal`/`police`/`bag_csv`) / `found`(습득물) 또는 `lost`(분실신고) |
| `item_name`, `category_main`, `category_sub` | 물품명, 대분류, 중분류 |
| `color`, `region`, `place`, `date` | 표준 색상, 시도, 보관장소, 습득일(`YYYY-MM-DD`) |
| `image_url`, `has_image` | 원본 사진 URL, 유효한 사진 여부 |

### 필터
`filters=`에 다음 키를 쓸 수 있습니다: `record_type`, `source`, `category_main`, `color`, `region`, `date_from`, `date_to`.

기본값에서는 값이 "미상"인 항목도 결과에 포함됩니다. 빼려면 `include_unknown=False`를 함께 넣으세요.

### 사진 분석 결과 (`analysis`)

| 키 | 예시 |
|---|---|
| `item_type` | `[("텀블러", 0.83), ("가방", 0.08), ...]` 상위 3개 |
| `category` | `[("기타물품", 0.67), ("쇼핑백", 0.26), ...]` 데이터의 대분류 체계 |
| `color` | `[("검정", 0.74), ("회색", 0.20), ...]` |
| `query_text` | `"검정 텀블러"` 텍스트 검색에 바로 쓸 수 있는 문장 |
| `vector` | 512차원 이미지 벡터 |

---

## 주의 사항

- **개인정보**: 원본 공공데이터의 물품명에 주인 실명이 들어간 경우가 있습니다 (예: "갈색반지갑(홍길동)"). **화면에 표시하기 전에 가려야 합니다.** 엔진 쪽 자동 가리기는 아직 작업 전입니다.
- **모델 로드**: 모델은 서버 시작 시 한 번만 로드하세요. 첫 실행 때 텍스트 모델(`jhgan/ko-sroberta-multitask`, 약 440MB)과 이미지 모델(OpenCLIP `ViT-B-32`, 약 600MB)을 내려받습니다.
- **습득물만 보여 주기**: 습득물(`found`)과 분실신고(`lost`)가 한 인덱스에 섞일 수 있습니다. 사용자에게 습득물만 보여 주려면 `filters={"record_type": "found"}`를 넣으세요.
- **물품명 태그**: `[연락됨]`은 이미 주인과 연락된 물건, `[금고보관]`은 보관 방식입니다. 화면에서 어떻게 보여 줄지 함께 정해야 합니다.
- **사진 표시**: `image_path`는 로컬 파일(`data/images/`)입니다. 웹 화면에는 원본 `image_url`을 쓰거나, 로컬 파일을 정적 파일로 서빙하세요.
- **인증키**: 코드, GitHub, 팀 채팅 어디에도 올리지 마세요. `.env`는 `.gitignore`에 들어 있습니다. 키가 노출되면 마이페이지에서 재발급받으세요.
- **저장소에 없는 것**: `data/`와 `models/`는 용량이 크고 개인정보가 섞여 있어서 저장소에 올리지 않습니다. 공유 zip으로 받거나 직접 만드세요.

---

## 데이터 직접 만들기

새 데이터를 수집하거나 기간을 늘릴 때만 필요합니다.

### 1. API 인증키 발급

| 데이터 | 발급처 | 신청 |
|---|---|---|
| 경찰청 포털기관 습득물 정보조회 (지하철·공항 등) | https://www.data.go.kr/data/15057670/openapi.do | **활용신청 필요** |
| 경찰청 습득물 정보조회 (경찰관서) | https://www.data.go.kr/data/15058696/openapi.do | **활용신청 필요** |
| 경찰청 가방 분실물 신고 합성데이터 (CSV, 26,450행) | https://www.data.go.kr/data/15162012/fileData.do | 불필요. 로그인 후 [다운로드] |

1. [공공데이터포털](https://www.data.go.kr)에 회원가입하고 로그인합니다.
2. 위 두 API 페이지에서 각각 **[활용신청]** 을 누릅니다. **두 API 모두 신청해야** 합니다.
   - 활용목적: "웹 사이트 개발" 또는 "참고자료"
   - 상세기능정보: 전부 체크
   - 라이선스 동의
3. **[마이페이지] → [데이터 활용] → [Open API] → [활용신청 현황]** 에서 승인 여부를 확인합니다. 개발계정은 보통 자동 승인됩니다.
4. 신청한 API를 눌러 **일반 인증키(Decoding)** 를 복사합니다. 키는 계정당 하나라서 두 API에 같은 키를 씁니다.
5. `.env.example`을 `.env`로 복사하고 키를 적습니다.
   ```
   DATA_GO_KR_SERVICE_KEY=복사한키
   ```
6. 키가 작동하는지 습득물 5건만 받아 봅니다.
   ```bash
   python -m findyou.data.collector --source portal --rows 5 --max-pages 1
   python -m findyou.data.collector --source police --rows 5 --max-pages 1
   ```

**자주 나는 오류**

| 메시지 | 원인 | 해결 |
|---|---|---|
| `[30] SERVICE_KEY_IS_NOT_REGISTERED_ERROR` | 등록되지 않은 키 | 승인 직후엔 반영까지 **1~2시간** 걸리기도 합니다. 계속 나면 해당 API를 활용신청했는지, 키를 빠짐없이 복사했는지 확인하세요. |
| `[20] SERVICE_ACCESS_DENIED_ERROR` | 활용신청 안 됨 / 미승인 | 해당 API 활용신청 |
| `[22] LIMITED_NUMBER_OF_SERVICE_REQUESTS_EXCEEDS_ERROR` | 일일 호출 한도 초과 (개발계정 보통 1,000회) | 다음 날 재시도. 호출 한 번에 1,000건씩 받으므로 1주일치는 약 11회입니다. |
| `환경변수 DATA_GO_KR_SERVICE_KEY 가 설정되지 않았습니다` | `.env` 없음 | 위 5번 |

### 2. 실행 순서

```bash
# 1) 수집 (예: 1주일치) → data/raw/found_*.csv
python -m findyou.data.collector --source all --start 20261101 --end 20261107

# 2) 정규화 → data/processed/unified.csv  (가방 CSV 가 없으면 --csv 생략)
python -m findyou.data.normalize --csv "data/raw/경찰청_가방 분실물 신고 합성데이터_20251231.csv" --api "data/raw/found_*.csv"

# 3) 클리닝: 중복 제거, 사진 다운로드·검증 → data/processed/cleaned.csv, data/images/
python -m findyou.data.clean

# 4) 인덱스 구축 → models/
python -m findyou.matching.text_index build
python -m findyou.matching.image_index build

# 5) 확인
python viewer.py      # 웹 뷰어 http://127.0.0.1:7860
python demo.py        # 터미널 검색
```

---

## 동작 방식과 성능

### 처리 흐름
```
공공데이터 API / CSV
  → 수집 (collector)      페이지네이션, 재시도, 에러 코드 처리
  → 정규화 (normalize)    날짜·색상(표준 19색)·분류·지역(17개 시도) 통일
  → 클리닝 (clean)        중복 제거, 사진 검사(OpenCV): 기본 이미지·빈 사진·중복 사진
  → 텍스트 인덱스          ko-sroberta 임베딩 → FAISS            (모든 습득물)
  → 이미지 인덱스          OpenCV 전처리 → OpenCLIP 임베딩 → FAISS (유효한 사진만)
```

### 점수 계산
- **글로 검색**: 최종 점수 = 의미 유사도 + 가산점
  - 동의어 일치 +0.15 (예: "물병" 검색 → "텀블러")
  - 검색어와 똑같은 이름 +0.10 추가
  - 색상 일치 +0.15
  - 동의어 사전은 `findyou/matching/synonyms.py`에서 고칠 수 있고, 인덱스를 다시 만들 필요는 없습니다.
- **사진 검색**: 최종 점수 = 사진 유사도 + 0.15 × P(대분류 일치) + 0.08 × P(색상 일치)
  - 사진 분석은 CLIP 제로샷과, 비슷한 습득물 사진들의 실제 라벨로 하는 이웃 투표를 섞어서 합니다.

### 성능 (포털기관 습득물 10,677건, 사진 3,413장)

| 항목 | 결과 |
|---|---|
| 동의어 검색 (검색어 20개, 상위 10개 중 관련 물품) | 의미 검색만 5.8 → 하이브리드 **9.9** |
| 색상이 들어간 검색어 (상위 10개 중 같은 색) | 8.5 → **9.8** |
| 사진 → 대분류 추정 | 1위 **77%**, 3위 안 **95%** |
| 사진 → 색상 추정 | 1위 **57%**, 3위 안 **80%** |
| 같은 물건을 다시 찍은 사진으로 원본 찾기 | **99/100** |
| 사진 검색 상위 5개 중 같은 대분류 | 66.5% → **73.3%** (재정렬) |
| 검색 속도 (CPU) | 텍스트 약 27ms, 사진 약 60ms |

### 알려진 한계
- **이미지 유사도는 배경 영향을 받습니다.** 같은 보관소의 촬영판이나 바닥에서 찍은 사진끼리 점수가 높게 나옵니다. 분류·색상 재정렬로 일부 보완했습니다.
- **색상 라벨이 등록자마다 다릅니다.** 비슷한 색끼리 헷갈리는 경우가 많습니다 (파랑↔남색, 검정↔회색).
- **동의어 사전에 없는 단어**는 의미 유사도로만 정렬됩니다.

---

## 폴더 구조

```
findyou/
  data/
    collector.py    경찰청 습득물 API 수집
    normalize.py    API + CSV 스키마 통일 (날짜/색상/분류/지역)
    clean.py        중복 제거, 사진 다운로드·검증
  matching/
    common.py       FAISS 저장소, 필터, 결과 포맷
    text_index.py   텍스트 검색 + 동의어 하이브리드 점수
    synonyms.py     물품 동의어 사전 (텀블러=물병=물통 …)
    image_index.py  OpenCV 전처리 + OpenCLIP 이미지 검색
    analyzer.py     사진 → 물품 종류·대분류·색상 추정 + 재정렬
viewer.py           웹 뷰어 (Gradio)
demo.py             터미널 검색 데모
requirements.txt
.env.example        인증키 설정 예시 (.env 로 복사해서 사용)
```
