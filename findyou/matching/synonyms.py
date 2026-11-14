"""
물품 동의어 사전 - 같은 물건을 부르는 여러 이름을 하나의 '개념'으로 묶는다.

    텀블러 = 물병 = 물통 = 보온병 = 워터보틀 ...

사용처 (text_index.TextIndex.search)
    1) 검색어에서 개념을 찾는다            "물병 잃어버렸어요" → {텀블러}
    2) 같은 개념이 들어간 습득물을 후보에 반드시 포함시킨다 (의미 검색 상위에 없어도)
    3) 점수 = 의미 유사도 + 개념 일치 가산점 (+ 색상 일치 가산점) 으로 다시 정렬

사전 고치는 법
    - 그룹을 추가/수정하면 인덱스를 다시 만들 필요 없음 (검색 시점에 매칭)
    - 두 글자 이상 단어만 넣는다. 한 글자(예: '키', '폰', '백')는 '키보드', '카키', '쇼핑백' 같은
      다른 단어 속에서도 잡혀 오매칭이 생긴다.
    - 띄어쓰기 차이는 자동으로 무시한다 ('차 키' == '차키').
"""

from __future__ import annotations

import re
from functools import lru_cache

from findyou.data.normalize import COLOR_SYNONYMS

# 개념 이름 → 같은 물건을 가리키는 표현들 (개념 이름 자신도 포함)
SYNONYM_GROUPS: dict[str, list[str]] = {
    "텀블러": ["텀블러", "물병", "물통", "보온병", "보냉병", "워터보틀", "보틀", "스탠리", "써모스", "물컵"],
    "휴대폰": ["휴대폰", "핸드폰", "스마트폰", "휴대전화", "아이폰", "갤럭시", "폴더폰", "플립", "핸폰"],
    "이어폰": ["이어폰", "에어팟", "버즈", "무선이어폰", "블루투스이어폰", "이어버드", "유닛"],
    "헤드폰": ["헤드폰", "헤드셋", "에어팟맥스"],
    "지갑": ["지갑", "반지갑", "장지갑", "카드지갑", "머니클립", "동전지갑", "명함지갑", "월렛"],
    "가방": ["가방", "백팩", "배낭", "책가방", "숄더백", "크로스백", "토트백", "에코백", "핸드백",
           "서류가방", "보스턴백", "힙색", "슬링백", "캐리어"],
    "쇼핑백": ["쇼핑백", "종이가방", "비닐봉투", "비닐봉지", "봉투", "봉지"],
    "외투": ["외투", "패딩", "점퍼", "잠바", "자켓", "재킷", "코트", "아우터", "바람막이", "야상", "후리스", "플리스"],
    "상의": ["티셔츠", "셔츠", "맨투맨", "후드티", "후드", "니트", "스웨터", "가디건"],
    "모자": ["모자", "비니", "캡모자", "야구모자", "버킷햇", "벙거지", "털모자"],
    "목도리": ["목도리", "머플러", "스카프", "넥워머"],
    "장갑": ["장갑", "글러브"],
    "우산": ["우산", "양산", "장우산", "단우산", "접이식우산", "3단우산", "2단우산"],
    "안경": ["안경", "선글라스", "썬글라스", "고글"],
    "열쇠": ["열쇠", "차키", "자동차키", "스마트키", "카드키", "현관키", "자동차열쇠"],
    "신분증": ["신분증", "주민등록증", "주민증", "운전면허", "면허증", "학생증", "여권", "외국인등록증", "사원증"],
    "카드": ["신용카드", "체크카드", "교통카드", "티머니", "카드"],
    "보조배터리": ["보조배터리", "배터리팩", "파워뱅크", "보조배터리팩"],
    "충전기": ["충전기", "충전케이블", "케이블", "어댑터", "충전선"],
    "시계": ["시계", "손목시계", "스마트워치", "애플워치", "갤럭시워치"],
    "노트북": ["노트북", "랩탑", "맥북", "그램"],
    "태블릿": ["태블릿", "아이패드", "갤럭시탭", "패드"],
    "전자담배": ["전자담배", "아이코스", "릴하이브리드", "베이프", "궐련형"],
    "화장품": ["화장품", "립스틱", "틴트", "쿠션", "파우치", "향수"],
    "인형": ["인형", "키링", "열쇠고리", "봉제인형"],
    "책": ["책", "도서", "교재", "노트", "다이어리", "수첩"],
    "현금": ["현금", "지폐", "동전", "만원권", "오만원"],
}

_ONE_CHAR_OK = {"책"}  # 한 글자지만 오매칭 위험이 적은 예외


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s)).lower()


@lru_cache(maxsize=1)
def _term_index() -> list[tuple[str, str]]:
    """(정규화된 표현, 개념) - 긴 표현부터 (예: '자동차키' 를 '차키' 보다 먼저)."""
    pairs = []
    for concept, terms in SYNONYM_GROUPS.items():
        for t in set(terms) | {concept}:
            n = _norm(t)
            if len(n) >= 2 or n in _ONE_CHAR_OK:
                pairs.append((n, concept))
    return sorted(pairs, key=lambda x: -len(x[0]))


def find_concept_terms(text: str) -> dict[str, set[str]]:
    """텍스트 안의 개념들 → {개념: 일치한 표현 전부}. 예) '배낭 (기타가방)' → {'가방': {'배낭', '가방'}}"""
    if not text:
        return {}
    s = _norm(text)
    found: dict[str, set[str]] = {}
    for term, concept in _term_index():  # 긴 표현부터
        if term in s:
            found.setdefault(concept, set()).add(term)
            # 일치한 부분은 지워서, 그 안의 짧은 표현이 다른 개념으로 또 잡히지 않게 한다
            # 예) '카드지갑' → 지갑 (O), 그 안의 '카드' → 카드 (X)
            s = s.replace(term, "|")
    return found


def find_concepts(text: str) -> dict[str, str]:
    """텍스트 안의 개념들 → {개념: 대표로 일치한 표현(가장 긴 것)}."""
    return {c: max(ts, key=len) for c, ts in find_concept_terms(text).items()}


def expand_query(query: str) -> tuple[str, dict[str, str]]:
    """검색어 + 같은 개념의 대표 동의어 몇 개를 붙인 문장 (임베딩용).

    예) "물병 잃어버림" → "물병 잃어버림 텀블러 물통 보온병"
    """
    concepts = find_concepts(query)
    extra = []
    for c in concepts:
        for t in [c] + SYNONYM_GROUPS[c][:4]:
            if _norm(t) not in _norm(query) and t not in extra:
                extra.append(t)
    return (query + " " + " ".join(extra)).strip(), concepts


# 색상 단어 (검색어에서 색을 찾을 때. normalize_color 는 '남자' → 남색 같은 오매칭이 있어 엄격하게 따로 처리)
_COLOR_WORDS = sorted(
    {(_norm(s), c) for c, syns in COLOR_SYNONYMS.items() if c != "기타" for s in syns + [c] if len(_norm(s)) >= 2}
    | {("까만", "검정"), ("까망", "검정"), ("새까만", "검정"), ("하얀", "흰색"), ("흰", "흰색"), ("빨간", "빨강"),
       ("노란", "노랑"), ("파란", "파랑"), ("검은", "검정")},
    key=lambda x: -len(x[0]),
)


def detect_colors(query: str) -> set[str]:
    """검색어의 색상 → 표준 색상명 집합. 예) '까만 텀블러' → {'검정'}"""
    out = set()
    for tok in str(query).split():
        t = _norm(tok)
        for w, c in _COLOR_WORDS:
            if t.startswith(w):
                out.add(c)
                break
    return out
