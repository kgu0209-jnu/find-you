"""
개인정보 가리기 - 물품명 텍스트와 사진 속의 이름·연락처·학번·카드번호 등

텍스트 (mask_text)
    전화번호      010-1234-5678 → 010-****-****
    주민등록번호  900101-1234567 → ******-*******
    카드번호      1234-5678-9012-3456 → ****-****-****-****
    학번·긴 숫자  20231234 → ********   (7자리 이상 연속 숫자)
    이메일        abc@x.com → ***@***
    이름          '반지갑(김*빈)' → '반지갑(김**)', '갈색반지갑(홍길동)' → '갈색반지갑(홍**)'
                  - 괄호 안 / 쉼표로 나뉜 2~4글자 한글 중 '흔한 성씨로 시작'하고
                    '데이터 전체에서 드물게 나오는' 단어만 이름으로 본다.
                    (이어폰·이마트처럼 성씨 글자로 시작하는 일반 단어는 여러 물품에 반복되므로 제외)

사진 (mask_image)
    OCR(RapidOCR) 로 글자 영역을 찾아 가우시안 블러.
    - 숫자 4개 이상, 이메일, 전화번호 형태가 있는 글자 → 가림 (학번, 연락처, 카드번호)
    - 신분증·카드·증명서류 물품은 글자 영역 전부 가림 (OCR 이 한글 이름을 잘 못 읽어서 보수적으로)
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, Optional

import cv2
import numpy as np

# 흔한 성씨 (인구 상위 약 60개)
SURNAMES = set(
    "김이박최정강조윤장임한오서신권황안송류전홍고문양손배백허유남심노하곽성차주우구민진나지엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용예봉경"
)
MASK_MARKS = "*xX○●0OＸ×"

_PHONE = re.compile(r"(01[016789])[-.\s]?(\d{3,4})[-.\s]?(\d{4})")
_RRN = re.compile(r"\d{6}\s?-\s?[1-4]\d{6}")
_CARD = re.compile(r"\b(?:\d{4}[-\s]){3}\d{4}\b")
_LONG_DIGITS = re.compile(r"(?<!\d)\d{7,}(?!\d)")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PAREN = re.compile(r"[\(\[]([^()\[\]]*)[\)\]]")
_HANGUL_TOKEN = re.compile(r"[가-힣][가-힣" + re.escape(MASK_MARKS) + r"]{1,3}")


def _mask_name(tok: str) -> str:
    return tok[0] + "*" * (len(tok) - 1)


class TextMasker:
    """데이터 전체 물품명을 보고 '자주 나오는 일반 단어'를 학습한 뒤 이름만 가린다."""

    def __init__(self, corpus: Iterable[str] = (), common_min_count: int = 3):
        counts: Counter = Counter()
        for s in corpus:
            for tok in set(_HANGUL_TOKEN.findall(str(s))):
                counts[tok] += 1
        self.common = {t for t, c in counts.items() if c >= common_min_count}
        # 이름으로 보면 안 되는 알려진 단어 (색상·물품 동의어) - 예: '(오렌지)', '(이어폰)'
        from findyou.data.normalize import COLOR_SYNONYMS
        from findyou.matching.synonyms import SYNONYM_GROUPS

        self.vocab = {w for ws in COLOR_SYNONYMS.values() for w in ws} | {w for ws in SYNONYM_GROUPS.values() for w in ws}

    def _looks_like_name(self, tok: str, person_context: bool) -> bool:
        tok = tok.strip()
        if not (2 <= len(tok) <= 4) or tok[0] not in SURNAMES:
            return False
        # 이미 일부 가려진 이름: 성 + 가림 + (글자|가림)  예) 김*빈, 이x록, 윤00, 최**
        # ('유닛X' 처럼 두 글자 뒤에 X 가 붙은 건 '유닛 없음' 표기라 제외)
        if re.fullmatch(r"[가-힣][" + re.escape(MASK_MARKS) + r"][가-힣" + re.escape(MASK_MARKS) + r"]?", tok):
            return True
        # 가리지 않은 이름: 신분증·카드·지갑류 물품에서만, 3글자 한글, 데이터에서 드문 단어
        if not person_context or not re.fullmatch(r"[가-힣]{3}", tok):
            return False
        if tok in self.common:
            return False
        if tok[-1] in "색용등류형품기증권함봉백지갑폰통병산":  # 일반 명사 끝 글자
            return False
        return True

    def mask(self, text) -> str:
        if text is None or (isinstance(text, float) and np.isnan(text)):
            return text
        s = str(text)
        s = _RRN.sub("******-*******", s)
        s = _CARD.sub("****-****-****-****", s)
        s = _PHONE.sub(lambda m: f"{m.group(1)}-****-****", s)
        s = _EMAIL.sub("***@***", s)
        s = _LONG_DIGITS.sub(lambda m: "*" * len(m.group(0)), s)

        person_context = bool(re.search(r"지갑|카드|증|여권|통장|면허|명함", s))

        def fix_paren(m):
            inner = m.group(1)
            # 쉼표·슬래시·콜론으로만 나눈다 ('타 고객이 습득신고' 같은 문장 속 단어를 이름으로 오인하지 않도록)
            parts = re.split(r"(\s*[,/:]\s*)", inner)
            # (참고) '괄호 안 3글자 한 단어면 물품 종류와 관계없이 이름' 규칙은 실제 데이터 23,255건에서
            #  18건을 바꿨는데 전부 오탐(서랍장, 기침약, 연보라 …)이라 쓰지 않는다.
            out = []
            for p in parts:
                core = p.strip()
                ok = core and core not in self.vocab and self._looks_like_name(core, person_context)
                out.append(p.replace(core, _mask_name(core)) if ok else p)
            return m.group(0)[0] + "".join(out) + m.group(0)[-1]

        s = _PAREN.sub(fix_paren, s)
        # 괄호 밖에 '이름 표기'가 있는 경우 (예: '주민증 김*빈') - 이미 일부 가려진 형태만
        s = re.sub(r"(?<![가-힣])([" + "".join(SURNAMES) + r"][" + re.escape(MASK_MARKS) + r"][가-힣" + re.escape(MASK_MARKS) + r"]?)(?![가-힣])",
                   lambda m: _mask_name(m.group(1)), s)
        return s


# ---------------------------------------------------------------------------
# 사진
# ---------------------------------------------------------------------------
SENSITIVE_CATEGORIES = {"카드", "증명서", "유가증권", "현금"}
SENSITIVE_WORDS = re.compile(r"신분증|주민|면허|학생증|사원증|여권|카드|통장")

_ocr = None
MAX_BOX_FRAC = 0.15


def get_ocr():
    global _ocr
    if _ocr is None:
        from rapidocr import RapidOCR

        _ocr = RapidOCR()
    return _ocr


def _sensitive_text(t: str) -> bool:
    return (len(re.findall(r"\d", t)) >= 4 or bool(_EMAIL.search(t)) or bool(_PHONE.search(t)))


def mask_image(img: np.ndarray, *, mask_all_text: bool = False, pad: int = 6) -> tuple[np.ndarray, int]:
    """사진의 민감 글자 영역을 블러 처리. (가린 이미지, 가린 영역 수) 반환."""
    out = get_ocr()(img)
    if out is None or out.boxes is None or len(out.boxes) == 0:
        return img, 0
    img = img.copy()
    h, w = img.shape[:2]
    n = 0
    for box, txt in zip(out.boxes, out.txts):
        if not (mask_all_text or _sensitive_text(str(txt))):
            continue
        pts = np.asarray(box, dtype=np.int32)
        x0, y0 = np.maximum(pts.min(0) - pad, 0)
        x1, y1 = np.minimum(pts.max(0) + pad, [w, h])
        if x1 <= x0 or y1 <= y0:
            continue
        # OCR 이 사진 전체(또는 큰 덩어리)를 글자 하나로 오인하는 경우가 있다 (예: 카드지갑 사진 전체를 'M' 으로).
        # 실제 글자 줄은 사진의 일부분이므로, 사진 면적의 15% 를 넘는 상자는 가리지 않는다.
        if (x1 - x0) * (y1 - y0) > MAX_BOX_FRAC * w * h:
            continue
        roi = img[y0:y1, x0:x1]
        k = max(15, (max(x1 - x0, y1 - y0) // 3) | 1)
        img[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (k, k), 0)
        n += 1
    return img, n


def needs_full_text_mask(category_main: Optional[str], item_name: Optional[str]) -> bool:
    return (category_main in SENSITIVE_CATEGORIES) or bool(SENSITIVE_WORDS.search(str(item_name or "")))


# ---------------------------------------------------------------------------
# 직접 확인용 명령
#   python -m findyou.data.pii 사진.jpg [사진2.jpg ...] [--all-text] [--out 폴더]
#   python -m findyou.data.pii --text "갈색반지갑(홍길동) 010-1234-5678"
# 사진은 이 PC 안에서만 처리된다 (OCR 모델도 로컬). 결과: 폴더/masked_이름.jpg, 폴더/compare_이름.jpg(왼쪽 원본 | 오른쪽 결과)
# ---------------------------------------------------------------------------
def _cli(argv=None) -> None:
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description="개인정보 가리기 직접 확인")
    p.add_argument("images", nargs="*", help="확인할 사진 경로")
    p.add_argument("--all-text", action="store_true", help="신분증·카드처럼 글자를 전부 가리기")
    p.add_argument("--out", default="masking_check", help="결과 저장 폴더 (기본: masking_check)")
    p.add_argument("--text", help="물품명 텍스트 가리기 확인")
    args = p.parse_args(argv)

    if args.text:
        print(f"[텍스트] {args.text}\n      → {TextMasker().mask(args.text)}")
    if not args.images:
        return
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in args.images:
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)  # 한글 경로 대응
        if img is None:
            print(f"[사진] {path}: 열 수 없음")
            continue
        ocr = get_ocr()(img)
        print(f"\n[사진] {path}")
        if ocr is None or ocr.txts is None or len(ocr.txts) == 0:
            print("  OCR 이 찾은 글자 없음")
        else:
            for t in ocr.txts:
                mark = "가림" if (args.all_text or _sensitive_text(str(t))) else "그대로"
                print(f"  [{mark}] {t}")
        masked, n = mask_image(img, mask_all_text=args.all_text)
        stem = Path(path).stem
        cv2.imencode(".jpg", masked)[1].tofile(str(out_dir / f"masked_{stem}.jpg"))
        h = 480
        def fit(x):
            return cv2.resize(x, (max(1, round(x.shape[1] * h / x.shape[0])), h))
        gap = np.full((h, 12, 3), 255, np.uint8)
        cv2.imencode(".jpg", np.hstack([fit(img), gap, fit(masked)]))[1].tofile(str(out_dir / f"compare_{stem}.jpg"))
        print(f"  → 가린 영역 {n}개 | 결과: {out_dir / f'masked_{stem}.jpg'} | 비교: {out_dir / f'compare_{stem}.jpg'}")


if __name__ == "__main__":
    _cli()
