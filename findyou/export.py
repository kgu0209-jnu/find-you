"""
데이터 파일 제공 + 정답(평가) 데이터 제작

    python -m findyou.export                     # data/export/ 에 생성 + 검증
    python -m findyou.export --validate-only     # 검증만

생성물 (data/export/)
    items.json        습득물 목록 (게시글 ID, 출처, 종류·건물·날짜·색상, 사진 경로, 개인정보 가림 여부)
    images/items/     습득물 사진 (개인정보 가린 사본)
    images/queries/   평가용 '분실자 사진' (같은 물건을 다른 각도·밝기로 다시 찍은 것처럼 변형)
    eval_cases.json   평가 사례 - 분실 신고(질의)와 습득물(정답)이 같은 물건인지 표시
    SOURCES.md        데이터 출처

평가 사례 종류 (eval_cases.json 의 type)
    same_photo_text   같은 물건: 변형 사진 + 분실자 말투 설명
    same_text_only    같은 물건: 사진 없이 설명만 (사진 없는 습득물 포함)
    same_photo_only   같은 물건: 사진만
    noans_holdout     정답 없음: 정답 습득물을 검색 대상에서 뺀 상태 (비슷한 물건은 남아 있음)
    noans_absent      정답 없음: 데이터에 아예 없는 종류의 물건 (보청기, 드론 …)
    모든 '같은 물건' 사례에는 hard_negatives(같은 대분류·색상의 비슷하지만 다른 습득물)를 함께 기록한다.

⚠️ 실제 분실-습득 짝 데이터가 없어서 질의는 '합성'이다. 사진은 원본 습득물 사진을 기하·색 변형한 것이고,
   설명은 동의어·구어체 색상·장소 표현을 섞은 템플릿으로 만든다. 실제 분실자 사진(다른 날, 다른 배경)보다 쉬운 편이다.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd

from findyou.data.normalize import UNKNOWN, load_unified


logger = logging.getLogger(__name__)

EXPORT_DIR = Path("data/export")

SOURCES = {
    "portal": {
        "name": "경찰청 포털기관 습득물 정보조회 서비스",
        "provider": "경찰청 (공공데이터포털)",
        "url": "https://www.data.go.kr/data/15057670/openapi.do",
        "endpoint": "https://apis.data.go.kr/1320000/LosPtfundInfoInqireService/getPtLosfundInfoAccToClAreaPd",
        "license": "공공데이터포털 이용허락범위 (출처표시)",
    },
    "police": {
        "name": "경찰청 습득물 정보조회 서비스 (경찰관서)",
        "provider": "경찰청 (공공데이터포털)",
        "url": "https://www.data.go.kr/data/15058696/openapi.do",
        "endpoint": "https://apis.data.go.kr/1320000/LosfundInfoInqireService/getLosfundInfoAccToClAreaPd",
        "license": "공공데이터포털 이용허락범위 (출처표시)",
    },
}

COLOR_WORDS = {
    "검정": ["검정", "검은색", "까만", "블랙"], "흰색": ["흰색", "하얀", "화이트"], "회색": ["회색", "그레이"],
    "빨강": ["빨간", "빨간색", "레드"], "주황": ["주황색", "오렌지색"], "노랑": ["노란", "노란색"],
    "초록": ["초록색", "녹색"], "파랑": ["파란", "파란색", "블루"], "하늘": ["하늘색"], "보라": ["보라색"],
    "분홍": ["분홍색", "핑크"], "갈색": ["갈색", "브라운"], "은색": ["은색", "실버"], "금색": ["금색"],
    "남색": ["남색", "네이비"], "베이지": ["베이지"], "카키": ["카키색"], "투명": ["투명한"],
}
_ALL_COLOR_TOKENS = sorted({w for ws in COLOR_WORDS.values() for w in ws} | set(COLOR_WORDS) |
                           {"검은", "흰", "검정색", "흰색", "회색", "파랑색", "빨강색"}, key=len, reverse=True)

# 데이터에 없는지 확인한 뒤 '정답 없음' 사례로 쓰는 물건들
ABSENT_CANDIDATES = ["보청기", "드론", "전동킥보드", "골프공", "틀니", "강아지 목줄", "유모차", "무전기", "낚싯대",
                     "스노보드", "바둑판", "현미경", "청진기", "하모니카", "캠핑의자", "돗자리", "보행보조기", "망원경",
                     "스케이트보드", "전자피아노", "카메라 삼각대", "공구함", "아기띠", "등산스틱"]

TEMPLATES_WITH_PLACE = [
    "{date} {place}에서 {color} {name} 잃어버렸어요",
    "{place} 근처에서 {name} 분실했습니다. 색은 {color_n}이에요",
    "{color} {name} 찾고 있어요. {date} {place}에서 잃어버린 것 같아요",
]
TEMPLATES = [
    "{color} {name} 잃어버렸어요",
    "{name} 분실했어요. {color_n}이에요",
    "{date}에 {color} {name} 잃어버렸습니다",
    "{name} 찾아요 ({color_n})",
]


# ---------------------------------------------------------------------------
# 사진 / 설명 만들기
# ---------------------------------------------------------------------------
def reshoot(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """같은 물건을 '다른 각도·거리·조명'에서 다시 찍은 것처럼 변형 (원근, 회전, 잘림, 밝기·색온도, 흐림, 노이즈)."""
    h, w = img.shape[:2]
    d = 0.12
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = (src + rng.uniform(-d, d, (4, 2)) * [w, h]).astype(np.float32)
    out = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REFLECT)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-25, 25), rng.uniform(0.8, 1.15))
    out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    y0, x0 = int(h * rng.uniform(0, .12)), int(w * rng.uniform(0, .12))
    out = out[y0:h - int(h * rng.uniform(0, .12)), x0:w - int(w * rng.uniform(0, .12))]
    out = cv2.convertScaleAbs(out, alpha=rng.uniform(.7, 1.25), beta=rng.uniform(-30, 30))
    out = np.clip(out.astype(np.float32) * rng.uniform(.88, 1.12, 3), 0, 255).astype(np.uint8)  # 색온도
    if rng.random() < .4:
        out = cv2.GaussianBlur(out, (5, 5), 0)
    out = np.clip(out + rng.normal(0, 4, out.shape), 0, 255).astype(np.uint8)
    return out


def core_name(item_name: str, category_sub: Optional[str]) -> str:
    """'(19) 검정 물병 뚜껑[연락됨]' → '물병 뚜껑' (번호·괄호·색 단어 제거)."""
    s = str(item_name or "")
    s = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", s)
    s = re.sub(r"^\s*[#\d\-.]+\s*", " ", s)
    for c in _ALL_COLOR_TOKENS:
        s = re.sub(rf"{c}(색)?", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" ,./")
    if len(s) < 2:
        s = str(category_sub or "") if category_sub and category_sub not in ("기타", UNKNOWN) else s
    return s or "물건"


# 평가 질의용 '서로 바꿔 불러도 같은 물건'인 이름들.
# 검색 엔진의 동의어 사전(synonyms.py)은 '주민등록증·학생증'처럼 같은 계열을 넓게 묶어서, 그걸로 질의를 만들면
# 물건이 바뀌고(주민등록증 → 학생증) 엔진에 유리한 평가가 된다. 그래서 평가용은 따로, 좁게 정의한다.
EVAL_SAME_NAMES = [
    ["텀블러", "물병", "보온병", "물통", "워터보틀"], ["휴대폰", "핸드폰", "스마트폰", "휴대전화"],
    ["무선이어폰", "블루투스 이어폰", "이어버드"], ["목도리", "머플러"], ["보조배터리", "배터리팩", "파워뱅크"],
    ["노트북", "랩탑"], ["백팩", "배낭", "책가방"], ["점퍼", "잠바"], ["자켓", "재킷"], ["선글라스", "썬글라스"],
    ["차키", "자동차키", "자동차 열쇠", "차 키"], ["쇼핑백", "종이가방"], ["비닐봉투", "비닐봉지"],
    ["카드지갑", "카드 지갑"], ["장지갑", "긴 지갑"], ["반지갑", "접는 지갑"], ["에어팟", "애플 이어폰"],
    ["체크카드", "직불카드"], ["교통카드", "티머니"], ["캡모자", "야구모자"], ["털모자", "니트 모자"],
]


def vary_name(name: str, rng: random.Random) -> str:
    """절반 확률로 이름 속 단어를 '같은 물건의 다른 이름'으로 바꾼다 (예: 물병 → 텀블러, 잠바 → 점퍼)."""
    if rng.random() < .5:
        return name
    compact = re.sub(r"\s+", "", name)
    for group in EVAL_SAME_NAMES:
        for term in sorted(group, key=len, reverse=True):
            t = term.replace(" ", "")
            if t in compact:
                alts = [g for g in group if g.replace(" ", "") != t] or [g for g in group if g != term]
                if not alts:
                    return name
                alt = rng.choice(alts)
                return name.replace(term, alt, 1) if term in name else compact.replace(t, alt, 1)
    return name


def lost_phrase(row: pd.Series, rng: random.Random, with_place: bool) -> str:
    name = vary_name(core_name(row["item_name"], row.get("category_sub")), rng)
    color = row["color"]
    known = color not in (UNKNOWN, "기타")
    color_w = rng.choice(COLOR_WORDS.get(color, [color])) if known else ""            # 까만, 블랙, 검은색 …
    color_n = (color if color.endswith("색") or color == "투명" else color + "색") if known else ""  # 검정색, 흰색 …
    d = pd.to_datetime(row["date"]) - timedelta(days=rng.randint(0, 2)) if pd.notna(row["date"]) else None
    date = f"{d.month}월 {d.day}일" if d is not None else "며칠 전"
    place = None
    b = str(row.get("building") or "")
    if with_place:
        if re.search(r"역$|역\s|공항|터미널", b):
            place = re.sub(r"\s*유실물.*$", "", b)
        elif row.get("region") not in (None, UNKNOWN):
            place = row["region"]
    tpl = rng.choice(TEMPLATES_WITH_PLACE if place else TEMPLATES)
    text = tpl.format(date=date, place=place, color=color_w, color_n=color_n, name=name)
    if not known:  # 색을 모를 때 어색한 부분 정리
        text = re.sub(r"\.?\s*색은 이에요|\.?\s*이에요$|\s*\(\)", "", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# 내보내기
# ---------------------------------------------------------------------------
def _item_record(r: pd.Series, image_rel: Optional[str]) -> dict:
    src_id = str(r["item_id"]).split(":", 1)[1] if ":" in str(r["item_id"]) else str(r["item_id"])
    atc, _, sn = src_id.rpartition("-")
    return {
        "id": r["item_id"],
        "source": r["source"],
        "source_ref": {"atcId": atc, "fdSn": sn},
        "record_type": r["record_type"],
        "item_name": r["item_name"],
        "category_main": r["category_main"], "category_sub": None if pd.isna(r["category_sub"]) else r["category_sub"],
        "color": r["color"], "color_raw": None if pd.isna(r["color_raw"]) else r["color_raw"],
        "date": None if pd.isna(r["date"]) else pd.Timestamp(r["date"]).strftime("%Y-%m-%d"),
        "building": None if pd.isna(r.get("building")) else r["building"],
        "place": None if pd.isna(r["place"]) else r["place"],
        "region": r["region"],
        "image": image_rel,
        "image_url": None if pd.isna(r["image_url"]) else r["image_url"],
        "image_status": r.get("image_status"),
        "image_dup_of": None if pd.isna(r.get("image_dup_of")) else r["image_dup_of"],
        "pii_masked": bool(r.get("pii_masked", False)) or bool(pd.to_numeric(r.get("image_masked_regions"), errors="coerce") > 0),
    }


def build_export(data_path: str | Path = "data/processed/cleaned.csv", out_dir: str | Path = EXPORT_DIR,
                 *, n_photo_text: int = 150, n_text_only: int = 150, n_photo_only: int = 100,
                 n_holdout: int = 100, n_absent: int = 40, seed: int = 42) -> dict:
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    (out / "images" / "items").mkdir(parents=True)
    (out / "images" / "queries").mkdir(parents=True)

    df = load_unified(data_path)
    df = df[df["record_type"].eq("found")].reset_index(drop=True)
    rng, nrng = random.Random(seed), np.random.default_rng(seed)

    # 1) items.json + images/items
    items = []
    for _, r in df.iterrows():
        rel = None
        p = r.get("image_path")
        if r.get("image_status") == "ok" and isinstance(p, str) and Path(p).exists():
            rel = f"images/items/{Path(p).name}"
            shutil.copyfile(p, out / rel)
        items.append(_item_record(r, rel))
    by_id = {it["id"]: it for it in items}

    # 같은 물건으로 볼 ID 묶음 (중복 사진으로 표시된 재등록 포함)
    dup_groups: dict[str, set] = {}
    for it in items:
        rep = it["image_dup_of"] or it["id"]
        dup_groups.setdefault(rep, set()).add(it["id"])
    def equivalents(iid):
        rep = by_id[iid]["image_dup_of"] or iid
        return sorted(dup_groups.get(rep, {iid}))

    photo_ok = df[df["image_status"].eq("ok") & df["image_dup_of"].isna() & df["category_main"].ne("기타물품")]
    photo_any = df[df["image_status"].eq("ok") & df["image_dup_of"].isna()]
    no_photo = df[~df["image_status"].eq("ok")]

    def hard_negs(r, k=5):
        cand = df[(df["category_main"] == r["category_main"]) & (df["color"] == r["color"]) & (df["item_id"] != r["item_id"])]
        return cand.sample(min(k, len(cand)), random_state=rng.randint(0, 10**6))["item_id"].tolist()

    cases = []
    def add_case(ctype, r=None, *, text=None, img_src=None, answer=True, exclude=None, note=""):
        cid = f"C{len(cases) + 1:04d}"
        q_img = None
        if img_src is not None:
            img = cv2.imdecode(np.fromfile(img_src, np.uint8), cv2.IMREAD_COLOR)
            q_img = f"images/queries/{cid}.jpg"
            cv2.imencode(".jpg", reshoot(img, nrng), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(out / q_img))
        cases.append({
            "case_id": cid, "type": ctype,
            "query": {"text": text, "image": q_img,
                      "lost_date": None if r is None or pd.isna(r["date"]) else pd.Timestamp(r["date"]).strftime("%Y-%m-%d")},
            "answer_item_ids": equivalents(r["item_id"]) if (answer and r is not None) else [],
            "exclude_item_ids": exclude or [],
            "hard_negatives": hard_negs(r) if (answer and r is not None) else [],
            "synthetic": True, "note": note,
        })

    # 같은 물건 - 사진 + 설명 (분류 '기타물품' 은 너무 막연해서 제외)
    for _, r in photo_ok.sample(min(n_photo_text, len(photo_ok)), random_state=seed).iterrows():
        add_case("same_photo_text", r, text=lost_phrase(r, rng, rng.random() < .5), img_src=r["image_path"],
                 note="정답 습득물 사진을 다른 각도·조명으로 변형 + 분실자 말투 설명")
    # 같은 물건 - 설명만 (사진 있는 것 절반, 없는 것 절반)
    half = n_text_only // 2
    for pool in (photo_any, no_photo):
        for _, r in pool.sample(min(half, len(pool)), random_state=seed + 1).iterrows():
            add_case("same_text_only", r, text=lost_phrase(r, rng, rng.random() < .5),
                     note="사진 없이 설명만 입력")
    # 같은 물건 - 사진만
    for _, r in photo_any.sample(min(n_photo_only, len(photo_any)), random_state=seed + 2).iterrows():
        add_case("same_photo_only", r, img_src=r["image_path"], note="사진만 입력")
    # 정답 없음 - 정답 습득물을 뺀 상태
    hold = photo_any.sample(min(n_holdout, len(photo_any)), random_state=seed + 3)
    for i, (_, r) in enumerate(hold.iterrows()):
        with_photo = i % 2 == 0
        add_case("noans_holdout", r, text=lost_phrase(r, rng, False),
                 img_src=r["image_path"] if with_photo else None, answer=False,
                 exclude=equivalents(r["item_id"]),
                 note="정답 습득물을 검색 대상에서 제외 (같은 종류의 다른 물건은 남아 있음)")
    # 정답 없음 - 데이터에 없는 물건
    all_text = " ".join(df["item_name"].fillna("").astype(str)).replace(" ", "")
    absent = [a for a in ABSENT_CANDIDATES if a.replace(" ", "") not in all_text]
    for a in absent[:n_absent]:
        color = rng.choice(["검정", "흰색", "회색", "파랑", "빨강"])
        add_case("noans_absent", None, text=f"{rng.choice(COLOR_WORDS[color])} {a} 잃어버렸어요", answer=False,
                 note=f"데이터에 없는 물건 ('{a}' 포함 습득물 0건 확인)")

    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sources": {k: v for k, v in SOURCES.items() if k in set(df["source"])},
        "date_range": [str(df["date"].min().date()), str(df["date"].max().date())],
        "count": len(items), "with_image": int(sum(1 for it in items if it["image"])),
        "privacy": "물품명 속 이름·연락처·학번·카드번호를 가렸고, 사진은 OCR 로 찾은 숫자·연락처 글자(신분증·카드류는 글자 전부)를 블러 처리함",
    }
    (out / "items.json").write_text(json.dumps({**meta, "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "eval_cases.json").write_text(json.dumps({
        "generated_at": meta["generated_at"], "items_file": "items.json", "synthetic": True,
        "description": __doc__.split("평가 사례 종류")[1].split("⚠️")[0].strip(),
        "counts": pd.Series([c["type"] for c in cases]).value_counts().to_dict(),
        "cases": cases}, ensure_ascii=False, indent=1), encoding="utf-8")
    write_sources_md(out, meta)
    return {"items": len(items), "cases": len(cases), "absent_types": absent[:n_absent]}


def write_sources_md(out: Path, meta: dict) -> None:
    lines = ["# 데이터 출처", "", f"생성: {meta['generated_at']}  ", f"습득일 범위: {meta['date_range'][0]} ~ {meta['date_range'][1]}", ""]
    for key, s in meta["sources"].items():
        lines += [f"## {s['name']} (`source={key}`)", f"- 제공: {s['provider']}", f"- 페이지: {s['url']}",
                  f"- 호출 주소: `{s['endpoint']}`", f"- 이용 조건: {s['license']}",
                  "- 게시글 ID: `items.json` 의 `id` = `{source}:{atcId}-{fdSn}` (관리ID-습득순번)", ""]
    lines += ["## 가공 내용", f"- {meta['privacy']}",
              "- 사진: 기본 이미지(no_img)·빈 사진·너무 작은 사진·손상 파일 제외, 긴 변 512px 로 축소",
              "- 평가 사례(eval_cases.json)는 합성: 정답 습득물 사진을 변형하고 설명은 템플릿으로 생성"]
    (out / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_export(out_dir: str | Path = EXPORT_DIR) -> dict:
    """게시글 ID 와 사진 경로가 맞는지, 평가 사례가 실제 습득물을 가리키는지 검증."""
    out = Path(out_dir)
    items = json.loads((out / "items.json").read_text(encoding="utf-8"))
    cases = json.loads((out / "eval_cases.json").read_text(encoding="utf-8"))["cases"]
    ids = [it["id"] for it in items["items"]]
    errors = []
    if len(ids) != len(set(ids)):
        errors.append(f"중복 게시글 ID {len(ids) - len(set(ids))}건")
    idset = set(ids)
    for it in items["items"]:
        if not re.fullmatch(r"(portal|police|bag_csv):[^\s]+-\d+", str(it["id"])):
            errors.append(f"ID 형식 오류: {it['id']}")
        if it["image"] and not (out / it["image"]).exists():
            errors.append(f"사진 없음: {it['id']} → {it['image']}")
        if it["source"] not in items["sources"]:
            errors.append(f"출처 정보 없음: {it['id']} ({it['source']})")
    for c in cases:
        for iid in c["answer_item_ids"] + c["exclude_item_ids"] + c["hard_negatives"]:
            if iid not in idset:
                errors.append(f"{c['case_id']}: 없는 게시글 ID {iid}")
        if c["query"]["image"] and not (out / c["query"]["image"]).exists():
            errors.append(f"{c['case_id']}: 질의 사진 없음")
        if c["type"].startswith("same") and not c["answer_item_ids"]:
            errors.append(f"{c['case_id']}: 정답 없음")
        if c["type"].startswith("noans") and c["answer_item_ids"]:
            errors.append(f"{c['case_id']}: 정답 없음 사례에 정답이 있음")
    n_img_files = len(list((out / "images" / "items").glob("*.jpg")))
    report = {"items": len(ids), "items_with_image": sum(1 for it in items["items"] if it["image"]),
              "image_files": n_img_files, "cases": len(cases), "errors": errors[:50], "n_errors": len(errors)}
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description="데이터 파일 제공 + 평가 사례 생성")
    p.add_argument("--data", default="data/processed/cleaned.csv")
    p.add_argument("--out", default=str(EXPORT_DIR))
    p.add_argument("--validate-only", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not args.validate_only:
        print(build_export(args.data, args.out))
    print(json.dumps(validate_export(args.out), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
