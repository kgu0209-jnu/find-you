"""
Find you 매칭 결과 뷰어 (Gradio 웹 화면)

    python viewer.py            → 브라우저에서 http://127.0.0.1:7860

탭
  1) 사진으로 찾기 : 습득물 사진 목록에서 하나를 클릭하거나, 내 사진을 올리면 비슷한 습득물을 순위대로 보여줌
  2) 글로 찾기     : 검색어 → 텍스트 인덱스 결과 (사진 있는 결과는 썸네일, 전체는 표)

먼저 models/text_index, models/image_index 가 있어야 한다 (text_index / image_index build).
"""

from __future__ import annotations

import cv2
import gradio as gr
import numpy as np
import pandas as pd

from findyou.matching.analyzer import PhotoAnalyzer
from findyou.matching.describer import PhotoDescriber
from findyou.matching.image_index import ImageIndex
from findyou.matching.synonyms import SYNONYM_GROUPS, detect_colors, find_concepts
from findyou.matching.text_index import W_COLOR, TextIndex

IMAGE_INDEX = "models/image_index"
TEXT_INDEX = "models/text_index"
BROWSE_COUNT = 48
ALL = "전체"

img_idx = ImageIndex.load(IMAGE_INDEX)
txt_idx = TextIndex.load(TEXT_INDEX)
print("모델 불러오는 중... (처음 실행은 20~30초)")
img_idx._model()               # CLIP 모델을 미리 로드해서 첫 클릭이 오래 걸리지 않게 함
txt_idx.encode_query("준비")   # 텍스트 모델도 미리 로드
analyzer = PhotoAnalyzer(img_idx)
describer = PhotoDescriber(analyzer)
META = img_idx.store.meta  # 이미지 인덱스에 들어간 습득물 (사진 있는 것만)
POS_BY_ID = {item_id: i for i, item_id in enumerate(META["item_id"])}
PATH_BY_ID = dict(zip(META["item_id"], META["image_path"]))
CATEGORIES = [ALL] + META["category_main"].value_counts().index.tolist()


def caption(r: dict, with_score: bool = True) -> str:
    head = f"{r['rank']}위 · {r['score']:.3f}  " if with_score else ""
    return f"{head}{r['item_name']}\n{r['category_main']} · {r['color']} · {r['date']} · {r.get('place') or ''}"


def _bar(p: float) -> str:
    return "█" * round(p * 10) + "░" * (10 - round(p * 10))


def analysis_markdown(an: dict, truth: dict | None = None) -> str:
    """분석 결과를 표로. truth 가 있으면(목록 사진 클릭) 실제 라벨과 비교해서 보여준다."""
    rows = ["| | 1순위 | 2순위 | 3순위 |", "|---|---|---|---|"]
    for key, label in [("item_type", "물품 종류"), ("category", "대분류"), ("color", "색상")]:
        cells = [f"**{n}** {p:.0%} `{_bar(p)}`" if j == 0 else f"{n} {p:.0%}" for j, (n, p) in enumerate(an[key])]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    v = an["vector"]
    desc = describer.describe_vector(v, an)
    md = "### 🔎 사진 분석 결과\n"
    md += f"> 📝 **{desc['description']}**  \n> (판단 확신도: {desc['confidence']})\n\n"
    md += "\n".join(rows)
    md += f"\n\n**자동 생성 검색 문장:** `{an['query_text']}`  \n"
    md += f"**이미지 벡터:** {v.shape[0]}차원 `[{', '.join(f'{x:.3f}' for x in v[:6])}, …]`"
    if truth:
        ok_c = "✅" if an["category"][0][0] == truth["category_main"] else "❌"
        ok_k = "✅" if an["color"][0][0] == truth["color"] else "❌"
        md += f"\n\n**실제 등록 정보:** 대분류 {truth['category_main']} {ok_c} · 색상 {truth['color']} {ok_k}"
    return md


def browse(category: str, seed: float):
    """사진 목록: 대분류로 거르고 무작위 BROWSE_COUNT 장."""
    df = META if category == ALL else META[META["category_main"] == category]
    df = df.sample(min(BROWSE_COUNT, len(df)), random_state=int(seed))
    items = [(row.image_path, f"{row.item_name}\n{row.category_main} · {row.color}") for row in df.itertuples()]
    return items, df["item_id"].tolist()


def results_to_gallery(results: list[dict]):
    return [(PATH_BY_ID[r["item_id"]], caption(r)) for r in results if r["item_id"] in PATH_BY_ID]


def results_to_table(results: list[dict]) -> pd.DataFrame:
    cols = ["rank", "score", "similarity", "bonus", "matched", "item_name", "category_main", "category_sub", "color",
            "region", "date", "place", "has_image"]
    if not results:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(results).reindex(columns=cols)
    df["matched"] = df["matched"].map(lambda v: ", ".join(v) if isinstance(v, list) else "")
    return df


def search_selected(evt: gr.SelectData, shown_ids: list[str], top_k: int, same_cat: bool, rerank: bool):
    item_id = shown_ids[evt.index]
    pos = POS_BY_ID[item_id]
    q = META.iloc[pos]
    filters = {"category_main": q["category_main"], "include_unknown": False} if same_cat else None
    # 클릭한 사진 자신은 결과와 이웃 투표에서 모두 뺀다 (정답을 미리 보는 것 방지)
    an, res = analyzer.search(q["image_path"], top_k=top_k, rerank=rerank, filters=filters, exclude=pos)
    info = f"**선택한 사진:** {q['item_name']}  ({q['date']:%Y-%m-%d} · {q.get('place') or ''})\n\n"
    info += analysis_markdown(an, truth={"category_main": q["category_main"], "color": q["color"]})
    return q["image_path"], info, results_to_gallery(res), results_to_table(res)


def search_upload(image: np.ndarray, top_k: int, category: str, rerank: bool):
    if image is None:
        return "", [], results_to_table([])
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # Gradio 는 RGB, 우리 파이프라인은 OpenCV(BGR)
    filters = None if category == ALL else {"category_main": category, "include_unknown": False}
    an, res = analyzer.search(bgr, top_k=top_k, rerank=rerank, filters=filters)
    return analysis_markdown(an), results_to_gallery(res), results_to_table(res)


def search_text(query: str, top_k: int, only_photo: bool, date_from: str, hybrid: bool):
    if not query or not query.strip():
        return "", [], results_to_table([])
    filters = {}
    if date_from and date_from.strip():
        filters["date_from"] = date_from.strip()
    res = txt_idx.search(query, top_k=top_k * (5 if only_photo else 1), filters=filters or None, hybrid=hybrid)
    if only_photo:
        res = [r for r in res if r["has_image"]][:top_k]
    info = ""
    if hybrid:
        concepts = find_concepts(query)
        colors = detect_colors(query)
        parts = [f"**{c}** = " + " · ".join(SYNONYM_GROUPS[c]) for c in concepts]
        info = ("🔁 같은 물건으로 함께 찾은 이름: " + " / ".join(parts)) if parts else "🔁 동의어 사전에 없는 검색어 (의미 유사도로만 정렬)"
        if colors:
            info += f"  \n🎨 검색어 색상: {', '.join(colors)} (같은 색 +{W_COLOR})"
    return info, results_to_gallery(res), results_to_table(res)


with gr.Blocks(title="Find you 매칭 뷰어") as demo:
    gr.Markdown(f"# Find you 매칭 뷰어\n습득물 {len(txt_idx.store.meta):,}건 (사진 있는 습득물 {len(META):,}건)")

    with gr.Tab("사진으로 찾기"):
        with gr.Row():
            cat = gr.Dropdown(CATEGORIES, value=ALL, label="사진 목록 대분류")
            seed = gr.Number(value=0, label="목록 섞기 (숫자 바꾸기)", precision=0)
            k1 = gr.Slider(3, 20, value=8, step=1, label="결과 개수 (Top-N)")
            with gr.Column():
                same = gr.Checkbox(value=False, label="같은 대분류 안에서만 찾기")
                rr1 = gr.Checkbox(value=True, label="분석한 분류·색상으로 재정렬")
        gr.Markdown("**아래 사진 하나를 클릭하면** 그 사진과 비슷한 습득물을 유사도 순으로 보여줍니다.")
        shown_ids = gr.State([])
        browse_gallery = gr.Gallery(label="습득물 사진 목록", columns=8, height=420, allow_preview=False)
        with gr.Row():
            picked = gr.Image(label="선택한 사진", height=260, interactive=False)
            with gr.Column(scale=3):
                picked_info = gr.Markdown()
                res_gallery = gr.Gallery(label="비슷한 습득물 (순위 · 코사인 유사도)", columns=4, height=420)
        res_table = gr.Dataframe(label="결과 표", wrap=True)

        for comp in (cat, seed):
            comp.change(browse, [cat, seed], [browse_gallery, shown_ids])
        demo.load(browse, [cat, seed], [browse_gallery, shown_ids])
        browse_gallery.select(search_selected, [shown_ids, k1, same, rr1], [picked, picked_info, res_gallery, res_table])

    with gr.Tab("내 사진 올리기"):
        with gr.Row():
            up = gr.Image(label="잃어버린 물건 사진", type="numpy", height=320)
            with gr.Column():
                k2 = gr.Slider(3, 20, value=8, step=1, label="결과 개수 (Top-N)")
                cat2 = gr.Dropdown(CATEGORIES, value=ALL, label="대분류 필터")
                rr2 = gr.Checkbox(value=True, label="분석한 분류·색상으로 재정렬")
                btn2 = gr.Button("검색", variant="primary")
        up_info = gr.Markdown()
        up_gallery = gr.Gallery(label="비슷한 습득물 (점수 = 사진 유사도 + 분류·색상 가산점)", columns=4, height=420)
        up_table = gr.Dataframe(label="결과 표", wrap=True)
        btn2.click(search_upload, [up, k2, cat2, rr2], [up_info, up_gallery, up_table])
        up.change(search_upload, [up, k2, cat2, rr2], [up_info, up_gallery, up_table])

    with gr.Tab("글로 찾기"):
        with gr.Row():
            q = gr.Textbox(label="검색어", placeholder="예) 물병 / 까만 텀블러 / 배낭 / 파워뱅크 / 검은색 반지갑", scale=3)
            k3 = gr.Slider(3, 30, value=10, step=1, label="결과 개수")
            date_from = gr.Textbox(label="습득일 이후 (YYYY-MM-DD, 선택)")
            with gr.Column():
                only_photo = gr.Checkbox(value=False, label="사진 있는 것만")
                hyb = gr.Checkbox(value=True, label="동의어 반영 (텀블러=물병=물통…)")
        btn3 = gr.Button("검색", variant="primary")
        txt_info = gr.Markdown()
        txt_table = gr.Dataframe(label="전체 결과 (점수 = 의미 유사도 + 동의어·색상 가산점, matched = 일치한 이름)", wrap=True)
        txt_gallery = gr.Gallery(label="사진 있는 결과", columns=5, height=360)
        for trigger in (btn3.click, q.submit):
            trigger(search_text, [q, k3, only_photo, date_from, hyb], [txt_info, txt_gallery, txt_table])


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860, help="이미 7860 을 쓰는 뷰어가 있으면 다른 번호로")
    port = ap.parse_args().port
    demo.launch(server_name="127.0.0.1", server_port=port, allowed_paths=["data/images"])
