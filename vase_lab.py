"""
vase_lab.py — Clean utilities, exact tie-equivariant evaluator, and Colab-native widgets
for the "Visual Art Information Retrieval — Full 250-Vase Hands-On Lab" Colab notebook.

All interactive widgets use `widgets.HTML()` (zero `widgets.Output()` nesting),
ensuring 100% reliable, instant, flicker-free rendering in Google Colab.
"""
from __future__ import annotations

import base64
import io
import json
import math
import sqlite3
import time
import zipfile
from pathlib import Path

import ipywidgets as widgets
import numpy as np
import pandas as pd
import plotly.express as px
from IPython.display import display
from PIL import Image, ImageDraw

# Module-level state populated by setup()
DATA_DIR: Path = Path("vase_retrieval_250")
DB_PATH: Path = DATA_DIR / "vsg_250_v2.db"
IMG_DIR: Path = DATA_DIR / "images"
ALL_STEMS: list[str] = []
VASE_LABELS: dict[str, str] = {}
GOLD: dict[str, set[str]] = {}
QUERIES: dict[str, dict] = {}
METHODS: dict[str, dict] = {}
SQL_PLANS: dict[str, dict] = {}
LIVE_SQL_RANKINGS: dict[str, dict] = {"sql_v2_soft": {}, "permissive_fts_v2": {}}
LIVE_CLIP_NAME = "Live CLIP (ViT-B/32, Colab)"
con: sqlite3.Connection | None = None
df_vases: pd.DataFrame | None = None
_B64_CACHE: dict[tuple[str, int], str] = {}


def setup(repo_dir: str = "repo", data_dir: str = "vase_retrieval_250") -> None:
    """Extract all 250 museum vase images + vsg_250_v2.db + full_eval_250.json."""
    global DATA_DIR, DB_PATH, IMG_DIR, ALL_STEMS, VASE_LABELS, GOLD, QUERIES, METHODS, SQL_PLANS, con, df_vases
    DATA_DIR = Path(data_dir)
    DB_PATH = DATA_DIR / "vsg_250_v2.db"
    IMG_DIR = DATA_DIR / "images"
    zip_path = Path(repo_dir) / "colab_bundle.zip"
    assert zip_path.exists(), f"Bundle not found at {zip_path}. Clone the repo first."

    if not DB_PATH.exists() or not (DATA_DIR / "full_eval_250.json").exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(DATA_DIR)

    ev = json.loads((DATA_DIR / "full_eval_250.json").read_text())
    ALL_STEMS = ev["stems"]
    VASE_LABELS = ev["vase_labels"]
    GOLD = {q: set(stems) for q, stems in ev["gold"].items()}
    QUERIES = ev["queries"]
    METHODS = ev["methods"]
    SQL_PLANS = ev["sql_plans"]

    con = sqlite3.connect(DB_PATH)
    df_vases = pd.read_sql_query("SELECT * FROM vases ORDER BY stem", con)

    missing = [s for s in ALL_STEMS if not (IMG_DIR / f"{s}.jpg").exists()]
    assert len(ALL_STEMS) == 250 and len(df_vases) == 250 and not missing, f"Missing {len(missing)} images"
    print(f"Ready! Loaded all {len(ALL_STEMS)} museum vases + SQLite DB ({DB_PATH.stat().st_size/1e6:.1f} MB).")
    print("Challenge gold counts:", {q.upper(): len(g) for q, g in GOLD.items()})


def short_name(stem: str) -> str:
    return stem.split("__")[-1]


def img_data_uri(stem: str, max_px: int = 240) -> str:
    key = (stem, max_px)
    if key not in _B64_CACHE:
        im = Image.open(IMG_DIR / f"{stem}.jpg").convert("RGB")
        im.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=80)
        _B64_CACHE[key] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return _B64_CACHE[key]


def render_vase_grid_html(items, gold_set=None, cols: int = 5, title: str = "", subtitle: str = "") -> str:
    """Return raw HTML string for a crisp vase photo gallery (used inside widgets.HTML)."""
    cards = []
    for it in items:
        st = it["stem"]
        is_hit = (st in gold_set) if gold_set is not None else None
        border = "#16a34a" if is_hit is True else ("#dc2626" if is_hit is False else "#cbd5e1")
        bg = "#f0fdf4" if is_hit is True else ("#fef2f2" if is_hit is False else "#ffffff")
        badge = ""
        if "rank" in it:
            icon = " ✅" if is_hit is True else (" ❌" if is_hit is False else "")
            badge = f"<span style='font-weight:700;color:{border};'>#{it['rank']}{icon}</span>"
        sc_txt = (
            f"<span style='color:#475569;font-size:11px;'>score: {it['score']:.3f}</span>"
            if it.get("score") is not None
            else ""
        )
        note_txt = f"<div style='font-size:11px;color:#334155;margin-top:2px;'>{it['note']}</div>" if it.get("note") else ""
        uri = img_data_uri(st, 220)
        cards.append(
            f"<div style='border:2px solid {border};background:{bg};border-radius:10px;padding:6px;display:flex;flex-direction:column;'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;font-size:12px;'>{badge}{sc_txt}</div>"
            f"<div style='height:145px;display:flex;align-items:center;justify-content:center;background:#0f172a;border-radius:6px;overflow:hidden;'>"
            f"<img src='{uri}' style='max-height:145px;max-width:100%;object-fit:contain;'/></div>"
            f"<div style='font-size:11px;font-weight:600;margin-top:5px;word-break:break-all;color:#0f172a;'>{short_name(st)}</div>"
            f"{note_txt}</div>"
        )
    hdr = f"<h4 style='margin:10px 0 4px 0;color:#0f172a;'>{title}</h4>" if title else ""
    sub = f"<div style='color:#475569;font-size:13px;margin-bottom:8px;'>{subtitle}</div>" if subtitle else ""
    grid = f"<div style='display:grid;grid-template-columns:repeat({cols}, minmax(0, 1fr));gap:10px;'>{''.join(cards)}</div>"
    return f"<div style='font-family:system-ui,sans-serif;'>{hdr}{sub}{grid}</div>"


def _df_to_styled_html(df: pd.DataFrame, max_rows: int = 8) -> str:
    if len(df) == 0:
        return ""
    tbl = df.head(max_rows).to_html(index=False, border=0)
    return (
        "<div style='overflow-x:auto;margin-top:8px;font-size:12px;'>"
        "<style>.vlab-tbl table{border-collapse:collapse;width:100%;font-family:system-ui,sans-serif;}"
        ".vlab-tbl th{background:#1e293b;color:#f8fafc;padding:6px 8px;text-align:left;}"
        ".vlab-tbl td{padding:5px 8px;border-bottom:1px solid #e2e8f0;color:#0f172a;}"
        ".vlab-tbl tr:nth-child(even){background:#f8fafc;}</style>"
        f"<div class='vlab-tbl'>{tbl}</div></div>"
    )


# ==============================================================================
# EXACT TIE-EQUIVARIANT EVALUATOR
# ==============================================================================
def _comb(n: int, k: int) -> int:
    return 0 if (k < 0 or k > n) else math.comb(n, k)


def eval_ranking_exact(ranked_pairs, gold_set) -> dict[str, float]:
    """Exact tie-equivariant expectations over all permutations of tied items."""
    P = len(gold_set)
    assert P > 0, "Empty gold set"
    ordered = sorted(ranked_pairs, key=lambda x: -float(x[1]))
    groups = []
    for st, sc in ordered:
        sc_r = round(float(sc), 6)
        if not groups or groups[-1][0] != sc_r:
            groups.append([sc_r, []])
        groups[-1][1].append(st)

    def expected_hits_at_k(K: int) -> float:
        pos, hits = 0, 0.0
        for _, g in groups:
            if pos >= K:
                break
            m = len(g)
            g_pos = sum(1 for s in g if s in gold_set)
            hits += g_pos * (min(K - pos, m) / m)
            pos += m
        return hits

    pos_before, seen_pos = 0, 0
    first_hit_exp = mrr_exp = ap_sum = half_exp = all_exp = 0.0
    half_target = math.ceil(P / 2)

    for _, g in groups:
        m = len(g)
        c = sum(1 for s in g if s in gold_set)
        if c == 0:
            pos_before += m
            continue
        if seen_pos == 0:
            first_hit_exp = pos_before + (m + 1) / (c + 1)
            denom = _comb(m, c)
            mrr_exp = sum((_comb(m - j, c - 1) / denom) * (1.0 / (pos_before + j)) for j in range(1, m - c + 2))
        if seen_pos < half_target <= seen_pos + c:
            half_exp = pos_before + (half_target - seen_pos) * (m + 1) / (c + 1)
        if seen_pos + c == P:
            all_exp = pos_before + c * (m + 1) / (c + 1)
        for j in range(1, m + 1):
            other = ((c - 1) * (j - 1) / (m - 1)) if m > 1 else 0.0
            ap_sum += (c / m) * ((seen_pos + 1.0 + other) / (pos_before + j))
        seen_pos += c
        pos_before += m

    return {
        "Top 1": expected_hits_at_k(1) / min(1, P),
        "Top 5": expected_hits_at_k(5) / min(5, P),
        "Top 10": expected_hits_at_k(10) / min(10, P),
        "Top 20": expected_hits_at_k(20) / min(20, P),
        "1st Hit": first_hit_exp,
        "Half": half_exp,
        "ALL": all_exp,
        "MRR": mrr_exp,
        "AP": ap_sum / P,
    }


# ==============================================================================
# COLAB-NATIVE INTERACTIVE WIDGETS (100% widgets.HTML — ZERO widgets.Output!)
# ==============================================================================
def show_challenge_explorer() -> None:
    """Ch. 1: Interactive Positive (✅) vs. Hard Negative (❌) Explorer."""
    w_q = widgets.Dropdown(
        options=[(QUERIES[q]["title"], q) for q in ["q1", "q2", "q4", "q9", "q10"]],
        value="q2",
        description="Challenge:",
        layout=widgets.Layout(width="380px"),
    )
    view = widgets.HTML()

    def _render(_=None):
        q = w_q.value
        gold = GOLD[q]
        clip_rk = METHODS["CLIP (ViT-L/14)"]["rankings"][q]
        pos_items = [{"stem": st, "rank": i + 1, "note": "Verified Gold Match"} for i, st in enumerate(sorted(gold)[:5])]
        neg_items = [
            {"stem": st, "rank": i + 1, "note": "CLIP Top Miss (Hard Negative)"}
            for i, st in enumerate([s for s, _ in clip_rk if s not in gold][:5])
        ]
        hdr = (
            f"<div style='background:#f8fafc;border:1px solid #cbd5e1;border-radius:10px;padding:10px 14px;margin:8px 0;font-family:system-ui;font-size:13px;color:#0f172a;'>"
            f"<b>Query:</b> {QUERIES[q]['query']}<br><b>Criteria:</b> {QUERIES[q]['criteria']}</div>"
        )
        view.value = (
            hdr
            + render_vase_grid_html(pos_items, gold_set=gold, cols=5, title=f"Verified Positives (showing {len(pos_items)} of P={len(gold)})")
            + render_vase_grid_html(neg_items, gold_set=gold, cols=5, title="Real Hard Negatives (Top-Ranked CLIP False Positives)")
        )

    w_q.observe(_render, names="value")
    _render()
    display(widgets.VBox([w_q, view]))


def show_tie_trap_simulator() -> None:
    """Ch. 2: Instant Interactive Tie-Breaking Trap Simulator (pure HTML/SVG — zero Output flakiness!)."""
    w_tie = widgets.IntSlider(value=40, min=5, max=150, step=5, description="Tied Vases:", continuous_update=True)
    w_pos = widgets.IntSlider(value=3, min=1, max=10, step=1, description="Positives:", continuous_update=True)
    view = widgets.HTML()

    def _render(_=None):
        m = w_tie.value
        c = min(w_pos.value, m)
        opt_ap = float(np.mean([k / k for k in range(1, c + 1)]))
        pess_ap = float(np.mean([k / (m - c + k) for k in range(1, c + 1)]))
        fake = [(f"p_{i}", 1.0) for i in range(c)] + [(f"n_{i}", 1.0) for i in range(m - c)]
        exact_ap = eval_ranking_exact(fake, {f"p_{i}" for i in range(c)})["AP"]
        bars = [
            ("Optimistic Tie-Break (Lucky Alphabetical Order)", opt_ap, "#16a34a", "#dcfce7"),
            ("Exact Tie-Equivariant Expectation (Fair Truth)", exact_ap, "#2563eb", "#dbeafe"),
            ("Pessimistic Tie-Break (Unlucky Alphabetical Order)", pess_ap, "#dc2626", "#fee2e2"),
        ]
        rows_html = []
        for lbl, val, col, bg in bars:
            pct = max(2.0, val * 100.0)
            rows_html.append(
                f"<div style='margin:10px 0;'>"
                f"<div style='display:flex;justify-content:space-between;font-size:13px;font-weight:600;color:#0f172a;margin-bottom:4px;'>"
                f"<span>{lbl}</span><span style='color:{col};'>AP = {val:.3f}</span></div>"
                f"<div style='width:100%;height:26px;background:{bg};border-radius:8px;overflow:hidden;'>"
                f"<div style='width:{pct:.1f}%;height:100%;background:{col};border-radius:8px;transition:width 0.15s;'></div>"
                f"</div></div>"
            )
        gap = opt_ap - pess_ap
        view.value = (
            f"<div style='background:#ffffff;border:1px solid #cbd5e1;border-radius:12px;padding:16px 20px;margin-top:8px;font-family:system-ui;max-width:760px;'>"
            f"<h4 style='margin:0 0 4px 0;color:#0f172a;'>Tie-Trap Distortion: {c} Positives Hidden Inside {m} Identically Scored Vases</h4>"
            f"<div style='font-size:13px;color:#475569;margin-bottom:12px;'>"
            f"Naive tie-breaking swings AP by <b>{gap:.3f}</b> purely by luck — exact tie-equivariance removes that noise completely.</div>"
            f"{''.join(rows_html)}</div>"
        )

    w_tie.observe(_render, names="value")
    w_pos.observe(_render, names="value")
    _render()
    display(widgets.VBox([widgets.HBox([w_tie, w_pos]), view]))


def show_live_clip_search(search_fn) -> None:
    """Ch. 3: Live Free-Text CLIP Search Engine across all 250 vases."""
    w_q = widgets.Text(
        value="Greek vase painting of a warrior with shield and spear",
        description="Your Query:",
        layout=widgets.Layout(width="68%"),
    )
    w_btn = widgets.Button(description="Search All 250 Vases", button_style="primary")
    view = widgets.HTML()

    def _run(_=None):
        qtxt = w_q.value.strip()
        if not qtxt:
            return
        rk, ms = search_fn(qtxt)
        top12 = [{"stem": st, "rank": i + 1, "score": sc} for i, (st, sc) in enumerate(rk[:12])]
        view.value = render_vase_grid_html(
            top12, cols=4, title=f"Live CLIP Top-12 out of 250 Vases ({ms:.1f} ms)", subtitle=f'Query: "{qtxt}"'
        )

    w_btn.on_click(_run)
    _run()
    display(widgets.VBox([widgets.HBox([w_q, w_btn]), view]))


def show_embedding_gallery() -> None:
    """Ch. 3: Compare all dense embedding models' full-250 rankings."""
    emb_models = [m for m in [LIVE_CLIP_NAME, "CLIP (ViT-L/14)", "SigLIP 2 (SO400M)", "EmbeddingGemma 2", "Qwen3-VL-Embed-8B"] if m in METHODS]
    w_m = widgets.Dropdown(options=emb_models, value="Qwen3-VL-Embed-8B", description="Model:")
    w_q = widgets.Dropdown(options=[(QUERIES[q]["title"], q) for q in ["q1", "q2", "q4", "q9", "q10"]], value="q2", description="Challenge:")
    w_k = widgets.IntSlider(value=10, min=5, max=25, step=5, description="Show Top-K:")
    view = widgets.HTML()

    def _render(_=None):
        mname, q, K = w_m.value, w_q.value, w_k.value
        rk = METHODS[mname]["rankings"][q]
        m = eval_ranking_exact(rk, GOLD[q])
        items = [{"stem": st, "rank": i + 1, "score": sc} for i, (st, sc) in enumerate(rk[:K])]
        view.value = render_vase_grid_html(
            items,
            gold_set=GOLD[q],
            cols=5,
            title=f"{mname} — {QUERIES[q]['title']} (Top {K} of 250)",
            subtitle=f"AP={m['AP']:.3f} | MRR={m['MRR']:.3f} | Top5={m['Top 5']:.1%} | 1st Hit=#{m['1st Hit']:.1f} | Half=#{m['Half']:.1f}",
        )

    for w in (w_m, w_q, w_k):
        w.observe(_render, names="value")
    _render()
    display(widgets.VBox([widgets.HBox([w_m, w_q, w_k]), view]))


def show_scene_graph_inspector() -> None:
    """Ch. 4: VisualSceneGraph Bounding-Box & SQLite Inspector across all 250 vases."""
    vase_opts = [(f"{short_name(s)} ({df_vases.loc[df_vases['stem']==s, 'carrier_shape'].values[0] or '?'})", s) for s in ALL_STEMS]
    w_v = widgets.Dropdown(options=vase_opts, value="images__yuag_1938", description="Vase (250):", layout=widgets.Layout(width="420px"))
    w_fig = widgets.Checkbox(value=True, description="Figures (cyan)")
    w_face = widgets.Checkbox(value=True, description="Faces (yellow)")
    w_obj = widgets.Checkbox(value=True, description="Objects (lime)")
    w_node = widgets.Checkbox(value=False, description="All Nodes (pink)")
    view = widgets.HTML()

    def _render(_=None):
        st = w_v.value
        im = Image.open(IMG_DIR / f"{st}.jpg").convert("RGB")
        W, H = im.size
        draw = ImageDraw.Draw(im)

        def draw_boxes(df_tbl, color, label_col):
            for _, r in df_tbl.iterrows():
                if pd.notna(r.get("x1")) and pd.notna(r.get("x2")):
                    x1, y1, x2, y2 = r["x1"] / 1000 * W, r["y1"] / 1000 * H, r["x2"] / 1000 * W, r["y2"] / 1000 * H
                    draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                    lbl = str(r.get(label_col) or "")[:18]
                    if lbl:
                        draw.text((x1 + 2, max(0, y1 - 11)), lbl, fill=color)

        df_f = pd.read_sql_query("SELECT * FROM figures WHERE stem = ?", con, params=(st,))
        df_fc = pd.read_sql_query("SELECT * FROM faces WHERE stem = ?", con, params=(st,))
        df_o = pd.read_sql_query("SELECT * FROM objects WHERE stem = ?", con, params=(st,))
        df_n = pd.read_sql_query("SELECT node_id, zone, x1, y1, x2, y2, description FROM nodes WHERE stem = ?", con, params=(st,))

        if w_node.value:
            draw_boxes(df_n, "#f472b6", "node_id")
        if w_fig.value:
            draw_boxes(df_f, "#22d3ee", "node_id")
        if w_obj.value:
            draw_boxes(df_o, "#84cc16", "category")
        if w_face.value:
            draw_boxes(df_fc, "#facc15", "gaze_angle")

        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
        uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        vrow = df_vases[df_vases["stem"] == st].iloc[0]

        f_cols = [c for c in ["node_id", "gender", "bearded", "posture", "arms_muffled", "has_held_object", "facing"] if c in df_f.columns]
        o_cols = [c for c in ["node_id", "category", "attachment", "attach_conf", "is_wreath_v2", "is_painted_vessel_v2"] if c in df_o.columns]
        tbls = ""
        if len(df_f):
            tbls += "<div style='font-weight:700;margin-top:10px;color:#0f172a;'>Sample `figures` rows:</div>" + _df_to_styled_html(df_f[f_cols], 5)
        if len(df_o):
            tbls += "<div style='font-weight:700;margin-top:10px;color:#0f172a;'>Sample `objects` rows:</div>" + _df_to_styled_html(df_o[o_cols], 5)

        view.value = (
            f"<div style='display:flex;gap:18px;align-items:flex-start;font-family:system-ui;margin-top:8px;'>"
            f"<img src='{uri}' style='max-height:360px;border-radius:10px;border:2px solid #334155;'/>"
            f"<div style='font-size:13px;line-height:1.6;color:#0f172a;'>"
            f"<h4 style='margin:0 0 6px 0;'>{short_name(st)}</h4>"
            f"<b>Technique:</b> {vrow['technique']} &nbsp;|&nbsp; <b>Shape:</b> {vrow['carrier_shape']}<br>"
            f"<b>Layout:</b> <code>{vrow['layout_type']}</code> (levels={vrow['ground_level_count']}, divider={vrow['has_horizontal_divider_band']})<br>"
            f"<b>Layer-1 Flags:</b> frontal_face=<code>{vrow['has_strict_frontal_face']}</code>, "
            f"held_wreath=<code>{vrow['has_held_wreath']}</code>, painted_vessel=<code>{vrow['has_painted_vessel_in_scene']}</code><br>"
            f"<b>Extracted Rows:</b> {len(df_f)} figures · {len(df_fc)} faces · {len(df_o)} objects · {len(df_n)} nodes"
            f"</div></div>{tbls}"
        )

    for w in (w_v, w_fig, w_face, w_obj, w_node):
        w.observe(_render, names="value")
    _render()
    display(widgets.VBox([w_v, widgets.HBox([w_fig, w_face, w_obj, w_node]), view]))


def show_sql_sandbox() -> None:
    """Ch. 5: Interactive Live SQLite Sandbox over all 250 vases."""
    w_p = widgets.Dropdown(options=[(QUERIES[q]["title"], q) for q in ["q1", "q2", "q4", "q9", "q10"]], value="q4", description="Preset:")
    w_box = widgets.Textarea(
        value=f"SELECT v.stem, ({SQL_PLANS['sql_v2_soft']['q4']['rank_sql']}) AS score\nFROM vases v\nORDER BY score DESC",
        layout=widgets.Layout(width="98%", height="130px"),
    )
    w_btn = widgets.Button(description="Run SQL on All 250 Vases", button_style="success")
    view = widgets.HTML()

    def _load(_=None):
        q = w_p.value
        w_box.value = f"SELECT v.stem, ({SQL_PLANS['sql_v2_soft'][q]['rank_sql']}) AS score\nFROM vases v\nORDER BY score DESC"
        _exec()

    def _exec(_=None):
        q = w_p.value
        t0 = time.perf_counter()
        rows = con.execute(w_box.value.strip()).fetchall()
        ms = (time.perf_counter() - t0) * 1000
        rk = [(r[0], float(r[1] if r[1] is not None else 0.0)) for r in rows]
        items = [{"stem": st, "rank": i + 1, "score": sc} for i, (st, sc) in enumerate(rk[:10])]
        sub = f"Returned {len(rows)} vases in {ms:.1f} ms"
        if len(rows) == 250:
            m = eval_ranking_exact(rk, GOLD[q])
            sub += f" | AP={m['AP']:.3f} · MRR={m['MRR']:.3f} · Top5={m['Top 5']:.1%} · 1st Hit=#{m['1st Hit']:.1f}"
        view.value = render_vase_grid_html(items, gold_set=GOLD[q], cols=5, title=f"Live SQL Sandbox — Top 10 ({q.upper()})", subtitle=sub)

    w_p.observe(_load, names="value")
    w_btn.on_click(_exec)
    _exec()
    display(widgets.VBox([widgets.HBox([w_p, w_btn]), w_box, view]))


def show_rrf_tuner(rrf_fn) -> None:
    """Ch. 6: Interactive Live 3-Way RRF Branch & k Tuner."""
    w_k = widgets.IntSlider(value=60, min=5, max=120, step=5, description="RRF k:")
    w_b1 = widgets.Checkbox(value=True, description="Branch 1: Live SQL Soft")
    w_b2 = widgets.Checkbox(value=True, description="Branch 2: Live FTS5 SQL")
    w_b3 = widgets.Checkbox(value=True, description="Branch 3: Pixel-Crop SQL")
    view = widgets.HTML()

    def _render(_=None):
        if not (w_b1.value or w_b2.value or w_b3.value):
            view.value = "<div style='color:#dc2626;font-weight:600;padding:8px;'>Enable at least one branch.</div>"
            return
        rows = []
        for q in ["q1", "q2", "q4", "q9", "q10"]:
            rk = rrf_fn(q, w_k.value, w_b1.value, w_b2.value, w_b3.value)
            m = eval_ranking_exact(rk, GOLD[q])
            rows.append({"Challenge": q.upper(), "P": len(GOLD[q]), **{k: round(v, 3) for k, v in m.items()}})
        df_r = pd.DataFrame(rows)
        macro = df_r[["Top 1", "Top 5", "Top 10", "Top 20", "MRR", "AP"]].mean()
        banner = (
            f"<div style='background:#eff6ff;border:1px solid #3b82f6;border-radius:10px;padding:10px 14px;margin:8px 0;font-family:system-ui;color:#0f172a;'>"
            f"<b>LIVE RRF (k={w_k.value}) Macro across All 250 Vases × 5 Challenges:</b> &nbsp; "
            f"<b>mAP = {macro['AP']:.3f}</b> &nbsp;|&nbsp; MRR = {macro['MRR']:.3f} &nbsp;|&nbsp; "
            f"Hit@1 = {macro['Top 1']:.1%} &nbsp;|&nbsp; R@5 = {macro['Top 5']:.1%} &nbsp;|&nbsp; R@10 = {macro['Top 10']:.1%}"
            f"</div>"
        )
        view.value = banner + _df_to_styled_html(df_r, 10)

    for w in (w_k, w_b1, w_b2, w_b3):
        w.observe(_render, names="value")
    _render()
    display(widgets.VBox([w_k, widgets.HBox([w_b1, w_b2, w_b3]), view]))


def core_method_names() -> list[str]:
    names = [
        LIVE_CLIP_NAME,
        "CLIP (ViT-L/14)",
        "SigLIP 2 (SO400M)",
        "EmbeddingGemma 2",
        "Qwen3-VL-Embed-8B",
        "v2 3-Way RRF Ensemble (0 VLM)",
        "v2 RRF -> Top-40 VLM (2-Stage)",
    ]
    return [n for n in names if n in METHODS]


def show_benchmark_charts() -> None:
    """Ch. 7: Live full-250 9-metric benchmark table + interactive Plotly Pareto & AP charts."""
    core = core_method_names()
    per_q_rows, macro_rows = [], []
    for mname in core:
        qm = {}
        for q in ["q1", "q2", "q4", "q9", "q10"]:
            res = eval_ranking_exact(METHODS[mname]["rankings"][q], GOLD[q])
            qm[q] = res
            per_q_rows.append({"Method": mname, "Challenge": q.upper(), "AP": res["AP"], "Top 5": res["Top 5"]})
        macro_rows.append({
            "Method": mname,
            "Family": METHODS[mname]["family"],
            "Latency (s)": METHODS[mname]["latency_s"],
            **{k: float(np.mean([qm[q][k] for q in qm])) for k in ["Top 1", "Top 5", "Top 10", "Top 20", "1st Hit", "Half", "ALL", "MRR"]},
            "mAP": float(np.mean([qm[q]["AP"] for q in qm])),
        })
    df_macro = pd.DataFrame(macro_rows)
    df_per_q = pd.DataFrame(per_q_rows)
    display(
        df_macro.style.format({
            "Latency (s)": "{:.1f}s", "Top 1": "{:.1%}", "Top 5": "{:.1%}", "Top 10": "{:.1%}",
            "Top 20": "{:.1%}", "1st Hit": "{:.1f}", "Half": "{:.1f}", "ALL": "{:.1f}", "MRR": "{:.3f}", "mAP": "{:.3f}",
        }).highlight_max(subset=["Top 1", "Top 5", "Top 10", "MRR", "mAP"], color="#dcfce7")
    )
    fig1 = px.scatter(
        df_macro, x="Latency (s)", y="mAP", color="Family", size="Top 5", text="Method",
        hover_data=["MRR", "Top 1", "Top 5", "Top 10", "Half"],
        title="Speed vs. Accuracy Frontier (All 250 Vases, Macro across Q1–Q10)", height=430,
    )
    fig1.update_traces(textposition="top center")
    fig1.update_layout(yaxis=dict(range=[0, 0.92]))
    fig1.show()

    fig2 = px.bar(
        df_per_q, x="Challenge", y="AP", color="Method", barmode="group",
        title="Per-Challenge Average Precision (AP) across All 250 Vases", height=430,
    )
    fig2.update_layout(yaxis=dict(range=[0, 1.05]))
    fig2.show()


def show_visual_arena() -> None:
    """Ch. 7: Side-by-side Full-250 Visual Arena comparing any two methods."""
    core = core_method_names()
    w_q = widgets.Dropdown(options=[(QUERIES[q]["title"], q) for q in ["q1", "q2", "q4", "q9", "q10"]], value="q2", description="Challenge:")
    w_a = widgets.Dropdown(options=core, value="CLIP (ViT-L/14)", description="Method A:")
    w_b = widgets.Dropdown(options=core, value="v2 3-Way RRF Ensemble (0 VLM)", description="Method B:")
    w_v = widgets.Dropdown(options=["Top 10", "Top 20", "All Gold Ranks"], value="Top 10", description="View:")
    view = widgets.HTML()

    def _render(_=None):
        q, ma, mb, mode = w_q.value, w_a.value, w_b.value, w_v.value
        gold = GOLD[q]
        parts = []
        for tag, mname in [("Method A", ma), ("Method B", mb)]:
            rk = METHODS[mname]["rankings"][q]
            m = eval_ranking_exact(rk, gold)
            if mode == "All Gold Ranks":
                items = [{"stem": st, "rank": i + 1, "score": sc, "note": "Gold Positive"} for i, (st, sc) in enumerate(rk) if st in gold]
                ttl = f"{tag}: {mname} — Exact Ranks of ALL {len(gold)} Gold Positives"
            else:
                K = 10 if mode == "Top 10" else 20
                items = [{"stem": st, "rank": i + 1, "score": sc} for i, (st, sc) in enumerate(rk[:K])]
                ttl = f"{tag}: {mname} — {mode} of 250"
            parts.append(
                render_vase_grid_html(
                    items, gold_set=gold, cols=5, title=ttl,
                    subtitle=f"AP={m['AP']:.3f} | MRR={m['MRR']:.3f} | Top5={m['Top 5']:.1%} | 1st Hit=#{m['1st Hit']:.1f} | Half=#{m['Half']:.1f} | ALL=#{m['ALL']:.1f}",
                )
            )
        view.value = "".join(parts)

    for w in (w_q, w_a, w_b, w_v):
        w.observe(_render, names="value")
    _render()
    display(widgets.VBox([widgets.HBox([w_q, w_v]), widgets.HBox([w_a, w_b]), view]))
