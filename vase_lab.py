"""
vase_lab.py — Zero-ipywidgets, 100% Colab-native HTML/JS interactive lab
for "Visual Art Information Retrieval — Full 250-Vase Hands-On Lab".

Every widget renders via pure `IPython.display.HTML` + Vanilla JS (and
`google.colab.output.register_callback` for live Python search/SQL/inspector),
so it works 100% reliably in Google Colab regardless of browser or widget-manager state.
"""
from __future__ import annotations

import base64
import io
import json
import math
import sqlite3
import time
import uuid
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
from IPython.display import HTML, IFrame, display
from PIL import Image, ImageDraw

# Module-level state populated by setup()
DATA_DIR: Path = Path("vase_retrieval_250")
DB_PATH: Path = DATA_DIR / "vsg_250_pure_graph_v2.db"
PHRASE_Z_PATH: Path = DATA_DIR / "pure_kg_v2_phrase_z.npz"
IMG_DIR: Path = DATA_DIR / "images"
ALL_STEMS: list[str] = []
VASE_LABELS: dict[str, str] = {}
GOLD: dict[str, set[str]] = {}
QUERIES: dict[str, dict] = {}
METHODS: dict[str, dict] = {}
SQL_PLANS: dict[str, dict] = {}
LIVE_SQL_RANKINGS: dict[str, dict] = {"llm2query": {}}
LIVE_CLIP_NAME = "Live CLIP (ViT-B/32, Colab)"
con: sqlite3.Connection | None = None
df_vases: pd.DataFrame | None = None
_B64_CACHE: dict[tuple[str, int], str] = {}
_Z_INDEX: dict = {}


def _in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except Exception:
        return False


def _register_cb(name: str, fn) -> bool:
    try:
        from google.colab import output as colab_output
        colab_output.register_callback(name, fn)
        return True
    except Exception:
        return False


def _register_pure_kg_udfs(conn: sqlite3.Connection, npz_path: Path) -> None:
    """Register the 5 generic 2D geometry UDFs and 3 z-scored TEXT_Z UDFs on SQLite."""
    global _Z_INDEX
    zdata = np.load(npz_path, allow_pickle=True)
    phrases = [str(p) for p in zdata["phrases"].tolist()]
    phrase_to_idx = {p: i for i, p in enumerate(phrases)}
    phrase_lower_to_idx = {p.strip().lower(): i for i, p in enumerate(phrases)}
    node_keys = [str(k) for k in zdata["node_keys"].tolist()]
    node_key_to_row = {k: i for i, k in enumerate(node_keys)}
    node_stems = [str(s) for s in zdata["node_stems"].tolist()]
    node_zones = [str(z) for z in zdata["node_zones"].tolist()]
    vase_stems = [str(s) for s in zdata["vase_stems"].tolist()]
    vase_to_row = {s: i for i, s in enumerate(vase_stems)}
    node_z = np.asarray(zdata["node_z"], dtype=np.float32)
    vase_z = np.asarray(zdata["vase_z"], dtype=np.float32)

    stem_rows: dict[str, list[int]] = defaultdict(list)
    stem_zone_rows: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, (st, zn) in enumerate(zip(node_stems, node_zones)):
        stem_rows[st].append(idx)
        stem_zone_rows[(st, zn.lower())].append(idx)

    _Z_INDEX = {
        "phrases": phrases,
        "phrase_to_idx": phrase_to_idx,
        "phrase_lower_to_idx": phrase_lower_to_idx,
        "node_key_to_row": node_key_to_row,
        "vase_to_row": vase_to_row,
        "node_z": node_z,
        "vase_z": vase_z,
        "stem_rows": dict(stem_rows),
        "stem_zone_rows": dict(stem_zone_rows),
    }

    # Build lightweight fallback token map from DB descriptions for ad-hoc user edits in the Sandbox
    node_desc_map: dict[str, str] = {}
    vase_desc_map: dict[str, list[str]] = defaultdict(list)
    for st, nid, desc in conn.execute("SELECT stem, node_id, description FROM nodes"):
        txt = (desc or "").lower()
        node_desc_map[f"{st}::{nid}"] = txt
        vase_desc_map[st].append(txt)
    vase_text_map = {st: " ".join(parts) for st, parts in vase_desc_map.items()}

    def _pidx(phrase: str | None) -> int | None:
        if not phrase:
            return None
        idx = phrase_to_idx.get(phrase)
        if idx is not None:
            return idx
        return phrase_lower_to_idx.get(phrase.strip().lower())

    def _fallback_overlap(text: str, phrase: str) -> float:
        toks = [t for t in phrase.lower().replace(",", " ").split() if len(t) >= 3]
        if not toks or not text:
            return 0.0
        hits = sum(1 for t in toks if t in text)
        return (hits / len(toks)) * 2.5

    def text_z(stem, node_id, phrase) -> float:
        if not stem or not node_id or not phrase:
            return 0.0
        pidx = _pidx(str(phrase))
        key = f"{stem}::{node_id}"
        if pidx is not None:
            ridx = node_key_to_row.get(key)
            if ridx is not None:
                return float(node_z[ridx, pidx])
            return 0.0
        return _fallback_overlap(node_desc_map.get(key, ""), str(phrase))

    def max_node_text_z(stem, phrase, zone=None) -> float:
        if not stem or not phrase:
            return 0.0
        pidx = _pidx(str(phrase))
        st = str(stem)
        zn = (str(zone).strip().lower() if zone is not None else "")
        if pidx is not None:
            rows = stem_zone_rows.get((st, zn), []) if zn else stem_rows.get(st, [])
            if not rows:
                return 0.0
            return float(np.max(node_z[rows, pidx]))
        return _fallback_overlap(vase_text_map.get(st, ""), str(phrase))

    def vase_text_z(stem, phrase) -> float:
        if not stem or not phrase:
            return 0.0
        pidx = _pidx(str(phrase))
        st = str(stem)
        if pidx is not None:
            ridx = vase_to_row.get(st)
            if ridx is not None:
                return float(vase_z[ridx, pidx])
            return 0.0
        return _fallback_overlap(vase_text_map.get(st, ""), str(phrase))

    def bbox_iou(x1, y1, x2, y2, ax1, ay1, ax2, ay2) -> float:
        vals = (x1, y1, x2, y2, ax1, ay1, ax2, ay2)
        if any(v is None for v in vals):
            return 0.0
        ix1, iy1 = max(x1, ax1), max(y1, ay1)
        ix2, iy2 = min(x2, ax2), min(y2, ay2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        a1 = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        a2 = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        union = a1 + a2 - inter
        return float(inter / union) if union > 0 else 0.0

    def bbox_intersects(x1, y1, x2, y2, ax1, ay1, ax2, ay2) -> int:
        vals = (x1, y1, x2, y2, ax1, ay1, ax2, ay2)
        if any(v is None for v in vals):
            return 0
        return int(max(x1, ax1) < min(x2, ax2) and max(y1, ay1) < min(y2, ay2))

    def bbox_contains(x1, y1, x2, y2, ax1, ay1, ax2, ay2) -> int:
        vals = (x1, y1, x2, y2, ax1, ay1, ax2, ay2)
        if any(v is None for v in vals):
            return 0
        cx, cy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
        return int(x1 <= cx <= x2 and y1 <= cy <= y2)

    def bbox_dist(x1, y1, x2, y2, ax1, ay1, ax2, ay2) -> float:
        vals = (x1, y1, x2, y2, ax1, ay1, ax2, ay2)
        if any(v is None for v in vals):
            return 9999.0
        cx1, cy1 = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        cx2, cy2 = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
        return float(math.hypot(cx1 - cx2, cy1 - cy2))

    def count_clusters_1d(vals_csv, gap) -> int:
        if not vals_csv:
            return 0
        try:
            nums = sorted(float(x) for x in str(vals_csv).split(",") if x.strip() != "")
        except ValueError:
            return 0
        if not nums:
            return 0
        g = float(gap) if gap is not None else 80.0
        clusters = 1
        for prev, cur in zip(nums, nums[1:]):
            if cur - prev >= g:
                clusters += 1
        return clusters

    conn.create_function("TEXT_Z", 3, text_z)
    conn.create_function("MAX_NODE_TEXT_Z", 2, lambda s, p: max_node_text_z(s, p, None))
    conn.create_function("MAX_NODE_TEXT_Z", 3, max_node_text_z)
    conn.create_function("VASE_TEXT_Z", 2, vase_text_z)
    conn.create_function("BBOX_IOU", 8, bbox_iou)
    conn.create_function("BBOX_INTERSECTS", 8, bbox_intersects)
    conn.create_function("BBOX_CONTAINS", 8, bbox_contains)
    conn.create_function("BBOX_DIST", 8, bbox_dist)
    conn.create_function("COUNT_CLUSTERS_1D", 2, count_clusters_1d)


def build_pure_kg_v2_sql(plan: dict) -> str:
    """Assemble a clean, self-contained SQLite query string for a PureGraphPlan."""
    with_sql = (plan.get("with_sql") or "").strip()
    criteria = plan.get("criteria") or []
    crit_sum = " + ".join(f"(CASE WHEN ({c['sql_expr']}) THEN 1 ELSE 0 END)" for c in criteria) or "0"
    rank_sql = (plan.get("rank_sql") or "0.0").strip()
    prefix = (with_sql + "\n") if with_sql else ""
    return (
        f"{prefix}SELECT v.stem,\n"
        f"       ({crit_sum}) * 1000.0 + ({rank_sql}) AS score\n"
        f"FROM vases v\n"
        f"ORDER BY score DESC, v.stem ASC"
    )


def run_pure_kg_v2_plan(plan: dict, conn: sqlite3.Connection | None = None) -> list[tuple[str, float]]:
    """Execute a PureGraphPlan (with_sql + atomic criteria + rank_sql) on Pure KG v2."""
    c = conn or con
    assert c is not None, "Call lab.setup() before executing SQL plans."
    with_sql = (plan.get("with_sql") or "").strip()
    criteria = plan.get("criteria") or []
    rank_sql = (plan.get("rank_sql") or "0.0").strip()
    crit_cols = ", ".join(f"CASE WHEN ({cr['sql_expr']}) THEN 1 ELSE 0 END AS c{i}" for i, cr in enumerate(criteria))
    select_bits = f", {crit_cols}" if crit_cols else ""
    sql = f"{with_sql}\nSELECT v.stem, ({rank_sql}) AS tie_score{select_bits} FROM vases v"
    rows = c.execute(sql).fetchall()
    scored = []
    for row in rows:
        stem = str(row[0])
        tie = float(row[1]) if row[1] is not None else 0.0
        bits = tuple(int(bool(x)) for x in row[2:])
        passed = sum(bits)
        comp = passed * 1000.0 + tie
        scored.append((passed, tie, bits, stem, comp))
    scored.sort(key=lambda x: (-x[0], -x[1], tuple(-b for b in x[2]), x[3]))
    return [(x[3], round(x[4], 6)) for x in scored]


def setup(repo_dir: str = "repo", data_dir: str = "vase_retrieval_250") -> None:
    """Extract all 250 museum vase images + vsg_250_pure_graph_v2.db + pure_kg_v2_phrase_z.npz + full_eval_250.json."""
    global DATA_DIR, DB_PATH, PHRASE_Z_PATH, IMG_DIR, ALL_STEMS, VASE_LABELS, GOLD, QUERIES, METHODS, SQL_PLANS, con, df_vases
    DATA_DIR = Path(data_dir)
    DB_PATH = DATA_DIR / "vsg_250_pure_graph_v2.db"
    PHRASE_Z_PATH = DATA_DIR / "pure_kg_v2_phrase_z.npz"
    IMG_DIR = DATA_DIR / "images"
    zip_path = Path(repo_dir) / "colab_bundle.zip"
    assert zip_path.exists(), f"Bundle not found at {zip_path}. Clone the repo first."

    if not DB_PATH.exists() or not PHRASE_Z_PATH.exists() or not (DATA_DIR / "full_eval_250.json").exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(DATA_DIR)

    ev = json.loads((DATA_DIR / "full_eval_250.json").read_text())
    ALL_STEMS = ev["stems"]
    VASE_LABELS = ev["vase_labels"]
    GOLD = {q: set(stems) for q, stems in ev["gold"].items()}
    # Use clear, strictly visual & archaeologically neutral wording for all 5 search tasks
    QUERIES = {
        "q1": {
            "title": "Task 1 — Three Draped Standing Figures",
            "query": "Find vases showing three draped standing figures in a row with covered arms and no held objects.",
            "short_clip": "vase painting with three draped standing figures in a row",
            "criteria": "Three standing draped figures in a row, arms covered by drapery, holding no objects.",
        },
        "q2": {
            "title": "Task 2 — Figure Holding a Wreath",
            "query": "Find vases where a figure is holding a wreath in their hand.",
            "short_clip": "vase painting of a figure holding a wreath in hand",
            "criteria": "A wreath held in a hand (not only worn on the head or hanging in the background).",
        },
        "q4": {
            "title": "Task 3 — Frontal Face",
            "query": "Find vases depicting a face turned straight toward the viewer.",
            "short_clip": "vase painting with a frontal face looking straight at the viewer",
            "criteria": "Both eyes and nose facing directly forward (not profile or three-quarter view).",
        },
        "q9": {
            "title": "Task 4 — Vessel Painted Inside the Scene",
            "query": "Find vases that show another vessel painted inside the figural scene.",
            "short_clip": "vase painting showing a cup, jug, or vessel painted inside the scene",
            "criteria": "A vessel depicted within the painted scene itself (not the physical vase being photographed).",
        },
        "q10": {
            "title": "Task 5 — Multiple Ground Levels",
            "query": "Find vases where figures stand on multiple staggered ground levels inside one unified scene.",
            "short_clip": "vase painting where figures stand on multiple ground levels in one unified scene",
            "criteria": "Figures placed at different heights inside one unified scene (not separated by horizontal divider bands).",
        },
    }
    legacy_method = "llm2queryKG_v2"
    METHODS = {
        name.replace(legacy_method, "llm2query").replace(" (alone, zero regexes)", " (standalone)"): method
        for name, method in ev["methods"].items()
    }
    SQL_PLANS = {
        name.replace(legacy_method, "llm2query"): plans
        for name, plans in ev["sql_plans"].items()
    }

    con = sqlite3.connect(DB_PATH)
    _register_pure_kg_udfs(con, PHRASE_Z_PATH)
    df_vases = pd.read_sql_query("SELECT * FROM vases ORDER BY stem", con)

    missing = [s for s in ALL_STEMS if not (IMG_DIR / f"{s}.jpg").exists()]
    assert len(ALL_STEMS) == 250 and len(df_vases) == 250 and not missing, f"Missing {len(missing)} images"
    n_nodes = con.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    n_rels = con.execute("SELECT COUNT(*) FROM relations").fetchone()[0]
    print(
        f"Ready! Loaded all {len(ALL_STEMS)} museum vases + Pure KG v2 SQLite DB "
        f"({DB_PATH.stat().st_size/1e6:.1f} MB | {n_nodes:,} nodes | {n_rels:,} relations | 3 lossless tables)."
    )
    print("Challenge gold counts:", {q.upper(): len(g) for q, g in GOLD.items()})


def short_name(stem: str) -> str:
    return stem.split("__")[-1]


def img_data_uri(stem: str, max_px: int = 220) -> str:
    key = (stem, max_px)
    if key not in _B64_CACHE:
        im = Image.open(IMG_DIR / f"{stem}.jpg").convert("RGB")
        im.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=78)
        _B64_CACHE[key] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return _B64_CACHE[key]


def render_vase_grid_html(
    items, gold_set=None, cols: int = 5, title: str = "", subtitle: str = "",
    *, image_height: int = 140, min_card_width: int | None = None, label_size: int = 11,
) -> str:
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
            f"<span style='color:#475569;font-size:{label_size}px;'>score: {it['score']:.3f}</span>"
            if it.get("score") is not None
            else ""
        )
        note_txt = f"<div style='font-size:{label_size}px;color:#334155;margin-top:2px;'>{it['note']}</div>" if it.get("note") else ""
        uri = img_data_uri(st, max(220, image_height))
        cards.append(
            f"<div style='border:2px solid {border};background:{bg};border-radius:10px;padding:6px;display:flex;flex-direction:column;'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;font-size:12px;'>{badge}{sc_txt}</div>"
            f"<div style='height:{image_height}px;display:flex;align-items:center;justify-content:center;background:#0f172a;border-radius:6px;overflow:hidden;'>"
            f"<img src='{uri}' style='max-height:{image_height}px;max-width:100%;object-fit:contain;'/></div>"
            f"<div style='font-size:{label_size}px;font-weight:600;margin-top:5px;word-break:break-all;color:#0f172a;'>{short_name(st)}</div>"
            f"{note_txt}</div>"
        )
    hdr = f"<h4 style='margin:10px 0 4px 0;color:#0f172a;'>{title}</h4>" if title else ""
    sub = f"<div style='color:#475569;font-size:13px;margin-bottom:8px;'>{subtitle}</div>" if subtitle else ""
    columns = (
        f"repeat(auto-fill, minmax(min(100%, {min_card_width}px), 1fr))"
        if min_card_width is not None
        else f"repeat({cols}, minmax(0, 1fr))"
    )
    grid = f"<div style='display:grid;grid-template-columns:{columns};gap:10px;'>{''.join(cards)}</div>"
    return f"<div style='font-family:system-ui,sans-serif;'>{hdr}{sub}{grid}</div>"


def _df_to_styled_html(df: pd.DataFrame, max_rows: int = 10) -> str:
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
# 100% PURE HTML + JS INTERACTIVE WIDGETS (ZERO ipywidgets!)
# ==============================================================================
def _widget_cta_header(title: str, subtitle: str = "", right_html: str = "") -> str:
    text = subtitle or title
    return (
        "<div style='background:#12141a;color:#f8fafc;border-radius:10px;padding:10px 14px;margin-bottom:12px;"
        "display:flex;justify-content:space-between;align-items:center;gap:12px;font-family:system-ui,sans-serif;'>"
        f"<div style='font-size:13.5px;font-weight:500;color:#e2e8f0;line-height:1.4;'>{text}</div>"
        f"{right_html}"
        "</div>"
    )


VIEWER_URL = "https://alfaranoandrea.github.io/vsg-qwen38-xhigh-preview/"


def show_interactive_viewer(height: int = 760) -> None:
    """Section 0: Embed the live interactive HTML Scene Graph viewer right inside Colab."""
    display(HTML(_widget_cta_header(
        "Play With Me! — Interactive Scene-Graph Preview",
        "Click any vase on the left rail and hover over regions or graph nodes to explore how an artwork is broken down.",
        f"<a href='{VIEWER_URL}' target='_blank' style='color:#f4cb7a;font-weight:600;font-size:12px;white-space:nowrap;text-decoration:none;border:1px solid rgba(244,203,122,0.45);padding:5px 10px;border-radius:8px;'>Open fullscreen ↗</a>",
    )))
    display(IFrame(src=VIEWER_URL, width="100%", height=height))


CURATED_HARD_NEGATIVES: dict[str, list[tuple[str, str]]] = {
    "q1": [
        ("vasevqa__getty_ext_80_AE_139_1", "3 draped figures, but bare arm / staff"),
        ("images__getty_81_AE_189_v1", "3 figures, but holding objects"),
        ("vasevqa__bapd_16778", "3 figures, but bare arms & objects"),
        ("vasevqa__bapd_21465", "3 figures, but extended bare arms"),
        ("vasevqa__bapd_28844", "3 figures, but holding objects"),
    ],
    "q2": [
        ("images__getty_75_AE_81_v1", "Wreath worn on head (not held)"),
        ("images__getty_79_AE_204_v1", "Wreath worn on head (not held)"),
        ("images__getty_79_AE_203_v1", "Wreath on head / background"),
        ("images__getty_79_AE_25_1_v1", "Wreath near head, not held"),
        ("images__getty_76_AE_19_v1", "Wreath overlapping head"),
    ],
    "q4": [
        ("vasevqa__symp_other_greece_016_attica_5dfe34e5", "Three-quarter face (not strictly frontal)"),
        ("vasevqa__symp_etruria_061_vulci_98d9569b", "Three-quarter turn (not frontal)"),
        ("vasevqa__bapd_13687", "Three-quarter face (not frontal)"),
        ("vasevqa__getty_ext_71_AE_250", "Turned face (not strictly frontal)"),
        ("vasevqa__bapd_5736", "Profile head motif (not frontal)"),
    ],
    "q9": [
        ("vasevqa__bapd_13371", "Carrier vessel only — no painted pot"),
        ("vasevqa__bapd_32053", "Rich scene, but no painted vessel"),
        ("vasevqa__getty_ext_86_AE_680", "Complex scene, no vessel inside"),
        ("vasevqa__getty_ext_80_AE_155_1", "Carrier vessel only — no painted pot"),
        ("vasevqa__bapd_7989", "Multiple figures, no painted vessel"),
    ],
    "q10": [
        ("images__getty_77_AE_11_v1", "Stacked horizontal friezes (divider band)"),
        ("vasevqa__bapd_15038", "Separate stacked bands (not unified)"),
        ("vasevqa__bapd_3891", "Stacked friezes with horizontal divider"),
        ("vasevqa__bapd_7989", "Separate registers (not unified)"),
        ("vasevqa__getty_ext_86_AE_49", "Stacked horizontal bands"),
    ],
}


def show_challenge_explorer() -> None:
    """Ch. 1: Pure HTML+JS Positive (✅) vs. Hand-Curated Near-Miss (❌) Explorer (instant tabs!)."""
    uid = "ce_" + uuid.uuid4().hex[:8]
    qs = ["q1", "q2", "q4", "q9", "q10"]
    btns, panes = [], []
    card_layout = {"image_height": 250, "min_card_width": 220, "label_size": 14}
    for idx, q in enumerate(qs):
        active = idx == 0
        gold = GOLD[q]
        pos_items = [{"stem": st, "rank": i + 1, "note": "Verified True Match"} for i, st in enumerate(sorted(gold)[:5])]
        neg_items = [
            {"stem": st, "rank": i + 1, "note": reason}
            for i, (st, reason) in enumerate(CURATED_HARD_NEGATIVES[q])
            if st not in gold
        ]
        btns.append(
            f"<button class='{uid}-btn' data-q='{q}' onclick=\"{uid}_tab('{q}')\" "
            f"style='padding:8px 14px;border-radius:8px;border:1px solid #cbd5e1;cursor:pointer;font-weight:600;font-size:16px;"
            f"background:{'#1e293b' if active else '#f1f5f9'};color:{'#ffffff' if active else '#0f172a'};'>"
            f"{QUERIES[q]['title']}</button>"
        )
        hdr = (
            f"<div style='background:#f8fafc;border:1px solid #cbd5e1;border-radius:10px;padding:10px 14px;margin:10px 0;font-size:16px;color:#0f172a;'>"
            f"<b>Question:</b> {QUERIES[q]['query']}<br><b>Visual Rule:</b> {QUERIES[q]['criteria']}</div>"
        )
        body = (
            hdr
            + render_vase_grid_html(pos_items, gold_set=gold, title=f"Verified True Matches (showing {len(pos_items)} of {len(gold)})", **card_layout)
            + render_vase_grid_html(neg_items, gold_set=gold, title="Curated Near-Misses (Visually Tricky Non-Matches)", **card_layout)
        )
        panes.append(f"<div id='{uid}-{q}' class='{uid}-pane' style='display:{'block' if active else 'none'};'>{body}</div>")

    cta = _widget_cta_header(
        "Spot the Difference! — True Matches vs. Tricky Near-Misses",
        "Click through the 5 tasks below to see how small visual details separate true matches (✅) from near-misses (❌).",
    )
    html = f"""
    <div style='font-family:system-ui,sans-serif;background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;padding:14px;'>
      {cta}
      <div style='display:flex;flex-wrap:wrap;gap:8px;margin-bottom:6px;'>{''.join(btns)}</div>
      {''.join(panes)}
    </div>
    <script>
      function {uid}_tab(q) {{
        document.querySelectorAll('.{uid}-pane').forEach(el => el.style.display = 'none');
        document.getElementById('{uid}-' + q).style.display = 'block';
        document.querySelectorAll('.{uid}-btn').forEach(b => {{
          const on = b.getAttribute('data-q') === q;
          b.style.background = on ? '#1e293b' : '#f1f5f9';
          b.style.color = on ? '#ffffff' : '#0f172a';
        }});
      }}
    </script>
    """
    display(HTML(html))


def show_tie_trap_simulator() -> None:
    """Ch. 2: Pure HTML+JS 60-FPS Interactive Tie-Breaking Trap Simulator."""
    uid = "tt_" + uuid.uuid4().hex[:8]
    html = f"""
    <div style='font-family:system-ui,sans-serif;background:#ffffff;border:1px solid #cbd5e1;border-radius:12px;padding:18px 22px;max-width:780px;color:#0f172a;'>
      <h4 style='margin:0 0 6px 0;'>Interactive Tie-Breaking Trap Simulator</h4>
      <div style='font-size:13px;color:#475569;margin-bottom:14px;'>
        Drag the sliders to see how naive alphabetical tie-breaking distorts Average Precision (AP) compared to exact tie-equivariance.
      </div>
      <div style='display:flex;gap:28px;flex-wrap:wrap;margin-bottom:16px;background:#f8fafc;padding:12px 16px;border-radius:10px;border:1px solid #e2e8f0;'>
        <label style='font-size:13px;font-weight:600;'>
          Tied Vases (m): <span id='{uid}-mval' style='color:#2563eb;'>40</span><br>
          <input id='{uid}-m' type='range' min='5' max='150' step='5' value='40' style='width:220px;margin-top:4px;'/>
        </label>
        <label style='font-size:13px;font-weight:600;'>
          Positives Inside Tie (c): <span id='{uid}-cval' style='color:#2563eb;'>3</span><br>
          <input id='{uid}-c' type='range' min='1' max='10' step='1' value='3' style='width:220px;margin-top:4px;'/>
        </label>
      </div>
      <div id='{uid}-bars'></div>
    </div>
    <script>
      (function() {{
        const mEl = document.getElementById('{uid}-m');
        const cEl = document.getElementById('{uid}-c');
        const mVal = document.getElementById('{uid}-mval');
        const cVal = document.getElementById('{uid}-cval');
        const out = document.getElementById('{uid}-bars');
        function update() {{
          const m = parseInt(mEl.value, 10);
          const c = Math.min(parseInt(cEl.value, 10), m);
          mVal.textContent = m;
          cVal.textContent = c;
          const opt = 1.0;
          let pessSum = 0;
          for (let k = 1; k <= c; k++) pessSum += k / (m - c + k);
          const pess = pessSum / c;
          let exactSum = 0;
          for (let j = 1; j <= m; j++) {{
            const other = m > 1 ? ((c - 1) * (j - 1) / (m - 1)) : 0;
            exactSum += (c / m) * ((1.0 + other) / j);
          }}
          const exact = exactSum / c;
          const rows = [
            ['Optimistic Tie-Break (Lucky Order)', opt, '#16a34a', '#dcfce7'],
            ['Exact Tie-Equivariant Expectation (Fair Truth)', exact, '#2563eb', '#dbeafe'],
            ['Pessimistic Tie-Break (Unlucky Order)', pess, '#dc2626', '#fee2e2'],
          ];
          const gap = (opt - pess).toFixed(3);
          let h = `<div style="font-size:13px;color:#334155;margin-bottom:10px;">Swing between lucky & unlucky tie-breaking: <b>${{gap}} AP</b></div>`;
          rows.forEach(([lbl, val, col, bg]) => {{
            const pct = Math.max(2, val * 100).toFixed(1);
            h += `<div style="margin:10px 0;">
              <div style="display:flex;justify-content:space-between;font-size:13px;font-weight:600;margin-bottom:4px;">
                <span>${{lbl}}</span><span style="color:${{col}};">AP = ${{val.toFixed(3)}}</span>
              </div>
              <div style="width:100%;height:26px;background:${{bg}};border-radius:8px;overflow:hidden;">
                <div style="width:${{pct}}%;height:100%;background:${{col}};border-radius:8px;"></div>
              </div>
            </div>`;
          }});
          out.innerHTML = h;
        }}
        mEl.addEventListener('input', update);
        cEl.addEventListener('input', update);
        update();
      }})();
    </script>
    """
    display(HTML(html))


def show_live_clip_search(search_fn) -> None:
    """Ch. 3: Pure HTML + Colab callback Live Free-Text CLIP Search Engine."""
    uid = "clip_" + uuid.uuid4().hex[:8]
    cb_name = f"vlab_{uid}_search"

    def _cb(qtxt: str):
        rk, ms = search_fn(qtxt.strip())
        top12 = [{"stem": st, "rank": i + 1, "score": sc} for i, (st, sc) in enumerate(rk[:12])]
        return HTML(render_vase_grid_html(top12, cols=4, title=f"Live CLIP Top-12 out of 250 Vases ({ms:.1f} ms)", subtitle=f'Query: "{qtxt}"'))

    has_cb = _register_cb(cb_name, _cb)
    default_q = "Greek vase painting of a warrior with shield and spear"
    rk0, ms0 = search_fn(default_q)
    init_html = render_vase_grid_html(
        [{"stem": st, "rank": i + 1, "score": sc} for i, (st, sc) in enumerate(rk0[:12])],
        cols=4,
        title=f"Live CLIP Top-12 out of 250 Vases ({ms0:.1f} ms)",
        subtitle=f'Query: "{default_q}"',
    )

    cta = _widget_cta_header(
        "Try Your Own Search! — Live CLIP Across All 250 Vases",
        "Type any English phrase (e.g. \"winged figure\", \"horse and chariot\", \"frontal face\") and press Search to test CLIP live.",
    )
    html = f"""
    <div style='font-family:system-ui,sans-serif;background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;padding:14px;'>
      {cta}
      <div style='display:flex;gap:8px;margin-bottom:10px;'>
        <input id='{uid}-q' type='text' value='{default_q}' style='flex:1;padding:8px 12px;border:1px solid #cbd5e1;border-radius:8px;font-size:14px;'/>
        <button onclick="{uid}_go()" style='padding:8px 16px;background:#2563eb;color:#fff;border:none;border-radius:8px;font-weight:600;cursor:pointer;'>Search All 250 Vases</button>
      </div>
      <div id='{uid}-out'>{init_html}</div>
    </div>
    <script>
      async function {uid}_go() {{
        const q = document.getElementById('{uid}-q').value;
        const out = document.getElementById('{uid}-out');
        out.innerHTML = '<div style="padding:16px;color:#475569;">Searching all 250 vases with CLIP...</div>';
        if ({'true' if has_cb else 'false'} && window.google && google.colab && google.colab.kernel) {{
          const res = await google.colab.kernel.invokeFunction('{cb_name}', [q], {{}});
          out.innerHTML = res.data['text/html'];
        }} else {{
          out.innerHTML = '<div style="padding:12px;color:#dc2626;">Run inside Google Colab to invoke live search callbacks.</div>';
        }}
      }}
    </script>
    """
    display(HTML(html))


def show_embedding_gallery() -> None:
    """Ch. 3: 100% client-side HTML+JS Dropdown Gallery comparing all dense embedding models."""
    uid = "emb_" + uuid.uuid4().hex[:8]
    emb_models = [m for m in [LIVE_CLIP_NAME, "CLIP (ViT-L/14)", "SigLIP 2 (SO400M)", "EmbeddingGemma 2", "Qwen3-VL-Embed-8B"] if m in METHODS]
    qs = ["q1", "q2", "q4", "q9", "q10"]

    stems: set[str] = set()
    gal_data: dict[str, dict[str, dict]] = {}
    gold_map: dict[str, list[str]] = {q: sorted(GOLD[q]) for q in qs}
    q_titles: dict[str, str] = {q: QUERIES[q]["title"] for q in qs}

    for mname in emb_models:
        gal_data[mname] = {}
        for q in qs:
            rk = METHODS[mname]["rankings"][q]
            ev = eval_ranking_exact(rk, GOLD[q])
            top20 = [[st, round(float(sc), 4)] for st, sc in rk[:20]]
            for st, _ in top20:
                stems.add(st)
            gal_data[mname][q] = {
                "top20": top20,
                "sub": f"AP={ev['AP']:.3f} | MRR={ev['MRR']:.3f} | Top5={ev['Top 5']:.1%} | 1st Hit=#{ev['1st Hit']:.1f} | Half=#{ev['Half']:.1f}",
            }

    thumbs: dict[str, str] = {}
    for st in sorted(stems):
        key = (st, 140)
        if key not in _B64_CACHE:
            im = Image.open(IMG_DIR / f"{st}.jpg").convert("RGB")
            im.thumbnail((140, 140), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=72)
            _B64_CACHE[key] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        thumbs[st] = _B64_CACHE[key]

    def _render_html(mname: str, q: str, K: int) -> str:
        rk = METHODS[mname]["rankings"][q]
        m = eval_ranking_exact(rk, GOLD[q])
        items = [{"stem": st, "rank": i + 1, "score": sc} for i, (st, sc) in enumerate(rk[: int(K)])]
        return render_vase_grid_html(
            items,
            gold_set=GOLD[q],
            cols=5,
            title=f"{mname} — {QUERIES[q]['title']} (Top {K} of 250)",
            subtitle=f"AP={m['AP']:.3f} | MRR={m['MRR']:.3f} | Top5={m['Top 5']:.1%} | 1st Hit=#{m['1st Hit']:.1f} | Half=#{m['Half']:.1f}",
        )

    m_opts = "".join(f"<option value='{m}' {'selected' if m == 'Qwen3-VL-Embed-8B' else ''}>{m}</option>" for m in emb_models)
    q_opts = "".join(f"<option value='{q}' {'selected' if q == 'q2' else ''}>{QUERIES[q]['title']}</option>" for q in qs)
    init_html = _render_html("Qwen3-VL-Embed-8B", "q2", 10)
    payload_json = json.dumps({"data": gal_data, "gold": gold_map, "q_titles": q_titles, "thumbs": thumbs}, separators=(",", ":"))

    cta = (
        "<div style='background:#12141a;color:#f8fafc;border-radius:10px;padding:10px 14px;margin-bottom:12px;"
        "display:flex;justify-content:space-between;align-items:center;gap:12px;font-family:system-ui,sans-serif;'>"
        "<div>"
        "<div style='font-size:15px;font-weight:700;color:#f4cb7a;'>Compare AI Models! — See How Different Embedding Models Rank the Same Question</div>"
        "<div style='font-size:12.5px;color:#cbd5e1;margin-top:2px;'>Switch between CLIP, SigLIP 2, EmbeddingGemma 2, and Qwen3-VL-8B — play with the task and Top-K menus to see where each model succeeds or misses.</div>"
        "</div></div>"
    )
    html = f"""
    <div style='font-family:system-ui,sans-serif;background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;padding:14px;'>
      {cta}
      <div style='display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin-bottom:10px;'>
        <label style='font-size:13px;font-weight:600;color:#0f172a;'>Model: <select id='{uid}-m' onchange="{uid}_upd()" style='padding:6px 10px;border-radius:6px;border:1px solid #cbd5e1;'>{m_opts}</select></label>
        <label style='font-size:13px;font-weight:600;color:#0f172a;'>Question: <select id='{uid}-q' onchange="{uid}_upd()" style='padding:6px 10px;border-radius:6px;border:1px solid #cbd5e1;'>{q_opts}</select></label>
        <label style='font-size:13px;font-weight:600;color:#0f172a;'>Top-K: <select id='{uid}-k' onchange="{uid}_upd()" style='padding:6px 10px;border-radius:6px;border:1px solid #cbd5e1;'>
          <option value='10' selected>Top 10</option><option value='15'>Top 15</option><option value='20'>Top 20</option>
        </select></label>
      </div>
      <div id='{uid}-out'>{init_html}</div>
    </div>
    <script>
      (function() {{
        const PAYLOAD = {payload_json};
        function shortName(st) {{
          const parts = st.split('__');
          return parts[parts.length - 1];
        }}
        window.{uid}_upd = function() {{
          const m = document.getElementById('{uid}-m').value;
          const q = document.getElementById('{uid}-q').value;
          const k = parseInt(document.getElementById('{uid}-k').value, 10);
          const entry = (PAYLOAD.data[m] || {{}})[q];
          if (!entry) return;
          const goldSet = new Set(PAYLOAD.gold[q] || []);
          const items = entry.top20.slice(0, k);
          const cards = items.map(([stem, score], i) => {{
            const isHit = goldSet.has(stem);
            const border = isHit ? '#16a34a' : '#dc2626';
            const bg = isHit ? '#f0fdf4' : '#fef2f2';
            const icon = isHit ? ' ✅' : ' ❌';
            const uri = PAYLOAD.thumbs[stem] || '';
            return `<div style='border:2px solid ${{border}};background:${{bg}};border-radius:10px;padding:6px;display:flex;flex-direction:column;'>`
              + `<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;font-size:12px;'>`
              + `<span style='font-weight:700;color:${{border}};'>#${{i + 1}}${{icon}}</span>`
              + `<span style='color:#475569;font-size:11px;'>score: ${{Number(score).toFixed(3)}}</span></div>`
              + `<div style='height:140px;display:flex;align-items:center;justify-content:center;background:#0f172a;border-radius:6px;overflow:hidden;'>`
              + `<img src='${{uri}}' style='max-height:140px;max-width:100%;object-fit:contain;'/></div>`
              + `<div style='font-size:11px;font-weight:600;margin-top:5px;word-break:break-all;color:#0f172a;'>${{shortName(stem)}}</div></div>`;
          }}).join('');
          const title = `${{m}} — ${{PAYLOAD.q_titles[q] || q}} (Top ${{k}} of 250)`;
          document.getElementById('{uid}-out').innerHTML =
            `<div style='font-family:system-ui,sans-serif;'>`
            + `<h4 style='margin:10px 0 4px 0;color:#0f172a;'>${{title}}</h4>`
            + `<div style='color:#475569;font-size:13px;margin-bottom:8px;'>${{entry.sub}}</div>`
            + `<div style='display:grid;grid-template-columns:repeat(5, minmax(0, 1fr));gap:10px;'>${{cards}}</div></div>`;
        }};
      }})();
    </script>
    """
    display(HTML(html))


def show_scene_graph_inspector() -> None:
    """Section 3.2: 100% client-side HTML + SVG Layer Overlay + Tabbed Pure KG v2 Inspector (ALL 250 Vases!)."""
    import gzip

    uid = "sg_" + uuid.uuid4().hex[:8]
    cur = con.cursor()

    def _clean(val):
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return ""
        return val.item() if hasattr(val, "item") else val

    sg_all: dict[str, dict] = {}
    thumbs: dict[str, str] = {}
    for st in ALL_STEMS:
        nodes_rows = [
            [_clean(x) for x in row]
            for row in cur.execute(
                "SELECT node_id, parent_id, zone, node_type, x1, y1, x2, y2, description FROM nodes WHERE stem=?",
                (st,),
            ).fetchall()
        ]
        rels_rows = [
            [_clean(x) for x in row]
            for row in cur.execute(
                "SELECT src_id, rel_type, dst_id FROM relations WHERE stem=?",
                (st,),
            ).fetchall()
        ]
        sg_all[st] = {"n": nodes_rows, "r": rels_rows}
        tkey = (st, 220, 65)
        if tkey not in _B64_CACHE:
            im = Image.open(IMG_DIR / f"{st}.jpg").convert("RGB")
            im.thumbnail((220, 220), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=65)
            _B64_CACHE[tkey] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        thumbs[st] = _B64_CACHE[tkey]

    sg_gz_b64 = base64.b64encode(gzip.compress(json.dumps(sg_all, separators=(",", ":")).encode("utf-8"))).decode("ascii")
    thumbs_json = json.dumps(thumbs, separators=(",", ":"))

    default_stem = "images__yuag_1938" if "images__yuag_1938" in ALL_STEMS else ALL_STEMS[0]
    v_opts = "".join(
        f"<option value='{s}' {'selected' if s == default_stem else ''}>{short_name(s)} ({len(sg_all[s]['n'])} nodes · {len(sg_all[s]['r'])} rels)</option>"
        for s in ALL_STEMS
    )

    cta = _widget_cta_header(
        "Inspect Any of the 250 Vases! — Pure KG v2 Scene-Graph Inspector",
        "Pick any vase to explore its lossless 3-table Pure KG v2 graph: toggle node_type layers (Entities, Parts, Scene Containers, Borders) and inspect semantic + spatial relations.",
    )
    html = f"""
    <div style='font-family:system-ui,sans-serif;background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;padding:14px;'>
      <style>
        .{uid}-tbl table{{border-collapse:collapse;width:100%;font-family:system-ui,sans-serif;font-size:12px;}}
        .{uid}-tbl th{{background:#1e293b;color:#f8fafc;padding:6px 8px;text-align:left;position:sticky;top:0;}}
        .{uid}-tbl td{{padding:5px 8px;border-bottom:1px solid #e2e8f0;color:#0f172a;vertical-align:top;}}
        .{uid}-tbl tr:nth-child(even){{background:#f8fafc;}}
      </style>
      {cta}
      <div style='display:flex;gap:14px;flex-wrap:wrap;align-items:center;margin-bottom:8px;'>
        <label style='font-size:13px;font-weight:600;color:#0f172a;'>Vase (all 250):
          <select id='{uid}-v' onchange="{uid}_upd()" style='padding:6px 10px;border-radius:6px;border:1px solid #cbd5e1;max-width:360px;'>{v_opts}</select>
        </label>
        <label style='font-size:13px;color:#0f172a;'><input id='{uid}-ent' type='checkbox' checked onchange="{uid}_layers()"/> Entities (cyan)</label>
        <label style='font-size:13px;color:#0f172a;'><input id='{uid}-part' type='checkbox' checked onchange="{uid}_layers()"/> Parts (yellow)</label>
        <label style='font-size:13px;color:#0f172a;'><input id='{uid}-sc' type='checkbox' checked onchange="{uid}_layers()"/> Scene Containers (amber)</label>
        <label style='font-size:13px;color:#0f172a;'><input id='{uid}-brd' type='checkbox' onchange="{uid}_layers()"/> Borders &amp; Carrier (pink)</label>
      </div>
      <div id='{uid}-out' style='color:#64748b;font-size:13px;padding:8px;'>Loading 250 Pure KG v2 scene graphs…</div>
    </div>
    <script>
      (function() {{
        const SG_GZ_B64 = "{sg_gz_b64}";
        const THUMBS = {thumbs_json};
        let SG = null;
        let activeTab = 'entities';

        function esc(s) {{
          return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
        }}
        function shortName(st) {{
          const p = st.split('__');
          return p[p.length - 1];
        }}
        function makeTable(headers, rows) {{
          if (!rows || !rows.length) return "<div style='color:#64748b;padding:8px;'>No rows extracted.</div>";
          const th = headers.map(h => `<th>${{esc(h)}}</th>`).join('');
          const trs = rows.map(r => `<tr>${{r.map(c => `<td>${{esc(c)}}</td>`).join('')}}</tr>`).join('');
          return `<div class='{uid}-tbl' style='overflow-x:auto;'><table><thead><tr>${{th}}</tr></thead><tbody>${{trs}}</tbody></table></div>`;
        }}
        function svgLayer(rows, cls, color, visible) {{
          const items = [];
          for (const r of rows) {{
            const x1 = Number(r[4]), y1 = Number(r[5]), x2 = Number(r[6]), y2 = Number(r[7]);
            if (!Number.isFinite(x1) || !Number.isFinite(x2) || (x1 === 0 && x2 === 0)) continue;
            const w = Math.max(1, x2 - x1), h = Math.max(1, y2 - y1);
            const lbl = esc(String(r[0] || '').slice(0, 22));
            items.push(`<rect x='${{x1.toFixed(1)}}' y='${{y1.toFixed(1)}}' width='${{w.toFixed(1)}}' height='${{h.toFixed(1)}}' fill='none' stroke='${{color}}' stroke-width='4' vector-effect='non-scaling-stroke'/>`);
            if (lbl) {{
              items.push(`<text x='${{(x1+4).toFixed(1)}}' y='${{Math.max(20, y1-6).toFixed(1)}}' fill='${{color}}' font-size='22' font-weight='700' font-family='system-ui,sans-serif' style='paint-order:stroke;stroke:#0f172a;stroke-width:5px;'>${{lbl}}</text>`);
            }}
          }}
          return `<g class='{uid}-${{cls}}' style='display:${{visible ? 'inline' : 'none'}};'>${{items.join('')}}</g>`;
        }}

        window.{uid}_layers = function() {{
          const root = document.getElementById('{uid}-out');
          const map = {{ent: '{uid}-ent', part: '{uid}-part', sc: '{uid}-sc', brd: '{uid}-brd'}};
          for (const [k, cid] of Object.entries(map)) {{
            const show = document.getElementById(cid).checked;
            root.querySelectorAll('.{uid}-' + k).forEach(el => {{ el.style.display = show ? 'inline' : 'none'; }});
          }}
        }};

        window.{uid}_tab = function(tid) {{
          activeTab = tid;
          const root = document.getElementById('{uid}-out');
          root.querySelectorAll('.{uid}-tbtn').forEach(b => {{
            const act = b.getAttribute('data-tab') === tid;
            b.style.background = act ? '#0f172a' : '#f1f5f9';
            b.style.color = act ? '#ffffff' : '#0f172a';
          }});
          root.querySelectorAll('.{uid}-tpane').forEach(p => {{
            p.style.display = p.getAttribute('data-tab') === tid ? 'block' : 'none';
          }});
        }};

        window.{uid}_upd = function() {{
          if (!SG) return;
          const st = document.getElementById('{uid}-v').value;
          const d = SG[st];
          if (!d) return;
          const showEnt = document.getElementById('{uid}-ent').checked;
          const showPart = document.getElementById('{uid}-part').checked;
          const showSc = document.getElementById('{uid}-sc').checked;
          const showBrd = document.getElementById('{uid}-brd').checked;
          const uri = THUMBS[st] || '';

          const ents = d.n.filter(r => r[3] === 'entity');
          const parts = d.n.filter(r => r[3] === 'part');
          const scs = d.n.filter(r => r[3] === 'scene_container');
          const brds = d.n.filter(r => r[3] === 'border' || r[3] === 'carrier');
          const carriers = d.n.filter(r => r[3] === 'carrier');
          const spatialRels = d.r.filter(r => r[1] === 'immediately_left_of' || r[1] === 'above');
          const semRels = d.r.filter(r => r[1] !== 'immediately_left_of' && r[1] !== 'above');

          const svg = `<svg viewBox='0 0 1000 1000' preserveAspectRatio='none' style='position:absolute;inset:0;width:100%;height:100%;pointer-events:none;'>`
            + svgLayer(brds, 'brd', '#f472b6', showBrd)
            + svgLayer(scs, 'sc', '#fb923c', showSc)
            + svgLayer(ents, 'ent', '#22d3ee', showEnt)
            + svgLayer(parts, 'part', '#facc15', showPart)
            + `</svg>`;

          const fmtNode = r => [r[0], r[1], r[2], `[${{r[4]}}, ${{r[5]}}, ${{r[6]}}, ${{r[7]}}]`, r[8]];
          const fmtNodeWithType = r => [r[0], r[3], r[1], r[2], `[${{r[4]}}, ${{r[5]}}, ${{r[6]}}, ${{r[7]}}]`, r[8]];

          const tabs = [
            ['entities', `Entities (${{ents.length}})`, makeTable(['node_id','parent_id','zone','bbox','description'], ents.map(fmtNode))],
            ['parts', `Parts (${{parts.length}})`, makeTable(['node_id','parent_id','zone','bbox','description'], parts.map(fmtNode))],
            ['containers', `Containers & Borders (${{scs.length + brds.length}})`, makeTable(['node_id','node_type','parent_id','zone','bbox','description'], [...scs, ...brds].map(fmtNodeWithType))],
            ['nodes', `All Nodes (${{d.n.length}})`, makeTable(['node_id','node_type','parent_id','zone','bbox','description'], d.n.map(fmtNodeWithType))],
            ['relations', `Relations (${{d.r.length}})`, makeTable(['src_id','rel_type','dst_id'], d.r)],
          ];

          const tabBtns = tabs.map(([tid, lbl]) => {{
            const act = tid === activeTab;
            return `<button type='button' class='{uid}-tbtn' data-tab='${{tid}}' onclick="{uid}_tab('${{tid}}')" style='padding:6px 12px;border-radius:8px;border:1px solid #cbd5e1;cursor:pointer;font-size:12.5px;font-weight:600;background:${{act ? '#0f172a' : '#f1f5f9'}};color:${{act ? '#ffffff' : '#0f172a'}};'>${{lbl}}</button>`;
          }}).join('');
          const tabPanes = tabs.map(([tid, _, body]) => {{
            const act = tid === activeTab;
            return `<div class='{uid}-tpane' data-tab='${{tid}}' style='display:${{act ? 'block' : 'none'}};max-height:300px;overflow:auto;'>${{body}}</div>`;
          }}).join('');

          const carrierDesc = carriers.length ? String(carriers[0][8] || '') : '';
          const sceneDesc = scs.length ? String(scs[0][8] || '') : '';
          const chtml = carrierDesc ? `<div style='margin-top:6px;padding:6px 8px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px;font-size:12px;color:#334155;'><b>Carrier node:</b> ${{esc(carrierDesc.slice(0, 220))}}${{carrierDesc.length > 220 ? '…' : ''}}</div>` : '';
          const shtml = sceneDesc ? `<div style='margin-top:6px;padding:6px 8px;background:#fff7ed;border:1px solid #fed7aa;border-radius:6px;font-size:12px;color:#334155;'><b>Scene container:</b> ${{esc(sceneDesc.slice(0, 260))}}${{sceneDesc.length > 260 ? '…' : ''}}</div>` : '';

          document.getElementById('{uid}-out').innerHTML =
            `<div style='display:flex;gap:18px;align-items:flex-start;flex-wrap:wrap;margin-top:8px;'>`
            + `<div style='position:relative;display:inline-block;line-height:0;border-radius:10px;overflow:hidden;border:2px solid #334155;background:#0f172a;'>`
            + `<img src='${{uri}}' style='height:340px;width:auto;display:block;'/>${{svg}}</div>`
            + `<div style='flex:1;min-width:260px;font-size:13px;line-height:1.65;color:#0f172a;'>`
            + `<h4 style='margin:0 0 6px 0;'>${{esc(shortName(st))}}</h4>`
            + `<b>Schema:</b> Pure KG v2 (3 lossless tables: <code>vases</code>, <code>nodes</code>, <code>relations</code> — zero regex columns)<br>`
            + `<b>Node Levels:</b> <code>entity</code>=${{ents.length}} · <code>part</code>=${{parts.length}} · <code>scene_container</code>=${{scs.length}} · <code>border/carrier</code>=${{brds.length}}<br>`
            + `<b>Graph Edges:</b> ${{semRels.length}} semantic relations · ${{spatialRels.length}} deterministic spatial edges (<code>immediately_left_of</code>, <code>above</code>)`
            + `${{chtml}}${{shtml}}</div></div>`
            + `<div style='margin-top:12px;'><div style='display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px;'>${{tabBtns}}</div>${{tabPanes}}</div>`;
        }};

        async function init() {{
          const bin = Uint8Array.from(atob(SG_GZ_B64), c => c.charCodeAt(0));
          const ds = new DecompressionStream('gzip');
          const text = await new Response(new Blob([bin]).stream().pipeThrough(ds)).text();
          SG = JSON.parse(text);
          window.{uid}_upd();
        }}
        init().catch(err => {{
          document.getElementById('{uid}-out').innerText = 'Failed to load scene graphs: ' + err;
        }});
      }})();
    </script>
    """
    display(HTML(html))


def show_sql_sandbox() -> None:
    """Section 3.4: Pure HTML + Colab callback Live llm2query SQLite Sandbox over all 250 vases."""
    uid = "sql_" + uuid.uuid4().hex[:8]
    cb_name = f"vlab_{uid}_exec"
    presets = {
        q: build_pure_kg_v2_sql(SQL_PLANS["llm2query"][q])
        for q in ["q1", "q2", "q4", "q9", "q10"]
    }

    def _exec_sql(q: str, sql: str) -> str:
        t0 = time.perf_counter()
        rows = con.execute(sql.strip()).fetchall()
        ms = (time.perf_counter() - t0) * 1000
        rk = [(r[0], float(r[1] if r[1] is not None else 0.0)) for r in rows]
        items = [{"stem": st, "rank": i + 1, "score": sc} for i, (st, sc) in enumerate(rk[:10])]
        sub = f"Returned {len(rows)} vases in {ms:.1f} ms"
        if len(rows) == 250:
            m = eval_ranking_exact(rk, GOLD[q])
            sub += f" | AP={m['AP']:.3f} · MRR={m['MRR']:.3f} · Top5={m['Top 5']:.1%} · 1st Hit=#{m['1st Hit']:.1f}"
        return render_vase_grid_html(items, gold_set=GOLD[q], cols=5, title=f"Live llm2query Sandbox — Top 10 ({q.upper()})", subtitle=sub)

    has_cb = _register_cb(cb_name, lambda q, s: HTML(_exec_sql(q, s)))
    q_opts = "".join(f"<option value='{q}' {'selected' if q == 'q2' else ''}>{QUERIES[q]['title']}</option>" for q in ["q1", "q2", "q4", "q9", "q10"])
    precomputed_html = {q: _exec_sql(q, presets[q]) for q in ["q1", "q2", "q4", "q9", "q10"]}
    init_html = precomputed_html["q2"]

    cta = _widget_cta_header(
        "Play With llm2query! — Run or Edit Live Pure KG v2 SQLite CTEs",
        "Switch between the 5 PureGraphPlan presets to view precomputed Top-10 results immediately, or edit the SQL and click Run in a connected Colab runtime.",
    )
    html = f"""
    <div style='font-family:system-ui,sans-serif;background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;padding:14px;'>
      {cta}
      <div style='display:flex;gap:10px;align-items:center;margin-bottom:8px;'>
        <label style='font-size:13px;font-weight:600;'>Preset:
          <select id='{uid}-p' onchange="{uid}_load()" style='padding:6px 10px;border-radius:6px;border:1px solid #cbd5e1;'>{q_opts}</select>
        </label>
        <button onclick="{uid}_run()" style='padding:7px 16px;background:#16a34a;color:#fff;border:none;border-radius:8px;font-weight:600;cursor:pointer;'>Run SQL on All 250 Vases</button>
      </div>
      <textarea id='{uid}-sql' style='width:100%;height:150px;font-family:monospace;font-size:12px;padding:8px;border:1px solid #cbd5e1;border-radius:8px;box-sizing:border-box;'>{presets['q2']}</textarea>
      <div id='{uid}-out'>{init_html}</div>
    </div>
    <script>
      const {uid}_presets = {json.dumps(presets)};
      const {uid}_precomputed = {json.dumps(precomputed_html)};
      function {uid}_load() {{
        const q = document.getElementById('{uid}-p').value;
        document.getElementById('{uid}-sql').value = {uid}_presets[q];
        document.getElementById('{uid}-out').innerHTML = {uid}_precomputed[q] || '';
      }}
      async function {uid}_run() {{
        const q = document.getElementById('{uid}-p').value;
        const sql = document.getElementById('{uid}-sql').value;
        if ({'true' if has_cb else 'false'} && window.google && google.colab && google.colab.kernel) {{
          const res = await google.colab.kernel.invokeFunction('{cb_name}', [q, sql], {{}});
          document.getElementById('{uid}-out').innerHTML = res.data['text/html'];
        }} else if (sql.trim() === ({uid}_presets[q] || '').trim()) {{
          document.getElementById('{uid}-out').innerHTML = {uid}_precomputed[q] || '';
        }} else {{
          document.getElementById('{uid}-out').innerHTML =
            "<div style='padding:10px;border-radius:8px;background:#fef3c7;border:1px solid #f59e0b;color:#92400e;font-size:13px;'>"
            + "Custom SQL edits execute live in a connected Google Colab runtime. Switch presets above to browse precomputed Q1–Q5 results offline."
            + "</div>";
        }}
      }}
    </script>
    """
    display(HTML(html))


def compute_live_rrf(question: str, k: int = 30, use_kg: bool = True, use_dense: bool = True):
    """2-Way Reciprocal Rank Fusion between live llm2query and EmbeddingGemma 2."""
    branches = []
    if use_kg:
        kg_rk = LIVE_SQL_RANKINGS.get("llm2query", {}).get(question)
        if not kg_rk:
            kg_rk = METHODS["llm2query (standalone)"]["rankings"][question]
        branches.append(kg_rk)
    if use_dense:
        branches.append(METHODS["EmbeddingGemma 2"]["rankings"][question])

    scores = defaultdict(float)
    for ranking in branches:
        for rank, (stem, _) in enumerate(ranking, start=1):
            scores[stem] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _rrf_benchmark(question_keys, rank_question):
    rows = []
    average_precisions = []
    for number, question in enumerate(question_keys, start=1):
        metrics = eval_ranking_exact(rank_question(question), GOLD[question])
        title = QUERIES[question]["title"].removeprefix(f"Task {number} — ")
        average_precisions.append(metrics["AP"])
        rows.append({
            "Question": f"Q{number} · {title}",
            "Top 5": f"{metrics['Top 5']:.1%}",
            "1st Hit": round(metrics["1st Hit"], 1),
            "AP": round(metrics["AP"], 3),
        })
    return pd.DataFrame(rows), float(np.mean(average_precisions))


def show_live_rrf(question_keys) -> None:
    """Show the 2-Way RRF fused ranking's scores and controls for comparing branches."""
    question_keys = tuple(question_keys)
    results, live_map = _rrf_benchmark(question_keys, compute_live_rrf)
    reference = METHODS["llm2query + EmbeddingGemma 2 (RRF)"]["rankings"]
    reference_map = np.mean([eval_ranking_exact(reference[q], GOLD[q])["AP"] for q in question_keys])
    display(HTML(_df_to_styled_html(results)))
    print(f"Live 2-Way RRF mAP (k=30): {live_map:.3f} | Stored reference mAP: {reference_map:.3f}")
    show_rrf_tuner(compute_live_rrf, question_keys=question_keys)


def show_rrf_tuner(rrf_fn, *, question_keys=("q1", "q2", "q4", "q9", "q10")) -> None:
    """Let readers compare llm2query, EmbeddingGemma 2, and their 2-Way RRF fusion in Colab."""
    uid = "rrf_" + uuid.uuid4().hex[:8]
    cb_name = f"vlab_{uid}_tune"

    def _render_rrf(k: int, use_kg: bool, use_dense: bool) -> str:
        if not (use_kg or use_dense):
            return "<div style='color:#dc2626;font-weight:600;padding:8px;'>Enable at least one branch.</div>"
        results, mean_ap = _rrf_benchmark(question_keys, lambda q: rrf_fn(q, k, use_kg, use_dense))
        banner = (
            f"<div style='background:#eff6ff;border:1px solid #3b82f6;border-radius:10px;padding:10px 14px;margin:8px 0;color:#0f172a;'>"
            f"<b>Mean Average Precision across Q1–Q5: {mean_ap:.3f}</b> (k = {k})"
            f"</div>"
        )
        return banner + _df_to_styled_html(results)

    has_cb = _register_cb(cb_name, lambda k, b1, b2: HTML(_render_rrf(int(k), bool(b1), bool(b2))))
    init_html = _render_rrf(30, True, True)

    cta = _widget_cta_header(
        "Compare Structured Graph Retrieval vs. Dense Embeddings vs. 2-Way RRF",
        "Toggle either branch off or sweep k to observe how llm2query and EmbeddingGemma 2 complement each other.",
    )
    if not has_cb:
        cta = _widget_cta_header(
            "Compare Structured Graph Retrieval vs. Dense Embeddings vs. 2-Way RRF",
            "Run this cell in a connected Colab runtime to use the checkboxes and slider.",
        )
    html = f"""
    <div style='font-family:system-ui,sans-serif;background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;padding:14px;'>
      {cta}
      <div style='display:flex;gap:18px;flex-wrap:wrap;align-items:center;margin-bottom:8px;'>
        <label style='font-size:13px;font-weight:600;'>Rank weighting (k): <span id='{uid}-kv' style='color:#2563eb;'>30</span>
          <input id='{uid}-k' type='range' min='5' max='120' step='5' value='30' oninput="document.getElementById('{uid}-kv').textContent=this.value" onchange="{uid}_upd()" style='width:180px;vertical-align:middle;'/>
        </label>
        <label style='font-size:13px;'><input id='{uid}-b1' type='checkbox' checked onchange="{uid}_upd()"/> 1. llm2query (Pure KG v2)</label>
        <label style='font-size:13px;'><input id='{uid}-b2' type='checkbox' checked onchange="{uid}_upd()"/> 2. EmbeddingGemma 2 (Dense)</label>
      </div>
      <div id='{uid}-out'>{init_html}</div>
    </div>
    <script>
      async function {uid}_upd() {{
        if ({'true' if has_cb else 'false'} && window.google && google.colab && google.colab.kernel) {{
          const res = await google.colab.kernel.invokeFunction('{cb_name}', [
            parseInt(document.getElementById('{uid}-k').value, 10),
            document.getElementById('{uid}-b1').checked,
            document.getElementById('{uid}-b2').checked,
          ], {{}});
          document.getElementById('{uid}-out').innerHTML = res.data['text/html'];
        }}
      }}
    </script>
    """
    display(HTML(html))


def core_method_names() -> list[str]:
    names = [
        LIVE_CLIP_NAME,
        "CLIP (ViT-L/14)",
        "SigLIP 2 (SO400M)",
        "Qwen3-VL-Embed-8B",
        "EmbeddingGemma 2",
        "llm2query (standalone)",
        "llm2query + EmbeddingGemma 2 (RRF)",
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
        lat = float(METHODS[mname]["latency_s"])
        if "llm2query" in mname:
            fixed_s = 16.9
            exec_s = max(0.2, round(lat - fixed_s, 1))
            qtime_str = f"{fixed_s:.1f}s (fixed) + {exec_s:.1f}s"
        else:
            qtime_str = f"{lat:.1f}s"
        macro_rows.append({
            "Method": mname,
            "Family": METHODS[mname]["family"],
            "Query Time": qtime_str,
            "Latency (s)": lat,
            **{k: float(np.mean([qm[q][k] for q in qm])) for k in ["Top 1", "Top 5", "Top 10", "Top 20", "1st Hit", "Half", "ALL", "MRR"]},
            "mAP": float(np.mean([qm[q]["AP"] for q in qm])),
        })
    df_macro = pd.DataFrame(macro_rows)
    df_per_q = pd.DataFrame(per_q_rows)
    df_display = df_macro.drop(columns=["Latency (s)"])
    display(
        df_display.style.format({
            "Top 1": "{:.1%}", "Top 5": "{:.1%}", "Top 10": "{:.1%}",
            "Top 20": "{:.1%}", "1st Hit": "{:.1f}", "Half": "{:.1f}", "ALL": "{:.1f}", "MRR": "{:.3f}", "mAP": "{:.3f}",
        }).highlight_max(subset=["Top 1", "Top 5", "Top 10", "MRR", "mAP"], color="#dcfce7")
    )
    fig1 = px.scatter(
        df_macro, x="Latency (s)", y="mAP", color="Family", size="Top 5", text="Method",
        hover_data=["Query Time", "MRR", "Top 1", "Top 5", "Top 10", "Half"],
        title="Speed vs. Accuracy Frontier (All 250 Vases, Q1–Q5; llm2query = 16.9s fixed LLM compile + 0.2s SQL)", height=430,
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
    """Ch. 7: 100% client-side HTML+JS Side-by-Side Full-250 Visual Arena (works in Colab, pre-run Colab & local JupyterLab)."""
    uid = "ar_" + uuid.uuid4().hex[:8]
    core = core_method_names()
    qs = ["q1", "q2", "q4", "q9", "q10"]

    stems: set[str] = set()
    arena_data: dict[str, dict[str, dict]] = {}
    gold_map: dict[str, list[str]] = {q: sorted(GOLD[q]) for q in qs}
    for mname in core:
        arena_data[mname] = {}
        for q in qs:
            rk = METHODS[mname]["rankings"][q]
            gold = GOLD[q]
            ev = eval_ranking_exact(rk, gold)
            top20 = [[st, round(float(sc), 4)] for st, sc in rk[:20]]
            g_ranks = [[i + 1, st, round(float(sc), 4)] for i, (st, sc) in enumerate(rk) if st in gold]
            for st, _ in top20:
                stems.add(st)
            for _, st, _ in g_ranks:
                stems.add(st)
            arena_data[mname][q] = {
                "top20": top20,
                "gold": g_ranks,
                "sub": f"AP={ev['AP']:.3f} | MRR={ev['MRR']:.3f} | Top5={ev['Top 5']:.1%} | 1st Hit=#{ev['1st Hit']:.1f} | Half=#{ev['Half']:.1f} | ALL=#{ev['ALL']:.1f}",
            }

    thumbs: dict[str, str] = {}
    for st in sorted(stems):
        key = (st, 140)
        if key not in _B64_CACHE:
            im = Image.open(IMG_DIR / f"{st}.jpg").convert("RGB")
            im.thumbnail((140, 140), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=72)
            _B64_CACHE[key] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        thumbs[st] = _B64_CACHE[key]

    def _render_static_init(q: str, ma: str, mb: str) -> str:
        gold = GOLD[q]
        parts = []
        for tag, mname in [("Method A", ma), ("Method B", mb)]:
            rk = METHODS[mname]["rankings"][q]
            m = eval_ranking_exact(rk, gold)
            items = [{"stem": st, "rank": i + 1, "score": sc} for i, (st, sc) in enumerate(rk[:10])]
            parts.append(
                render_vase_grid_html(
                    items, gold_set=gold, cols=5,
                    title=f"{tag}: {mname} — Top 10 of 250",
                    subtitle=f"AP={m['AP']:.3f} | MRR={m['MRR']:.3f} | Top5={m['Top 5']:.1%} | 1st Hit=#{m['1st Hit']:.1f} | Half=#{m['Half']:.1f} | ALL=#{m['ALL']:.1f}",
                )
            )
        return "".join(parts)

    q_opts = "".join(f"<option value='{q}' {'selected' if q == 'q2' else ''}>{QUERIES[q]['title']}</option>" for q in qs)
    a_opts = "".join(f"<option value='{m}' {'selected' if m == 'EmbeddingGemma 2' else ''}>{m}</option>" for m in core)
    b_opts = "".join(f"<option value='{m}' {'selected' if m == 'llm2query + EmbeddingGemma 2 (RRF)' else ''}>{m}</option>" for m in core)
    init_html = _render_static_init("q2", "EmbeddingGemma 2", "llm2query + EmbeddingGemma 2 (RRF)")

    payload_json = json.dumps({"data": arena_data, "gold": gold_map, "thumbs": thumbs}, separators=(",", ":"))
    cta = _widget_cta_header(
        "Head-to-Head Visual Arena! — Pit Any Two Search Methods Against Each Other",
        "Pick a question, choose Method A vs. Method B, and switch between Top 10, Top 20, or All Gold Ranks to compare results side by side.",
    )
    html = f"""
    <div style='font-family:system-ui,sans-serif;background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;padding:14px;'>
      {cta}
      <div style='display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:10px;'>
        <label style='font-size:13px;font-weight:600;color:#0f172a;'>Question: <select id='{uid}-q' onchange="{uid}_upd()" style='padding:6px 8px;border-radius:6px;border:1px solid #cbd5e1;'>{q_opts}</select></label>
        <label style='font-size:13px;font-weight:600;color:#0f172a;'>View: <select id='{uid}-v' onchange="{uid}_upd()" style='padding:6px 8px;border-radius:6px;border:1px solid #cbd5e1;'>
          <option value='Top 10' selected>Top 10</option><option value='Top 20'>Top 20</option><option value='All Gold Ranks'>All Gold Ranks</option>
        </select></label>
        <label style='font-size:13px;font-weight:600;color:#0f172a;'>Method A: <select id='{uid}-a' onchange="{uid}_upd()" style='padding:6px 8px;border-radius:6px;border:1px solid #cbd5e1;'>{a_opts}</select></label>
        <label style='font-size:13px;font-weight:600;color:#0f172a;'>Method B: <select id='{uid}-b' onchange="{uid}_upd()" style='padding:6px 8px;border-radius:6px;border:1px solid #cbd5e1;'>{b_opts}</select></label>
      </div>
      <div id='{uid}-out'>{init_html}</div>
    </div>
    <script>
      (function() {{
        const PAYLOAD = {payload_json};
        function shortName(st) {{
          const parts = st.split('__');
          return parts[parts.length - 1];
        }}
        function renderGrid(items, goldSet, title, subtitle) {{
          const cards = items.map(it => {{
            const isHit = goldSet.has(it.stem);
            const border = isHit ? '#16a34a' : '#dc2626';
            const bg = isHit ? '#f0fdf4' : '#fef2f2';
            const icon = isHit ? ' ✅' : ' ❌';
            const uri = PAYLOAD.thumbs[it.stem] || '';
            const note = it.note ? `<div style='font-size:11px;color:#334155;margin-top:2px;'>${{it.note}}</div>` : '';
            return `<div style='border:2px solid ${{border}};background:${{bg}};border-radius:10px;padding:6px;display:flex;flex-direction:column;'>`
              + `<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;font-size:12px;'>`
              + `<span style='font-weight:700;color:${{border}};'>#${{it.rank}}${{icon}}</span>`
              + `<span style='color:#475569;font-size:11px;'>score: ${{Number(it.score).toFixed(3)}}</span></div>`
              + `<div style='height:140px;display:flex;align-items:center;justify-content:center;background:#0f172a;border-radius:6px;overflow:hidden;'>`
              + `<img src='${{uri}}' style='max-height:140px;max-width:100%;object-fit:contain;'/></div>`
              + `<div style='font-size:11px;font-weight:600;margin-top:5px;word-break:break-all;color:#0f172a;'>${{shortName(it.stem)}}</div>`
              + `${{note}}</div>`;
          }}).join('');
          return `<div style='font-family:system-ui,sans-serif;'>`
            + `<h4 style='margin:10px 0 4px 0;color:#0f172a;'>${{title}}</h4>`
            + `<div style='color:#475569;font-size:13px;margin-bottom:8px;'>${{subtitle}}</div>`
            + `<div style='display:grid;grid-template-columns:repeat(5, minmax(0, 1fr));gap:10px;'>${{cards}}</div></div>`;
        }}
        window.{uid}_upd = function() {{
          const q = document.getElementById('{uid}-q').value;
          const ma = document.getElementById('{uid}-a').value;
          const mb = document.getElementById('{uid}-b').value;
          const mode = document.getElementById('{uid}-v').value;
          const goldSet = new Set(PAYLOAD.gold[q] || []);
          const parts = [['Method A', ma], ['Method B', mb]].map(([tag, mname]) => {{
            const entry = (PAYLOAD.data[mname] || {{}})[q];
            if (!entry) return '';
            let items, ttl;
            if (mode === 'All Gold Ranks') {{
              items = entry.gold.map(([rank, stem, score]) => ({{rank, stem, score, note: 'Gold Positive'}}));
              ttl = `${{tag}}: ${{mname}} — Exact Ranks of ALL ${{goldSet.size}} Gold Positives`;
            }} else {{
              const K = mode === 'Top 10' ? 10 : 20;
              items = entry.top20.slice(0, K).map(([stem, score], i) => ({{rank: i + 1, stem, score}}));
              ttl = `${{tag}}: ${{mname}} — ${{mode}} of 250`;
            }}
            return renderGrid(items, goldSet, ttl, entry.sub);
          }});
          document.getElementById('{uid}-out').innerHTML = parts.join('');
        }};
      }})();
    </script>
    """
    display(HTML(html))
