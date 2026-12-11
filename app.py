import os
import heapq
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from folium.plugins import AntPath, Fullscreen, MiniMap
from streamlit_folium import st_folium

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ==============================================================================
# KONFIGURASI HALAMAN & TEMA SAAS GREEN DASHBOARD
# ==============================================================================
st.set_page_config(
    page_title="PETA TELUK — Dashboard Hybrid AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.edgecolor"] = "#d1e3dc"
plt.rcParams["axes.linewidth"] = 0.8

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

        :root {
            --canvas-bg: #e9f2ee;
            --sidebar-bg: #15352e;
            --sidebar-hover: #1e4940;
            --surface: #ffffff;
            --border-soft: #d6e6df;
            --text-dark: #102a24;
            --text-muted: #5b756d;
            --green-primary: #1b6b54;
            --green-bright: #229975;
            --green-soft: #e2f5ee;
            --mint-pill: #e9f5f0;
            --danger: #d9485f;
            --danger-soft: #fdecef;
            --amber: #d97706;
            --amber-soft: #fef3c7;
        }

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--text-dark);
        }

        /* Kanvas utama bernuansa hijau sage lembut seperti referensi */
        .stApp {
            background-color: var(--canvas-bg);
        }

        .block-container {
            padding-top: 1.25rem !important;
            padding-bottom: 2.2rem !important;
            max-width: 1440px;
        }
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header[data-testid="stHeader"] {
            background: transparent;
        }

        /* ================= SIDEBAR GELAP HIJAU (REFERENSI) ================= */
        section[data-testid="stSidebar"] {
            background-color: var(--sidebar-bg) !important;
            border-right: none;
            box-shadow: 4px 0 24px rgba(16, 42, 36, 0.12);
        }
        section[data-testid="stSidebar"] * {
            color: #d7ece5;
        }
        section[data-testid="stSidebar"] .stSelectbox label,
        section[data-testid="stSidebar"] .stSlider label,
        section[data-testid="stSidebar"] .stToggle label {
            color: #b7d7cc !important;
            font-size: 0.8rem !important;
        }
        section[data-testid="stSidebar"] [data-testid="stSelectbox"] > div,
        section[data-testid="stSidebar"] [data-testid="stSelectbox"] > div *,
        section[data-testid="stSidebar"] .stSelectbox > div,
        section[data-testid="stSidebar"] .stSelectbox > div *,
        section[data-testid="stSidebar"] [data-baseweb="select"] * {
            color: #102a24 !important;
            -webkit-text-fill-color: #102a24 !important;
            fill: #102a24 !important;
            font-weight: 600 !important;
        }

        /* Profil Pengguna di Atas Sidebar */
        .sb-profile {
            text-align: center;
            padding: 0.8rem 0.5rem 1.2rem 0.5rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
            margin-bottom: 1.1rem;
        }
        .sb-avatar {
            width: 66px;
            height: 66px;
            border-radius: 50%;
            margin: 0 auto 0.65rem auto;
            background: linear-gradient(135deg, #34d399 0%, #0f766e 100%);
            border: 3px solid rgba(255, 255, 255, 0.85);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.45rem;
            font-weight: 800;
            color: #ffffff !important;
            box-shadow: 0 6px 16px rgba(0, 0, 0, 0.22);
        }
        .sb-name {
            font-size: 0.96rem;
            font-weight: 700;
            color: #ffffff !important;
            margin: 0;
        }
        .sb-sub {
            font-size: 0.72rem;
            color: #9bc4b7 !important;
            margin-top: 0.15rem;
        }

        /* Navigasi Radio di Sidebar agar Menyerupai Menu Pill Referensi */
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 6px;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            background: transparent;
            border-radius: 12px;
            padding: 0.55rem 0.85rem !important;
            margin: 0 !important;
            transition: all 0.18s ease;
            border: 1px solid transparent;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background: var(--sidebar-hover);
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background: var(--mint-pill) !important;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.14);
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
            color: #12332c !important;
            font-weight: 800 !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
            font-size: 0.86rem !important;
            font-weight: 600 !important;
            color: #cfe6de !important;
        }
        /* Sembunyikan lingkaran radio bawaan agar bersih seperti menu aplikasi */
        section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
            display: none !important;
        }

        .sb-divider-label {
            font-size: 0.68rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #7ea89a !important;
            margin: 1.1rem 0 0.45rem 0.25rem;
        }

        /* Expander di Sidebar */
        section[data-testid="stSidebar"] details {
            background: #1b4239 !important;
            border: 1px solid #2b5c50 !important;
            border-radius: 12px !important;
            padding: 0.2rem 0.4rem;
        }
        section[data-testid="stSidebar"] details summary,
        section[data-testid="stSidebar"] details summary *,
        section[data-testid="stSidebar"] [data-testid="stExpander"] summary,
        section[data-testid="stSidebar"] [data-testid="stExpander"] summary * {
            color: #102a24 !important;
            -webkit-text-fill-color: #102a24 !important;
            fill: #102a24 !important;
            font-size: 0.82rem !important;
            font-weight: 700 !important;
        }

        /* ================= TOP BAR PUTIH BERSIH (REFERENSI) ================= */
        .topbar {
            background: var(--surface);
            border-radius: 16px;
            padding: 0.95rem 1.45rem;
            margin-bottom: 1.15rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.8rem;
            box-shadow: 0 2px 12px rgba(16, 42, 36, 0.04);
            border: 1px solid var(--border-soft);
        }
        .topbar-welcome {
            font-size: 1.32rem;
            font-weight: 800;
            color: var(--text-dark);
            letter-spacing: -0.02em;
            margin: 0;
        }
        .topbar-sub {
            font-size: 0.8rem;
            color: var(--text-muted);
            margin: 0.1rem 0 0 0;
        }
        .topbar-right {
            display: flex;
            align-items: center;
            gap: 0.6rem;
            flex-wrap: wrap;
        }
        .topbar-pill {
            background: #f2f8f5;
            border: 1px solid var(--border-soft);
            border-radius: 999px;
            padding: 0.35rem 0.9rem;
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--green-primary);
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }
        .live-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #10b981;
            box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.2);
        }

        /* ================= OVERVIEW CARD CONTAINER (REFERENSI) ================= */
        .overview-wrap {
            background: var(--surface);
            border-radius: 18px;
            padding: 1.15rem 1.35rem 1.3rem 1.35rem;
            margin-bottom: 1.15rem;
            border: 1px solid var(--border-soft);
            box-shadow: 0 2px 12px rgba(16, 42, 36, 0.04);
        }
        .overview-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: var(--text-dark);
            margin: 0 0 0.9rem 0;
        }
        .kpi-row {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 0.95rem;
        }
        .kpi-item {
            display: flex;
            align-items: center;
            gap: 0.9rem;
            background: #fafdfc;
            border: 1.5px solid #dbece4;
            border-radius: 14px;
            padding: 0.95rem 1.05rem;
            transition: all 0.18s ease;
        }
        .kpi-item:hover {
            transform: translateY(-2px);
            border-color: var(--green-bright);
            box-shadow: 0 8px 18px -6px rgba(27, 107, 84, 0.12);
        }
        .kpi-item.warn {
            border-color: #f3d4d9;
            background: #fffafb;
        }
        .kpi-item.amber {
            border-color: #f4dfba;
            background: #fffdf7;
        }
        .kpi-icon-box {
            width: 44px;
            height: 44px;
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.2rem;
            flex-shrink: 0;
        }
        .ic-green { background: #dff5eb; color: #157357; }
        .ic-red   { background: #fde8ec; color: #c8334d; }
        .ic-teal  { background: #dcf3f1; color: #0f766e; }
        .ic-amber { background: #fef3c7; color: #b45309; }
        .kpi-num {
            font-size: 1.48rem;
            font-weight: 800;
            color: var(--text-dark);
            line-height: 1.1;
            font-variant-numeric: tabular-nums;
        }
        .kpi-lbl {
            font-size: 0.76rem;
            font-weight: 600;
            color: var(--text-muted);
            margin-top: 0.18rem;
        }

        /* ================= BENTO WHITE CARD ================= */
        .bento-card {
            background: var(--surface);
            border-radius: 18px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
            border: 1px solid var(--border-soft);
            box-shadow: 0 2px 12px rgba(16, 42, 36, 0.04);
        }
        .bento-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: var(--text-dark);
            margin: 0 0 0.25rem 0;
        }
        .bento-sub {
            font-size: 0.78rem;
            color: var(--text-muted);
            margin: 0 0 0.85rem 0;
        }

        /* Legend Bar */
        .legend-bar {
            display: flex;
            flex-wrap: wrap;
            gap: 1.15rem;
            align-items: center;
            background: #f5faf7;
            border: 1px solid var(--border-soft);
            border-radius: 10px;
            padding: 0.5rem 0.95rem;
            margin-bottom: 0.75rem;
            font-size: 0.8rem;
            color: var(--text-dark);
            font-weight: 600;
        }
        .dot {
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 50%;
            margin-right: 6px;
        }

        /* Prediction Cards (Tab 3) */
        .pred-card {
            background: var(--surface);
            border: 1.5px solid var(--border-soft);
            border-radius: 16px;
            padding: 1.15rem 1.3rem;
        }
        .pred-card.danger {
            border-color: #f3c4cc;
            background: linear-gradient(180deg, #fff5f7 0%, #ffffff 45%);
        }
        .pred-card.safe {
            border-color: #bfe8d7;
            background: linear-gradient(180deg, #effbf5 0%, #ffffff 45%);
        }
        .pred-model-name {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
            margin-bottom: 0.3rem;
        }
        .pred-status {
            font-size: 1.18rem;
            font-weight: 800;
            margin-bottom: 0.55rem;
        }
        .pred-status.danger { color: #be123c; }
        .pred-status.safe { color: #146c52; }
        .prob-bar-bg {
            width: 100%;
            height: 8px;
            background: #e5efea;
            border-radius: 999px;
            overflow: hidden;
            margin: 0.4rem 0 0.35rem 0;
        }
        .prob-bar-fill {
            height: 100%;
            border-radius: 999px;
        }
        .pred-meta {
            display: flex;
            justify-content: space-between;
            font-size: 0.8rem;
            color: var(--text-muted);
            font-family: 'JetBrains Mono', monospace;
        }

        /* Route Flow Pills */
        .route-pill {
            display: inline-block;
            padding: 0.28rem 0.68rem;
            border-radius: 8px;
            font-size: 0.77rem;
            font-weight: 700;
            font-family: 'JetBrains Mono', monospace;
            margin: 0.2rem 0.12rem;
        }
        .pill-start { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
        .pill-node  { background: #ffe4e6; color: #9f1239; border: 1px solid #fda4af; }
        .pill-new   { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
        .pill-goal  { background: #dff2ec; color: #134e4a; border: 1px solid #79c7b1; }
        .pill-arrow { color: #8aa89e; font-weight: 700; margin: 0 0.1rem; }

        /* Governance Cards */
        .gov-badge {
            display: inline-block;
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            padding: 0.22rem 0.65rem;
            border-radius: 8px;
            margin-bottom: 0.55rem;
        }
        .sdg-tag {
            display: inline-block;
            background: #15352e;
            color: #ffffff;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.2rem 0.6rem;
            border-radius: 6px;
            margin-right: 0.35rem;
        }

        /* Primary Button */
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #15352e 0%, #1b6b54 100%);
            color: #ffffff;
            border: none;
            border-radius: 10px;
            font-weight: 700;
            padding: 0.55rem 1.2rem;
            box-shadow: 0 4px 12px rgba(21, 53, 46, 0.22);
        }
        .stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #1d4a40 0%, #228266 100%);
        }

        @media (max-width: 960px) {
            .kpi-row { grid-template-columns: repeat(2, 1fr); }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# INISIALISASI SESSION STATE (INTEGRASI INPUT BARU ML -> GRAF A*)
# ==============================================================================
if "custom_nodes" not in st.session_state:
    st.session_state["custom_nodes"] = []
if "last_prediction" not in st.session_state:
    st.session_state["last_prediction"] = None
if "picked_lat" not in st.session_state:
    st.session_state["picked_lat"] = -3.988500
if "picked_lon" not in st.session_state:
    st.session_state["picked_lon"] = 122.518000
if "last_kec_focus" not in st.session_state:
    st.session_state["last_kec_focus"] = "Semua Wilayah (Kendari)"
if "just_added_msg" not in st.session_state:
    st.session_state["just_added_msg"] = None


# ==============================================================================
# FUNGSI BANTU: LOAD DATA, HAVERSINE, & PIN PETA
# ==============================================================================
def read_csv_flexible(candidate_names):
    for name in candidate_names:
        if os.path.exists(name):
            return pd.read_csv(name)
    raise FileNotFoundError(f"Tidak menemukan file CSV: {candidate_names}")


@st.cache_data
def load_data():
    df_sampah = read_csv_flexible(["titik_sampah.csv", "Data TA AI - Titik Sampah.csv"])
    df_tps = read_csv_flexible(["tps_resmi.csv", "Data TA AI - Tps Resmi.csv"])
    df_rute = read_csv_flexible(["titik_rute.csv", "Data TA AI - Titik Rute.csv"])

    for df in (df_sampah, df_tps, df_rute):
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].astype(str).str.strip()

    if "jenis_lahan" in df_sampah.columns:
        df_sampah["jenis_lahan"] = df_sampah["jenis_lahan"].str.title()

    df_rute.loc[df_rute["node_id"].str.upper() == "START", "kategori"] = "Start"
    df_rute.loc[df_rute["node_id"].str.upper() == "GOAL", "kategori"] = "Goal"
    df_rute["kecamatan"] = df_rute["nama_titik"].str.extract(r"\(([^)]+)\)").fillna("-")

    return df_sampah, df_tps, df_rute


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


def hitung_jarak_tps_terdekat_m(lat, lon, df_tps):
    dists_m = [
        (haversine_km(lat, lon, float(r["latitude"]), float(r["longitude"])) * 1000.0, r["id_tps"], r["kecamatan"])
        for _, r in df_tps.iterrows()
    ]
    dists_m.sort(key=lambda x: x[0])
    return dists_m[0]


def make_badge_icon(label_text, bg_color, border_color="#ffffff", size=28):
    return folium.DivIcon(
        icon_size=(size, size),
        icon_anchor=(size // 2, size // 2),
        html=(
            f'<div style="'
            f'background:{bg_color};color:#ffffff;width:{size}px;height:{size}px;'
            f'border-radius:50%;display:flex;align-items:center;justify-content:center;'
            f'font-weight:800;font-size:11px;border:2.5px solid {border_color};'
            f'box-shadow:0 3px 10px rgba(16,42,36,0.32);font-family:Plus Jakarta Sans,sans-serif;">'
            f'{label_text}</div>'
        ),
    )


def create_map(center, zoom, tile_url, tile_attr):
    if tile_attr:
        return folium.Map(location=center, zoom_start=zoom, tiles=tile_url, attr=tile_attr)
    return folium.Map(location=center, zoom_start=zoom, tiles=tile_url)


# ==============================================================================
# MODUL MACHINE LEARNING (RANDOM FOREST VS. MLP)
# ==============================================================================
CAT_FEATURES = [
    "jenis_lahan",
    "lebar_jalan",
    "dekat_pemukiman",
    "papan_larangan",
    "penerangan",
    "akses_truk",
]
NUM_FEATURES = ["jarak_tps_m"]
ALL_FEATURES = CAT_FEATURES + NUM_FEATURES


@st.cache_resource
def train_and_evaluate_ml(df_sampah, n_estimators=100, mlp_hidden=(32, 16), test_size=0.2):
    X = df_sampah[ALL_FEATURES]
    y = df_sampah["label"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
            ("num", StandardScaler(), NUM_FEATURES),
        ]
    )

    models = {
        "Random Forest": Pipeline([
            ("prep", preprocessor),
            ("clf", RandomForestClassifier(n_estimators=n_estimators, random_state=42)),
        ]),
        "Multi-Layer Perceptron (MLP)": Pipeline([
            ("prep", preprocessor),
            ("clf", MLPClassifier(hidden_layer_sizes=mlp_hidden, alpha=1.0, max_iter=1000, random_state=42)),
        ]),
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42
    )
    split_rows = []
    cm_split = {}

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision", "recall", "f1"]
    cv_rows = []
    cm_cv = {}

    fitted_models = {}

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        y_pred_test = pipe.predict(X_test)
        split_rows.append({
            "Model": name,
            "Data Latih": len(X_train),
            "Data Uji": len(X_test),
            "Accuracy (%)": round(accuracy_score(y_test, y_pred_test) * 100, 2),
            "Precision (%)": round(precision_score(y_test, y_pred_test, zero_division=0) * 100, 2),
            "Recall (%)": round(recall_score(y_test, y_pred_test, zero_division=0) * 100, 2),
            "F1-Score (%)": round(f1_score(y_test, y_pred_test, zero_division=0) * 100, 2),
        })
        cm_split[name] = confusion_matrix(y_test, y_pred_test)

        cv_res = cross_validate(pipe, X, y, cv=cv, scoring=scoring)
        y_pred_cv = cross_val_predict(pipe, X, y, cv=cv)
        cv_rows.append({
            "Model": name,
            "Accuracy (%)": round(cv_res["test_accuracy"].mean() * 100, 2),
            "Precision (%)": round(cv_res["test_precision"].mean() * 100, 2),
            "Recall (%)": round(cv_res["test_recall"].mean() * 100, 2),
            "F1-Score (%)": round(cv_res["test_f1"].mean() * 100, 2),
        })
        cm_cv[name] = confusion_matrix(y, y_pred_cv)

        pipe.fit(X, y)
        fitted_models[name] = pipe

    return (
        pd.DataFrame(split_rows),
        cm_split,
        pd.DataFrame(cv_rows),
        cm_cv,
        fitted_models,
    )


# ==============================================================================
# MODUL ALGORITMA PENCARIAN (ALGORITMA A*)
# ==============================================================================
def build_graph(df_nodes, k_neighbors=6):
    coords = {
        row["node_id"]: (float(row["latitude"]), float(row["longitude"]))
        for _, row in df_nodes.iterrows()
    }
    node_ids = list(coords.keys())
    graph = {nid: {} for nid in node_ids}

    for u in node_ids:
        dists = []
        for v in node_ids:
            if u != v:
                dists.append((haversine_km(*coords[u], *coords[v]), v))
        dists.sort(key=lambda x: x[0])
        for d, v in dists[: min(k_neighbors, len(dists))]:
            graph[u][v] = d
            graph[v][u] = d

    return graph, coords


def astar_search(graph, start_id, goal_id, coords):
    open_set = []
    h_start = haversine_km(*coords[start_id], *coords[goal_id])
    heapq.heappush(open_set, (h_start, 0.0, start_id))

    came_from = {}
    g_score = {nid: float("inf") for nid in graph}
    g_score[start_id] = 0.0
    visited = set()

    while open_set:
        _, _, current = heapq.heappop(open_set)
        if current in visited:
            continue
        visited.add(current)

        if current == goal_id:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path, g_score[goal_id]

        for neighbor, weight in graph[current].items():
            tentative_g = g_score[current] + weight
            if tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                h_val = haversine_km(*coords[neighbor], *coords[goal_id])
                heapq.heappush(open_set, (tentative_g + h_val, tentative_g, neighbor))

    return None, float("inf")


def hitung_rute_astar(df_rute_all, target_ids, k_neighbors=6):
    sub_ids = ["START"] + target_ids + ["GOAL"]
    df_sub = df_rute_all[df_rute_all["node_id"].isin(sub_ids)].copy()
    graph, coords = build_graph(df_sub, k_neighbors=min(k_neighbors, len(df_sub) - 1))

    remaining = set(target_ids)
    curr = "START"
    urutan_target = ["START"]
    while remaining:
        next_node = min(remaining, key=lambda nid: haversine_km(*coords[curr], *coords[nid]))
        urutan_target.append(next_node)
        remaining.remove(next_node)
        curr = next_node
    urutan_target.append("GOAL")

    full_path = ["START"]
    detail_segmen = []
    total_jarak_km = 0.0
    nama_map = dict(zip(df_rute_all["node_id"], df_rute_all["nama_titik"]))

    for i in range(len(urutan_target) - 1):
        asal = urutan_target[i]
        tujuan = urutan_target[i + 1]
        seg_path, seg_dist = astar_search(graph, asal, tujuan, coords)

        if seg_path is None:
            seg_path = [asal, tujuan]
            seg_dist = haversine_km(*coords[asal], *coords[tujuan])

        h_ke_goal = haversine_km(*coords[tujuan], *coords["GOAL"])
        total_jarak_km += seg_dist
        full_path.extend(seg_path[1:])

        detail_segmen.append({
            "Tahap": i + 1,
            "Dari": f"{asal} — {nama_map.get(asal, asal)}",
            "Menuju": f"{tujuan} — {nama_map.get(tujuan, tujuan)}",
            "Jalur Graf A*": " → ".join(seg_path),
            "Jarak Segmen (km)": round(seg_dist, 3),
            "g(n) Akumulasi (km)": round(total_jarak_km, 3),
            "h(n) ke TPA (km)": round(h_ke_goal, 3),
            "f(n) = g + h (km)": round(total_jarak_km + h_ke_goal, 3),
        })

    return full_path, urutan_target, pd.DataFrame(detail_segmen), total_jarak_km, coords


# ==============================================================================
# MUAT DATA
# ==============================================================================
try:
    df_sampah, df_tps, df_rute_base = load_data()
except FileNotFoundError as e:
    st.error(f"Gagal memuat file CSV: {e}")
    st.stop()


# ==============================================================================
# SIDEBAR GELAP HIJAU: PROFIL + MENU NAVIGASI + PENGATURAN
# ==============================================================================
with st.sidebar:
    st.markdown(
        """
        <div class="sb-profile">
            <div class="sb-avatar">AA</div>
            <div class="sb-name">Annisa Alimmunirah</div>
            <div class="sb-sub">NIM E1E125034 • UHO</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    menu_pilihan = st.radio(
        "Navigasi Utama",
        options=[
            "Dashboard & Peta",
            "Evaluasi ML (RF vs MLP)",
            "Simulasi ML → A*",
            "Optimasi Rute A*",
            "Etika & SDGs",
        ],
        index=0,
        label_visibility="collapsed",
    )

    st.markdown('<div class="sb-divider-label">Tampilan Peta</div>', unsafe_allow_html=True)
    gaya_peta = st.selectbox(
        "Gaya Basemap",
        options=[
            "Google Maps (Jalan)",
            "Google Satelit (Hybrid)",
            "Minimalis Terang (Esri Gray)",
            "OpenStreetMap (Standar)",
            "Esri World Street",
        ],
        index=0,
        label_visibility="collapsed",
    )
    tile_map = {
        "Google Maps (Jalan)": ("https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}", "Google Maps"),
        "Google Satelit (Hybrid)": ("https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}", "Google Satellite"),
        "Minimalis Terang (Esri Gray)": (
            "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            "Esri",
        ),
        "OpenStreetMap (Standar)": ("OpenStreetMap", None),
        "Esri World Street": (
            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
            "Esri",
        ),
    }
    selected_tile, selected_attr = tile_map[gaya_peta]

    tampil_animasi = st.toggle("Animasi Jalur Rute", value=True)
    tampil_minimap = st.toggle("Tampilkan Mini-Map", value=False)

    st.markdown('<div class="sb-divider-label">Pengaturan</div>', unsafe_allow_html=True)
    with st.expander("Parameter", expanded=False):
        n_trees = st.slider("RF: n_estimators", 50, 300, 100, step=50)
        mlp_arch_label = st.selectbox("MLP: Hidden Layers", ["(32, 16)", "(64, 32)", "(16, 8)"], index=0)
        mlp_hidden_map = {"(32, 16)": (32, 16), "(64, 32)": (64, 32), "(16, 8)": (16, 8)}
        mlp_hidden = mlp_hidden_map[mlp_arch_label]
        test_ratio = st.slider("Rasio Data Uji", 0.15, 0.35, 0.20, step=0.05)
        kecepatan_truk = st.slider("Kecepatan Truk (km/jam)", 15, 50, 30, step=5)
        k_neighbors = st.slider("Konektivitas Graf (k)", 3, 10, 6, step=1)

    if len(st.session_state["custom_nodes"]) > 0:
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        st.warning(f"Simpul Baru Aktif: {len(st.session_state['custom_nodes'])} titik")
        if st.button("Reset Titik Baru", use_container_width=True):
            st.session_state["custom_nodes"] = []
            st.session_state["just_added_msg"] = None
            st.rerun()


# Jalankan pelatihan ML & gabungkan simpul rute
df_split_eval, cm_split, df_cv_eval, cm_cv, fitted_models = train_and_evaluate_ml(
    df_sampah, n_estimators=n_trees, mlp_hidden=mlp_hidden, test_size=test_ratio
)

if len(st.session_state["custom_nodes"]) > 0:
    df_custom = pd.DataFrame(st.session_state["custom_nodes"])
    df_rute_all = pd.concat([df_rute_base, df_custom], ignore_index=True)
else:
    df_rute_all = df_rute_base.copy()


# ==============================================================================
# TOP BAR PUTIH BERSIH 
# ==============================================================================
st.markdown(
    f"""
    <div class="topbar">
        <div>
            <div class="topbar-welcome">PETA TELUK — {menu_pilihan}</div>
            <div class="topbar-sub">Pemetaan Titik Sampah Liar (Random Forest vs. MLP) & Optimasi Rute Armada DLHK (Algoritma A*)</div>
        </div>
        <div class="topbar-right">
            <span class="topbar-pill"><span class="live-dot"></span>Hybrid AI Active</span>
            <span class="topbar-pill" style="background:#ffffff;color:#102a24;">11 Kecamatan • {len(df_sampah)} Titik</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# HALAMAN 1: DASHBOARD & PETA (LAYOUT BENTO SEPERTI REFERENSI)
# ==============================================================================
if menu_pilihan == "Dashboard & Peta":
    with st.container():
        c_f1, c_f2, c_f3, c_f4 = st.columns([2.3, 1.1, 0.95, 0.95])
        with c_f1:
            kec_list = sorted(df_sampah["kecamatan"].unique())
            pilih_kec = st.multiselect("Filter Kecamatan:", options=kec_list, default=kec_list)
        with c_f2:
            pilih_sumber = st.selectbox("Sumber Data:", ["Semua", "Lapangan", "Digital"])
        with c_f3:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            tampil_bersih = st.checkbox("Area Bersih (0)", value=True)
        with c_f4:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            tampil_tps = st.checkbox("22 TPS Resmi", value=True)

    df_view = df_sampah[df_sampah["kecamatan"].isin(pilih_kec)].copy()
    if pilih_sumber != "Semua":
        df_view = df_view[df_view["sumber_data"] == pilih_sumber]
    if not tampil_bersih:
        df_view = df_view[df_view["label"] == 1]

    df_tps_view = df_tps[df_tps["kecamatan"].isin(pilih_kec)] if tampil_tps else df_tps.iloc[0:0]
    jml_liar = int((df_view["label"] == 1).sum())
    jml_bersih = int((df_view["label"] == 0).sum())

    # Overview Card Box (4 KPI dengan icon box ala referensi)
    st.markdown(
        f"""
        <div class="overview-wrap">
            <div class="overview-title">Over View — Ringkasan Spasial Kota Kendari</div>
            <div class="kpi-row">
                <div class="kpi-item">
                    <div class="kpi-icon-box ic-green">📍</div>
                    <div>
                        <div class="kpi-num">{len(df_view)}</div>
                        <div class="kpi-lbl">Total Observasi ({len(pilih_kec)} Kec.)</div>
                    </div>
                </div>
                <div class="kpi-item warn">
                    <div class="kpi-icon-box ic-red">⚠️</div>
                    <div>
                        <div class="kpi-num">{jml_liar}</div>
                        <div class="kpi-lbl">Titik Sampah Liar (1)</div>
                    </div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-icon-box ic-teal">🌿</div>
                    <div>
                        <div class="kpi-num">{jml_bersih}</div>
                        <div class="kpi-lbl">Area Bersih (0)</div>
                    </div>
                </div>
                <div class="kpi-item amber">
                    <div class="kpi-icon-box ic-amber">🚛</div>
                    <div>
                        <div class="kpi-num">{len(df_tps_view)}</div>
                        <div class="kpi-lbl">TPS Resmi Referensi</div>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Baris Bento 2: Kiri (Peta + Donut Proporsi) & Kanan (Top Kecamatan Horizontal Bar ala "Top 10 Stores")
    col_left, col_right = st.columns([1.6, 1])

    with col_left:
        st.markdown(
            """
            <div class="bento-card" style="padding-bottom:0.6rem;">
                <div class="bento-title">Peta Sebaran Titik Sampah Liar & TPS Resmi</div>
                <div class="bento-sub">Klik titik pada peta untuk melihat detail jenis lahan, akses truk, dan jarak ke TPS terdekat.</div>
                <div class="legend-bar">
                    <span><span class="dot" style="background:#d9485f;"></span>Sampah Liar (1)</span>
                    <span><span class="dot" style="background:#1b8a6b;"></span>Area Bersih (0)</span>
                    <span><span class="dot" style="background:#0f766e;"></span>TPS Resmi DLHK</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        peta_sebaran = create_map([-3.992, 122.535], 12, selected_tile, selected_attr)
        Fullscreen(position="topright").add_to(peta_sebaran)
        if tampil_minimap:
            MiniMap(toggle_display=True).add_to(peta_sebaran)

        for _, r in df_view.iterrows():
            is_liar = r["label"] == 1
            color = "#d9485f" if is_liar else "#1b8a6b"
            badge_bg = "#fdecef" if is_liar else "#e2f5ee"
            badge_tx = "#a6243a" if is_liar else "#135d47"
            status_txt = "SAMPAH LIAR" if is_liar else "BERSIH"
            popup_html = (
                f"<div style='font-family:Plus Jakarta Sans,sans-serif;min-width:210px;line-height:1.5;'>"
                f"<span style='background:{badge_bg};color:{badge_tx};padding:2px 8px;border-radius:6px;font-size:10px;font-weight:700;'>{status_txt}</span>"
                f"<div style='font-weight:800;font-size:13px;margin-top:5px;color:#102a24;'>{r['id']} · {r['lokasi']}</div>"
                f"<div style='font-size:11.5px;color:#475569;margin-top:4px;'>"
                f"<b>Kecamatan:</b> {r['kecamatan']}<br>"
                f"<b>Sumber:</b> {r['sumber_data']}<br>"
                f"<b>Lahan / Jalan:</b> {r['jenis_lahan']} / {r['lebar_jalan']}<br>"
                f"<b>Jarak TPS Resmi:</b> {r['jarak_tps_m']} m"
                f"</div></div>"
            )
            folium.CircleMarker(
                location=[r["latitude"], r["longitude"]],
                radius=6.5 if is_liar else 5,
                color="#ffffff",
                weight=1.4,
                fill=True,
                fill_color=color,
                fill_opacity=0.92,
                tooltip=f"{r['id']} | {r['lokasi']} ({status_txt})",
                popup=folium.Popup(popup_html, max_width=260),
            ).add_to(peta_sebaran)

        for _, t in df_tps_view.iterrows():
            folium.Marker(
                location=[t["latitude"], t["longitude"]],
                tooltip=f"{t['id_tps']} ({t['kecamatan']})",
                popup=f"<b>{t['id_tps']}</b><br>Kecamatan: {t['kecamatan']}",
                icon=make_badge_icon("TPS", "#15352e", "#a7f3d0", size=26),
            ).add_to(peta_sebaran)

        st_folium(peta_sebaran, width=None, height=455, use_container_width=True, returned_objects=[])

    with col_right:
        # Kartu 1: Proporsi Kelas (Pie/Donut ala "Inventory Values")
        st.markdown(
            """
            <div class="bento-card" style="margin-bottom:0.9rem;padding-bottom:0.4rem;">
                <div class="bento-title">Proporsi Status Lokasi</div>
                <div class="bento-sub">Perbandingan kelas Sampah Liar vs. Area Bersih pada filter aktif.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if len(df_view) > 0:
            fig_pie, ax_pie = plt.subplots(figsize=(4.6, 2.2), dpi=120)
            fig_pie.patch.set_facecolor("#ffffff")
            vals = [jml_liar, jml_bersih]
            lbls = [f"Sampah Liar ({jml_liar})", f"Bersih ({jml_bersih})"]
            wedges, texts, autotexts = ax_pie.pie(
                vals,
                colors=["#1b6b54", "#9ad3be"],
                startangle=90,
                autopct="%1.0f%%",
                pctdistance=0.72,
                wedgeprops=dict(width=0.48, edgecolor="#ffffff", linewidth=2),
                textprops=dict(color="#102a24", fontsize=8.5, fontweight="bold"),
            )
            for i, at in enumerate(autotexts):
                if i == 0:
                    at.set_color("#ffffff")
            ax_pie.legend(
                wedges,
                lbls,
                loc="center left",
                bbox_to_anchor=(0.95, 0.5),
                frameon=False,
                fontsize=8.5,
            )
            plt.tight_layout()
            st.pyplot(fig_pie)
            plt.close(fig_pie)

        # Kartu 2: Distribusi per Kecamatan (Horizontal Bar ala "Top 10 Stores")
        st.markdown(
            """
            <div class="bento-card" style="margin-top:0.6rem;padding-bottom:0.4rem;">
                <div class="bento-title">Distribusi Observasi per Kecamatan</div>
                <div class="bento-sub">Urutan jumlah titik terdata di seluruh wilayah Kota Kendari.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if len(df_view) > 0:
            ct = pd.crosstab(df_view["kecamatan"], df_view["label"])
            for col_k in (0, 1):
                if col_k not in ct.columns:
                    ct[col_k] = 0
            ct = ct[[1, 0]].rename(columns={1: "Sampah Liar", 0: "Bersih"})
            ct = ct.loc[ct.sum(axis=1).sort_values(ascending=True).index]

            fig_kec, ax_kec = plt.subplots(figsize=(4.8, 3.2), dpi=120)
            fig_kec.patch.set_facecolor("#ffffff")
            ax_kec.set_facecolor("#ffffff")

            y_pos = np.arange(len(ct))
            ax_kec.barh(y_pos, ct["Sampah Liar"], color="#1b6b54", height=0.55, label="Sampah Liar (1)")
            ax_kec.barh(
                y_pos,
                ct["Bersih"],
                left=ct["Sampah Liar"],
                color="#9ad3be",
                height=0.55,
                label="Bersih (0)",
            )
            totals = ct["Sampah Liar"] + ct["Bersih"]
            for idx_y, tot in enumerate(totals):
                ax_kec.text(tot + 0.25, idx_y, str(int(tot)), va="center", fontsize=8, fontweight="bold", color="#335249")

            ax_kec.set_yticks(y_pos)
            ax_kec.set_yticklabels(ct.index, fontsize=8, color="#23423a")
            ax_kec.set_xlim(0, totals.max() + 2.2)
            ax_kec.spines["top"].set_visible(False)
            ax_kec.spines["right"].set_visible(False)
            ax_kec.spines["bottom"].set_visible(False)
            ax_kec.xaxis.set_visible(False)
            ax_kec.legend(frameon=False, fontsize=8, loc="lower right")
            plt.tight_layout()
            st.pyplot(fig_kec)
            plt.close(fig_kec)

    with st.expander("Lihat Tabel Lengkap Dataset (`titik_sampah.csv`)"):
        st.dataframe(df_view, use_container_width=True, hide_index=True)


# ==============================================================================
# HALAMAN 2: EVALUASI MACHINE LEARNING (RF VS MLP)
# ==============================================================================
elif menu_pilihan == "Evaluasi ML (RF vs MLP)":
    mode_eval = st.radio(
        "Skema Evaluasi:",
        [
            "5-Fold Stratified Cross-Validation (Utama)",
            f"Pembagian Data Latih & Uji ({int((1 - test_ratio) * 100)}:{int(test_ratio * 100)})",
        ],
        horizontal=True,
    )

    if mode_eval.startswith("5-Fold"):
        active_df = df_cv_eval
        active_cm = cm_cv
        cm_subtitle = "5-Fold CV"
    else:
        active_df = df_split_eval
        active_cm = cm_split
        cm_subtitle = f"Split {int(test_ratio * 100)}%"

    rf_row = active_df[active_df["Model"] == "Random Forest"].iloc[0]
    mlp_row = active_df[active_df["Model"] == "Multi-Layer Perceptron (MLP)"].iloc[0]

    st.markdown(
        f"""
        <div class="overview-wrap">
            <div class="overview-title">Ringkasan Performa Model ({cm_subtitle})</div>
            <div class="kpi-row">
                <div class="kpi-item">
                    <div class="kpi-icon-box ic-green">🌲</div>
                    <div>
                        <div class="kpi-num">{rf_row['Accuracy (%)']:.1f}%</div>
                        <div class="kpi-lbl">RF Accuracy (F1: {rf_row['F1-Score (%)']:.1f}%)</div>
                    </div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-icon-box ic-teal">🧠</div>
                    <div>
                        <div class="kpi-num">{mlp_row['Accuracy (%)']:.1f}%</div>
                        <div class="kpi-lbl">MLP Accuracy (F1: {mlp_row['F1-Score (%)']:.1f}%)</div>
                    </div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-icon-box ic-green">🎯</div>
                    <div>
                        <div class="kpi-num">{rf_row['Recall (%)']:.1f}%</div>
                        <div class="kpi-lbl">RF Recall (Prec: {rf_row['Precision (%)']:.1f}%)</div>
                    </div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-icon-box ic-amber">⚡</div>
                    <div>
                        <div class="kpi-num">{mlp_row['Recall (%)']:.1f}%</div>
                        <div class="kpi-lbl">MLP Recall (α = 1.0)</div>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="bento-card" style="padding-bottom:0.5rem;">
            <div class="bento-title">Tabel Komparasi Metrik Evaluasi ({cm_subtitle})</div>
            <div class="bento-sub">Fitur: 6 kategorikal (One-Hot Encoding) + 1 numerik jarak_tps_m (StandardScaler).</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.dataframe(active_df, use_container_width=True, hide_index=True)

    cm_col1, cm_col2 = st.columns(2)
    for col_ui, (model_name, cm), cmap_name in zip([cm_col1, cm_col2], active_cm.items(), ["Greens", "YlGn"]):
        with col_ui:
            st.markdown(
                f"""
                <div class="bento-card" style="padding-bottom:0.3rem;">
                    <div class="bento-title">Confusion Matrix — {model_name}</div>
                    <div class="bento-sub">Evaluasi {cm_subtitle} pada 2 kelas target (Bersih vs. Sampah Liar).</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            fig, ax = plt.subplots(figsize=(4.8, 3.3), dpi=120)
            fig.patch.set_facecolor("#ffffff")
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap=cmap_name,
                cbar=False,
                linewidths=1.5,
                linecolor="#ffffff",
                annot_kws={"size": 13, "weight": "bold"},
                xticklabels=["Bersih (0)", "Sampah Liar (1)"],
                yticklabels=["Bersih (0)", "Sampah Liar (1)"],
                ax=ax,
            )
            ax.set_xlabel("Prediksi Model", fontsize=9, color="#335249", labelpad=6)
            ax.set_ylabel("Label Aktual", fontsize=9, color="#335249", labelpad=6)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    st.markdown(
        """
        <div class="bento-card" style="padding-bottom:0.35rem;">
            <div class="bento-title">Top 10 Feature Importance (Random Forest)</div>
            <div class="bento-sub">Kontribusi masing-masing fitur lingkungan terhadap keputusan klasifikasi model.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    rf_pipe = fitted_models["Random Forest"]
    ohe_names = rf_pipe.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(CAT_FEATURES)
    all_feat_names = list(ohe_names) + NUM_FEATURES
    importances = rf_pipe.named_steps["clf"].feature_importances_
    df_imp = (
        pd.DataFrame({"Fitur": all_feat_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(10)
        .sort_values("Importance", ascending=True)
    )

    fig_imp, ax_imp = plt.subplots(figsize=(9.5, 3.6), dpi=120)
    fig_imp.patch.set_facecolor("#ffffff")
    ax_imp.set_facecolor("#ffffff")
    colors_imp = ["#1b6b54" if f == "jarak_tps_m" else "#6eb89f" for f in df_imp["Fitur"]]
    bars = ax_imp.barh(df_imp["Fitur"], df_imp["Importance"], color=colors_imp, height=0.6)
    for bar in bars:
        w = bar.get_width()
        ax_imp.text(w + 0.004, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8.3, fontweight="bold", color="#23423a")
    ax_imp.set_xlabel("Nilai Kepentingan Fitur (Gini Importance)", fontsize=8.8, color="#5b756d")
    ax_imp.spines["top"].set_visible(False)
    ax_imp.spines["right"].set_visible(False)
    ax_imp.grid(axis="x", linestyle="--", alpha=0.35, color="#9ab8ae")
    ax_imp.set_axisbelow(True)
    ax_imp.set_xlim(0, df_imp["Importance"].max() * 1.15)
    plt.tight_layout()
    st.pyplot(fig_imp)
    plt.close(fig_imp)


# ==============================================================================
# HALAMAN 3: SIMULASI PREDIKSI MASUKAN BARU -> INTEGRASI A*
# ==============================================================================
elif menu_pilihan == "Simulasi ML → A*":
    st.markdown(
        """
        <div class="bento-card" style="padding-bottom:0.6rem;">
            <div class="bento-title">Pilih Lokasi Baru Langsung di Peta</div>
            <div class="bento-sub">Klik titik jalan/lahan pada peta Kota Kendari.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    kec_options_picker = ["Semua Wilayah (Kendari)"] + sorted(df_sampah["kecamatan"].unique())
    col_pk1, col_pk2 = st.columns([1.2, 2.2])
    with col_pk1:
        kec_focus = st.selectbox("Fokus Peta ke Kecamatan:", options=kec_options_picker, key="kec_picker_select")
        if kec_focus != st.session_state["last_kec_focus"]:
            st.session_state["last_kec_focus"] = kec_focus
            if kec_focus == "Semua Wilayah (Kendari)":
                st.session_state["picked_lat"] = -3.988500
                st.session_state["picked_lon"] = 122.518000
            else:
                df_kf = df_sampah[df_sampah["kecamatan"] == kec_focus]
                if len(df_kf) > 0:
                    st.session_state["picked_lat"] = float(df_kf["latitude"].mean())
                    st.session_state["picked_lon"] = float(df_kf["longitude"].mean())
    with col_pk2:
        st.markdown(
            """
            <div style="margin-top:1.75rem;font-size:0.83rem;color:#4f6b63;">
                Klik di mana saja pada peta untuk memindahkan pin oranye (<b>NEW</b>). Pin hijau gelap adalah 22 TPS resmi DLHK.
            </div>
            """,
            unsafe_allow_html=True,
        )

    zoom_picker = 12 if kec_focus == "Semua Wilayah (Kendari)" else 14
    peta_picker = create_map(
        [st.session_state["picked_lat"], st.session_state["picked_lon"]],
        zoom_picker,
        selected_tile,
        selected_attr,
    )
    Fullscreen(position="topright").add_to(peta_picker)

    for _, t in df_tps.iterrows():
        folium.Marker(
            location=[t["latitude"], t["longitude"]],
            tooltip=f"{t['id_tps']} — TPS Resmi ({t['kecamatan']})",
            icon=make_badge_icon("TPS", "#15352e", "#a7f3d0", size=24),
        ).add_to(peta_picker)

    folium.Marker(
        location=[st.session_state["picked_lat"], st.session_state["picked_lon"]],
        tooltip="Titik Lokasi Baru Terpilih",
        icon=make_badge_icon("NEW", "#d97706", "#fef3c7", size=34),
    ).add_to(peta_picker)

    map_click_data = st_folium(
        peta_picker,
        width=None,
        height=360,
        use_container_width=True,
        returned_objects=["last_clicked"],
        key="map_picker_tab3",
    )

    if map_click_data and map_click_data.get("last_clicked"):
        clicked_lat = float(map_click_data["last_clicked"]["lat"])
        clicked_lon = float(map_click_data["last_clicked"]["lng"])
        if (
            abs(clicked_lat - st.session_state["picked_lat"]) > 1e-6
            or abs(clicked_lon - st.session_state["picked_lon"]) > 1e-6
        ):
            st.session_state["picked_lat"] = clicked_lat
            st.session_state["picked_lon"] = clicked_lon
            st.rerun()

    lat_baru = st.session_state["picked_lat"]
    lon_baru = st.session_state["picked_lon"]
    jarak_auto_m, tps_terdekat_id, tps_terdekat_kec = hitung_jarak_tps_terdekat_m(lat_baru, lon_baru, df_tps)

    st.markdown(
        f"""
        <div class="bento-card" style="background:#f1faf6;border-color:#a7d9c6;padding:0.9rem 1.25rem;">
            <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.5rem;">
                <div>
                    <div style="font-size:0.72rem;font-weight:800;text-transform:uppercase;letter-spacing:0.06em;color:#1b6b54;">
                        Deteksi Spasial Otomatis
                    </div>
                    <div style="font-size:0.9rem;color:#102a24;margin-top:0.15rem;">
                        Jarak ke TPS Resmi Terdekat: <b>{jarak_auto_m:.1f} meter</b> ({tps_terdekat_id} · Kec. {tps_terdekat_kec})
                    </div>
                </div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:0.78rem;color:#15352e;background:#ffffff;border:1px solid #bfe3d5;padding:0.3rem 0.7rem;border-radius:8px;">
                    GPS: {lat_baru:.5f}, {lon_baru:.5f}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("form_prediksi_hybrid"):
        default_nama = (
            f"Laporan Lokasi Baru ({kec_focus})"
            if kec_focus != "Semua Wilayah (Kendari)"
            else f"Laporan Lokasi Baru ({tps_terdekat_kec})"
        )
        nama_lokasi_baru = st.text_input("Nama Jalan / Patokan Lokasi:", value=default_nama)

        col_a, col_b = st.columns(2)
        with col_a:
            jenis_lahan = st.selectbox("Jenis Lahan", sorted(df_sampah["jenis_lahan"].unique()))
            lebar_jalan = st.selectbox("Lebar Jalan", sorted(df_sampah["lebar_jalan"].unique()))
            dekat_pemukiman = st.selectbox("Dekat Pemukiman?", sorted(df_sampah["dekat_pemukiman"].unique()))
        with col_b:
            papan_larangan = st.selectbox("Ada Papan Larangan?", sorted(df_sampah["papan_larangan"].unique()))
            penerangan = st.selectbox("Penerangan", sorted(df_sampah["penerangan"].unique()))
            akses_truk = st.selectbox("Akses Truk?", sorted(df_sampah["akses_truk"].unique()))

        submit_pred = st.form_submit_button("Jalankan Prediksi Random Forest & MLP", type="primary", use_container_width=True)

    if submit_pred:
        jarak_final = float(round(jarak_auto_m, 2))
        input_df = pd.DataFrame([{
            "jenis_lahan": jenis_lahan,
            "lebar_jalan": lebar_jalan,
            "dekat_pemukiman": dekat_pemukiman,
            "papan_larangan": papan_larangan,
            "penerangan": penerangan,
            "akses_truk": akses_truk,
            "jarak_tps_m": jarak_final,
        }])

        preds = {}
        for model_name, pipe in fitted_models.items():
            preds[model_name] = {
                "label": int(pipe.predict(input_df)[0]),
                "proba": float(pipe.predict_proba(input_df)[0][1] * 100.0),
            }

        st.session_state["just_added_msg"] = None
        st.session_state["last_prediction"] = {
            "nama_lokasi": nama_lokasi_baru.strip() or "Titik Laporan Baru",
            "latitude": float(lat_baru),
            "longitude": float(lon_baru),
            "akses_truk": akses_truk,
            "jarak_tps_m": jarak_final,
            "preds": preds,
        }

    if st.session_state["last_prediction"] is not None:
        lp = st.session_state["last_prediction"]
        st.markdown(
            f"""
            <div style="margin:1rem 0 0.75rem 0;">
                <span style="font-weight:800;font-size:1rem;color:#102a24;">Hasil Klasifikasi: {lp['nama_lokasi']}</span>
                <span style="margin-left:0.6rem;font-family:'JetBrains Mono',monospace;font-size:0.78rem;color:#1b6b54;background:#ffffff;border:1px solid #d6e6df;padding:0.2rem 0.55rem;border-radius:6px;">
                    jarak_tps_m={lp['jarak_tps_m']} m · akses_truk={lp['akses_truk']}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        res_c1, res_c2 = st.columns(2)
        for col_ui, (model_name, p) in zip([res_c1, res_c2], lp["preds"].items()):
            with col_ui:
                is_liar = p["label"] == 1
                card_cls = "danger" if is_liar else "safe"
                status_label = "SAMPAH LIAR (Kelas 1)" if is_liar else "AREA BERSIH (Kelas 0)"
                bar_color = "#d9485f" if is_liar else "#1b8a6b"
                st.markdown(
                    f"""
                    <div class="pred-card {card_cls}">
                        <div class="pred-model-name">{model_name}</div>
                        <div class="pred-status {card_cls}">{status_label}</div>
                        <div class="prob-bar-bg">
                            <div class="prob-bar-fill" style="width:{min(max(p['proba'], 2), 100):.1f}%;background:{bar_color};"></div>
                        </div>
                        <div class="pred-meta">
                            <span>Probabilitas Kelas 1</span>
                            <b>{p['proba']:.1f}%</b>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        ada_pred_liar = any(p["label"] == 1 for p in lp["preds"].values())
        if ada_pred_liar and lp["akses_truk"].lower() == "ya":
            st.info(
                "**Keputusan Hybrid AI:** Lokasi terdeteksi berpotensi **Sampah Liar (1)** dan memenuhi syarat **Akses Truk = Ya**. "
                "Klik tombol di bawah untuk memasukkannya ke graf **Algoritma A***."
            )
            if st.button("Tambahkan Titik Ini ke Graf Rute Algoritma A*", type="primary"):
                new_id = f"NEW{len(st.session_state['custom_nodes']) + 1}"
                st.session_state["custom_nodes"].append({
                    "node_id": new_id,
                    "nama_titik": lp["nama_lokasi"],
                    "kategori": "Sampah Liar",
                    "latitude": lp["latitude"],
                    "longitude": lp["longitude"],
                    "kecamatan": "Simulasi Baru",
                })
                st.session_state["just_added_msg"] = (
                    f"Titik **{new_id} — {lp['nama_lokasi']}** berhasil masuk ke graf rute. "
                    f"Silakan buka menu **Optimasi Rute A*** di sidebar kiri untuk melihat pembaruan jalurnya."
                )
                st.rerun()

            if st.session_state["just_added_msg"]:
                st.success(st.session_state["just_added_msg"])
        elif ada_pred_liar and lp["akses_truk"].lower() != "ya":
            st.warning(
                "**Aturan Operasional DLHK:** Lokasi terdeteksi Sampah Liar (1), tetapi `akses_truk = Tidak`. "
                "Titik direkomendasikan untuk armada motor sampah."
            )
        else:
            st.success(
                "**Keputusan Hybrid AI:** Kedua model mengklasifikasikan lokasi **Bersih (0)** sehingga tidak perlu ditambahkan ke rute armada."
            )


# ==============================================================================
# HALAMAN 4: OPTIMASI RUTE ALGORITMA A*
# ==============================================================================
elif menu_pilihan == "Optimasi Rute A*":
    df_targets = df_rute_all[df_rute_all["kategori"] == "Sampah Liar"].copy()
    custom_id_set = {n["node_id"] for n in st.session_state["custom_nodes"]}

    col_ctrl1, col_ctrl2 = st.columns([1.1, 2.2])
    with col_ctrl1:
        kec_rute = sorted(df_targets["kecamatan"].unique())
        pilih_kec_rute = st.multiselect("Filter Kecamatan Rute:", options=kec_rute, default=kec_rute)

    df_targets_filtered = df_targets[df_targets["kecamatan"].isin(pilih_kec_rute)]
    opsi_titik = {
        f"{row['node_id']} — {row['nama_titik']}": row["node_id"]
        for _, row in df_targets_filtered.iterrows()
    }

    with col_ctrl2:
        pilihan_label = st.multiselect(
            "Titik Sampah Liar Aktif (+ Simpul Baru dari ML):",
            options=list(opsi_titik.keys()),
            default=list(opsi_titik.keys()),
        )

    if len(pilihan_label) == 0:
        st.warning("Pilih minimal 1 titik sampah liar untuk menghitung rute optimal Algoritma A*.")
    else:
        selected_ids = [opsi_titik[lbl] for lbl in pilihan_label]
        full_path, urutan_target, df_segmen, total_km, coords = hitung_rute_astar(
            df_rute_all, selected_ids, k_neighbors=k_neighbors
        )
        estimasi_menit = (total_km / kecepatan_truk) * 60

        st.markdown(
            f"""
            <div class="overview-wrap">
                <div class="overview-title">Over View — Hasil Optimasi Jalur Algoritma A*</div>
                <div class="kpi-row">
                    <div class="kpi-item warn">
                        <div class="kpi-icon-box ic-red">📍</div>
                        <div>
                            <div class="kpi-num">{len(selected_ids)} Titik</div>
                            <div class="kpi-lbl">Termasuk {len([x for x in selected_ids if x in custom_id_set])} simpul baru ML</div>
                        </div>
                    </div>
                    <div class="kpi-item">
                        <div class="kpi-icon-box ic-green">🛣️</div>
                        <div>
                            <div class="kpi-num">{total_km:.2f} km</div>
                            <div class="kpi-lbl">Total Jarak Haversine A*</div>
                        </div>
                    </div>
                    <div class="kpi-item amber">
                        <div class="kpi-icon-box ic-amber">⏱️</div>
                        <div>
                            <div class="kpi-num">{estimasi_menit:.0f} Menit</div>
                            <div class="kpi-lbl">Asumsi {kecepatan_truk} km/jam</div>
                        </div>
                    </div>
                    <div class="kpi-item">
                        <div class="kpi-icon-box ic-teal">🔗</div>
                        <div>
                            <div class="kpi-num">{len(df_segmen)} Segmen</div>
                            <div class="kpi-lbl">DLHK → TPA Puuwatu (k={k_neighbors})</div>
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="bento-card" style="padding-bottom:0.5rem;">
                <div class="bento-title">Visualisasi Rute Optimal Armada DLHK Kendari</div>
                <div class="bento-sub">Fungsi evaluasi f(n) = g(n) + h(n) berbasis jarak Haversine antar simpul graf.</div>
                <div class="legend-bar">
                    <span><span class="dot" style="background:#1b8a6b;"></span>START · Kantor DLHK</span>
                    <span><span class="dot" style="background:#d9485f;"></span>#1..N · Titik Lapangan 2026</span>
                    <span><span class="dot" style="background:#d97706;"></span>NEW · Simpul Baru Hasil ML</span>
                    <span><span class="dot" style="background:#15352e;"></span>GOAL · TPA Puuwatu</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        peta_rute = create_map([-3.990, 122.515], 12, selected_tile, selected_attr)
        Fullscreen(position="topright").add_to(peta_rute)
        if tampil_minimap:
            MiniMap(toggle_display=True).add_to(peta_rute)

        route_coords = [coords[nid] for nid in full_path]
        if tampil_animasi:
            AntPath(
                locations=route_coords,
                color="#1b6b54",
                pulse_color="#34d399",
                weight=5,
                delay=900,
                dash_array=[12, 18],
                tooltip="Alur Rute Optimal Algoritma A*",
            ).add_to(peta_rute)
        else:
            folium.PolyLine(
                locations=route_coords,
                color="#1b6b54",
                weight=4.5,
                opacity=0.9,
                tooltip="Jalur Rute Optimal Algoritma A*",
            ).add_to(peta_rute)

        nama_map = dict(zip(df_rute_all["node_id"], df_rute_all["nama_titik"]))
        for step_idx, nid in enumerate(urutan_target):
            lat, lon = coords[nid]
            nama = nama_map.get(nid, nid)
            if nid == "START":
                icon = make_badge_icon("S", "#1b8a6b", "#dcfce7", size=32)
                popup_txt = f"<b>START (Titik Berangkat)</b><br>{nama}"
                tip_txt = f"START: {nama}"
            elif nid == "GOAL":
                icon = make_badge_icon("G", "#15352e", "#a7f3d0", size=32)
                popup_txt = f"<b>GOAL (Pembuangan Akhir)</b><br>{nama}"
                tip_txt = f"GOAL: {nama}"
            elif nid in custom_id_set:
                icon = make_badge_icon(str(step_idx), "#d97706", "#fef3c7", size=28)
                popup_txt = f"<b>Urutan #{step_idx} (SIMPUL BARU ML)</b><br>{nid} — {nama}"
                tip_txt = f"#{step_idx} [BARU]: {nid} ({nama})"
            else:
                icon = make_badge_icon(str(step_idx), "#d9485f", "#ffffff", size=26)
                popup_txt = f"<b>Urutan Kunjungan #{step_idx}</b><br>{nid} — {nama}"
                tip_txt = f"#{step_idx}: {nid} ({nama})"

            folium.Marker(
                location=[lat, lon],
                tooltip=tip_txt,
                popup=folium.Popup(popup_txt, max_width=240),
                icon=icon,
            ).add_to(peta_rute)

        st_folium(peta_rute, width=None, height=470, use_container_width=True, returned_objects=[])

        pills_html = []
        for idx, nid in enumerate(urutan_target):
            if nid == "START":
                pills_html.append('<span class="route-pill pill-start">START (DLHK)</span>')
            elif nid == "GOAL":
                pills_html.append('<span class="route-pill pill-goal">GOAL (TPA Puuwatu)</span>')
            elif nid in custom_id_set:
                pills_html.append(f'<span class="route-pill pill-new">★ #{idx} {nid}</span>')
            else:
                pills_html.append(f'<span class="route-pill pill-node">#{idx} {nid}</span>')

        route_flow_html = '<span class="pill-arrow">→</span>'.join(pills_html)
        st.markdown(
            f"""
            <div class="bento-card" style="margin-top:0.8rem;">
                <div class="bento-title">Urutan Sapu Armada Optimal (Algoritma A*)</div>
                <div style="margin-top:0.5rem;">{route_flow_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_tbl_title, col_dl = st.columns([3.2, 1])
        with col_tbl_title:
            st.markdown("**Rincian Perhitungan `f(n) = g(n) + h(n)` per Segmen**")
        with col_dl:
            csv_bytes = df_segmen.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Ekspor Rute (CSV)",
                data=csv_bytes,
                file_name="rute_optimal_astar_kendari.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.dataframe(df_segmen, use_container_width=True, hide_index=True)


# ==============================================================================
# HALAMAN 5: ETIKA AI, PRIVASI DATA (UU PDP), & SDGs
# ==============================================================================
elif menu_pilihan == "Etika & SDGs":
    e1, e2 = st.columns(2)
    with e1:
        st.markdown(
            """
            <div class="bento-card">
                <span class="gov-badge" style="background:#fef3c7;color:#92400e;">01 · Analisis Bias Data</span>
                <div class="bento-title" style="margin-bottom:0.45rem;">Bias Sumber & Jeda Waktu Observasi</div>
                <ul style="color:#456159;font-size:0.88rem;line-height:1.65;padding-left:1.15rem;margin:0;">
                    <li><b>Sumber Data Heterogen:</b> 34 titik di 5 kecamatan terdekat (Kambu, Poasia, Kadia, Puuwatu, Mandonga) berasal dari survei lapangan 2026, sedangkan 48 titik di 6 kecamatan lain berasal dari observasi digital (Google Street View).</li>
                    <li><b>Mitigasi Operasional:</b> Rute A* default hanya memproses 17 titik sampah liar aktif terverifikasi lapangan 2026, sementara data digital digunakan khusus untuk memperluas cakupan latih model ML.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="bento-card">
                <span class="gov-badge" style="background:#fdecef;color:#a6243a;">02 · Manajemen Risiko Prediksi</span>
                <div class="bento-title" style="margin-bottom:0.45rem;">Dampak False Negative & False Positive</div>
                <ul style="color:#456159;font-size:0.88rem;line-height:1.65;padding-left:1.15rem;margin:0;">
                    <li><b>False Negative (Sampah Liar → Bersih):</b> Titik sampah berisiko terlewat dari jadwal angkut. <i>Mitigasi:</i> Sistem berperan sebagai pendukung keputusan (<i>human-in-the-loop</i>) yang tetap menerima laporan manual petugas/warga.</li>
                    <li><b>False Positive (Bersih → Sampah Liar):</b> Armada membuang waktu & BBM ke lokasi bersih. <i>Mitigasi:</i> Komparasi probabilitas dua model (RF + MLP ter-regularisasi α=1.0) serta verifikasi syarat akses truk.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with e2:
        st.markdown(
            """
            <div class="bento-card">
                <span class="gov-badge" style="background:#e0f2fe;color:#075985;">03 · Privasi & Lisensi Data</span>
                <div class="bento-title" style="margin-bottom:0.45rem;">Kepatuhan UU No. 27 Tahun 2022 (UU PDP)</div>
                <ul style="color:#456159;font-size:0.88rem;line-height:1.65;padding-left:1.15rem;margin:0;">
                    <li><b>Nol Data Pribadi:</b> Dataset hanya menyimpan koordinat fasilitas umum/ruas jalan serta atribut fisik lingkungan. Tidak ada identitas warga, wajah, maupun pelat nomor kendaraan yang direkam atau dipublikasikan.</li>
                    <li><b>Transparansi Sumber:</b> Data primer merupakan hasil observasi mandiri di Kota Kendari yang dipadukan dengan referensi publik 22 TPS resmi DLHK untuk keperluan akademik non-komersial.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="bento-card">
                <span class="gov-badge" style="background:#dff5eb;color:#146c52;">04 · Keberlanjutan Global</span>
                <div class="bento-title" style="margin-bottom:0.45rem;">Keterkaitan Sustainable Development Goals</div>
                <div style="margin-bottom:0.6rem;">
                    <span class="sdg-tag">SDG 11 · Target 11.6</span>
                    <span class="sdg-tag" style="background:#1b6b54;">SDG 12 · Target 12.5</span>
                </div>
                <ul style="color:#456159;font-size:0.88rem;line-height:1.65;padding-left:1.15rem;margin:0;">
                    <li><b>Kota & Permukiman Berkelanjutan (SDG 11):</b> Mengurangi dampak lingkungan perkotaan melalui pemetaan dini titik sampah ilegal dan efisiensi jarak tempuh armada DLHK Kota Kendari.</li>
                    <li><b>Konsumsi & Produksi Bertanggung Jawab (SDG 12):</b> Mendukung tata kelola persampahan berbasis data spasial untuk menekan penumpukan sampah liar di luar TPS resmi.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
