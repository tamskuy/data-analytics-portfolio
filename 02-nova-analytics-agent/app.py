import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import hashlib
import time
from datetime import datetime
import requests
from ollama_client import KEEP_ALIVE, RUNNER_OPTIONS, warm_up_background


def ask_analytics_agent(question):
    # Lazy import: agent.py konek ke SQL Server saat di-import.
    # Dengan ini app tetap bisa jalan (mode upload CSV/Excel) walau SQL Server mati.
    from agent import ask_analytics_agent as _ask
    return _ask(question)

from dataset_agent import (
    ask_dataset_agent,
    read_uploaded_file,
    get_excel_sheets,
    profile_uploaded_dataset,
)
from assistant_core import (
    chat_general,
    detect_intent,
    build_analytics_reply,
    resolve_analytics_question,
)
from chat_storage import (
    create_conversation,
    list_conversations,
    load_conversation,
    save_message,
    update_conversation,
)

# ============================================================
# 1. PAGE & SYSTEM CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NOVA — Enterprise AI Analytics Agent",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load model ke memori di background (sekali per proses Streamlit).
@st.cache_resource(show_spinner=False)
def _warm_up_ollama():
    return warm_up_background()


_warm_up_ollama()

# ============================================================
# 2. ADVANCED CSS STYLING (DARK GLASSMORPHISM & ENTERPRISE UI)
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-dark: #090D16;
    --sidebar-bg: #0F172A;
    --card-bg: #1E293B;
    --card-hover: #26354A;
    --border-color: #334155;
    --accent-cyan: #06B6D4;
    --accent-indigo: #6366F1;
    --accent-glow: rgba(6, 182, 212, 0.15);
    --text-primary: #F8FAFC;
    --text-secondary: #94A3B8;
    --text-muted: #64748B;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.stApp {
    background-color: var(--bg-dark);
    color: var(--text-primary);
}

/* Header & Sidebar overrides */
[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background-color: var(--sidebar-bg);
    border-right: 1px solid var(--border-color);
}

[data-testid="stSidebar"] > div {
    padding-top: 1.5rem;
}

.block-container {
    max-width: 1200px;
    padding-top: 1.5rem;
    padding-bottom: 6rem;
}

/* Brand Header */
.brand-header {
    display: flex;
    align-items: center;
    gap: 12px;
    padding-bottom: 1rem;
}

.brand-badge {
    background: linear-gradient(135deg, #06B6D4 0%, #6366F1 100%);
    color: #FFFFFF;
    font-weight: 800;
    font-size: 1.1rem;
    padding: 6px 12px;
    border-radius: 8px;
    box-shadow: 0 0 15px var(--accent-glow);
}

.brand-title {
    font-size: 1.35rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    color: #F8FAFC;
}

.brand-sub {
    font-size: 0.75rem;
    color: var(--accent-cyan);
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* Custom Cards */
.status-card {
    background: #131D31;
    border: 1px solid var(--border-color);
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 12px;
}

.status-indicator {
    display: inline-block;
    width: 8px;
    height: 8px;
    background-color: #10B981;
    border-radius: 50%;
    margin-right: 6px;
    box-shadow: 0 0 8px #10B981;
}

/* Chat Messages styling */
.user-msg-container {
    display: flex;
    justify-content: flex-end;
    margin: 1.2rem 0;
}

.user-msg-bubble {
    background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
    border: 1px solid #3B82F6;
    color: #F8FAFC;
    padding: 1rem 1.25rem;
    border-radius: 18px 18px 2px 18px;
    max-width: 80%;
    font-size: 0.95rem;
    line-height: 1.6;
    box-shadow: 0 4px 12px rgba(0,0,0,0.2);
}

.assistant-msg-container {
    margin: 1.5rem 0 2rem 0;
    background: #0F172A;
    border: 1px solid var(--border-color);
    border-radius: 14px;
    padding: 1.25rem;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
}

.assistant-header {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 0.75rem;
    border-bottom: 1px solid #1E293B;
    padding-bottom: 0.5rem;
}

.assistant-avatar {
    background: linear-gradient(135deg, #06B6D4, #6366F1);
    color: white;
    font-size: 0.7rem;
    font-weight: 800;
    padding: 3px 8px;
    border-radius: 6px;
}

/* Dynamic Metrics Badge */
.metric-badge {
    background: rgba(6, 182, 212, 0.1);
    border: 1px solid rgba(6, 182, 212, 0.3);
    color: var(--accent-cyan);
    font-size: 0.75rem;
    padding: 3px 10px;
    border-radius: 20px;
    font-family: 'JetBrains Mono', monospace;
}

/* Welcome Screen */
.welcome-hero {
    text-align: center;
    padding: 3.5rem 1rem 2rem;
}

.welcome-hero h1 {
    font-size: 2.75rem;
    font-weight: 800;
    letter-spacing: -1.5px;
    background: linear-gradient(135deg, #F8FAFC 30%, #94A3B8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
}

.welcome-hero p {
    color: var(--text-secondary);
    font-size: 1.05rem;
    max-width: 600px;
    margin: 0 auto 2rem;
}

.quick-card {
    background: var(--card-bg);
    border: 1px solid var(--border-color);
    border-radius: 12px;
    padding: 1.25rem;
    transition: all 0.2s ease-in-out;
    height: 100%;
}

.quick-card:hover {
    border-color: var(--accent-cyan);
    background: var(--card-hover);
    transform: translateY(-2px);
}

.quick-card-title {
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 0.4rem;
    font-size: 0.95rem;
}

.quick-card-desc {
    font-size: 0.825rem;
    color: var(--text-secondary);
    line-height: 1.5;
}

/* Buttons Styling */
.stButton > button {
    background: var(--card-bg);
    color: var(--text-primary);
    border: 1px solid var(--border-color);
    border-radius: 8px;
    font-weight: 500;
    transition: all 0.2s;
}

.stButton > button:hover {
    background: var(--card-hover);
    border-color: var(--accent-cyan);
    color: #FFFFFF;
}

/* Code Viewer & Expander */
[data-testid="stCodeBlock"] {
    border-radius: 8px;
    border: 1px solid var(--border-color);
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# 2B. UI POLISH (tambahan; tidak mengubah CSS lama)
# ============================================================

ASSISTANT_HEADER_HTML = """
<span class="nova-assistant-marker"></span>
<div class="assistant-header">
    <span class="assistant-avatar">NOVA AI</span>
    <span class="assistant-sub">Analytics Assistant</span>
</div>
"""

st.markdown("""
<style>
/* NOVA UI polish (tambahan) */
[data-testid="stVerticalBlockBorderWrapper"]:has(.nova-assistant-marker),
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .nova-assistant-marker) {
    background: linear-gradient(180deg, #0F172A 0%, #0B1220 100%);
    border: 1px solid var(--border-color) !important;
    border-radius: 16px !important;
    padding: 0.4rem 0.75rem 1rem 0.75rem;
    margin: 0.4rem 0 1.6rem 0;
    box-shadow: 0 6px 24px rgba(0, 0, 0, 0.28);
}

.assistant-header {
    border-bottom: none;
    margin-bottom: 0.15rem;
    padding-bottom: 0.1rem;
}

.assistant-sub {
    font-size: 0.8rem;
    color: var(--text-muted);
}[data-testid="stVerticalBlockBorderWrapper"]:has(.nova-assistant-marker) [data-testid="stMarkdownContainer"] h1,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .nova-assistant-marker) [data-testid="stMarkdownContainer"] h1 {
    font-size: 1.3rem;
    font-weight: 700;
    letter-spacing: -0.3px;
    margin: 1.1rem 0 0.55rem 0;
    padding: 0 0 0.4rem 0;
    border-bottom: 1px solid #1E293B;
}[data-testid="stVerticalBlockBorderWrapper"]:has(.nova-assistant-marker) [data-testid="stMarkdownContainer"] h2,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .nova-assistant-marker) [data-testid="stMarkdownContainer"] h2 {
    font-size: 1.1rem;
    font-weight: 700;
    color: #E2E8F0;
    margin: 1rem 0 0.4rem 0;
    padding: 0;
}[data-testid="stVerticalBlockBorderWrapper"]:has(.nova-assistant-marker) [data-testid="stMarkdownContainer"] h3,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .nova-assistant-marker) [data-testid="stMarkdownContainer"] h3 {
    font-size: 0.98rem;
    font-weight: 700;
    color: var(--accent-cyan);
    margin: 0.9rem 0 0.35rem 0;
    padding: 0;
}[data-testid="stVerticalBlockBorderWrapper"]:has(.nova-assistant-marker) [data-testid="stMarkdownContainer"] p,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .nova-assistant-marker) [data-testid="stMarkdownContainer"] p,
[data-testid="stVerticalBlockBorderWrapper"]:has(.nova-assistant-marker) [data-testid="stMarkdownContainer"] li,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .nova-assistant-marker) [data-testid="stMarkdownContainer"] li {
    font-size: 0.94rem;
    line-height: 1.65;
    color: #CBD5E1;
}[data-testid="stVerticalBlockBorderWrapper"]:has(.nova-assistant-marker) [data-testid="stMarkdownContainer"] li::marker,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .nova-assistant-marker) [data-testid="stMarkdownContainer"] li::marker {
    color: var(--accent-cyan);
}[data-testid="stVerticalBlockBorderWrapper"]:has(.nova-assistant-marker) [data-testid="stMarkdownContainer"] strong,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .nova-assistant-marker) [data-testid="stMarkdownContainer"] strong {
    color: #F1F5F9;
}[data-testid="stVerticalBlockBorderWrapper"]:has(.nova-assistant-marker) table,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .nova-assistant-marker) table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    border: 1px solid var(--border-color);
    border-radius: 10px;
    overflow: hidden;
    font-size: 0.86rem;
    margin: 0.5rem 0 1rem 0;
}[data-testid="stVerticalBlockBorderWrapper"]:has(.nova-assistant-marker) th,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .nova-assistant-marker) th {
    background: #131D31;
    color: #E2E8F0;
    font-weight: 600;
    padding: 0.55rem 0.8rem;
    border: none;
    border-bottom: 1px solid var(--border-color);
}[data-testid="stVerticalBlockBorderWrapper"]:has(.nova-assistant-marker) td,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .nova-assistant-marker) td {
    padding: 0.5rem 0.8rem;
    color: #CBD5E1;
    border: none;
    border-bottom: 1px solid #1E293B;
}[data-testid="stVerticalBlockBorderWrapper"]:has(.nova-assistant-marker) tr:last-child td,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .nova-assistant-marker) tr:last-child td {
    border-bottom: none;
}[data-testid="stVerticalBlockBorderWrapper"]:has(.nova-assistant-marker) tbody tr:hover td,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .nova-assistant-marker) tbody tr:hover td {
    background: rgba(6, 182, 212, 0.07);
}[data-testid="stVerticalBlockBorderWrapper"]:has(.nova-assistant-marker) blockquote,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .nova-assistant-marker) blockquote {
    border-left: 3px solid #F59E0B;
    background: rgba(245, 158, 11, 0.08);
    padding: 0.6rem 0.9rem;
    border-radius: 0 8px 8px 0;
    margin: 0.4rem 0 1rem 0;
}[data-testid="stVerticalBlockBorderWrapper"]:has(.nova-assistant-marker) blockquote p,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .nova-assistant-marker) blockquote p {
    color: #FDE68A;
    margin: 0;
}


button[data-baseweb="tab"] {
    font-weight: 600;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--accent-cyan);
}

[data-baseweb="tab-highlight"] {
    background-color: var(--accent-cyan) !important;
}


[data-testid="stBottom"],
[data-testid="stBottom"] > div {
    background: var(--bg-dark) !important;
}

[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] textarea {
    background: #131D31 !important;
}

[data-testid="stChatInput"] > div {
    border: 1px solid var(--border-color) !important;
    border-radius: 14px !important;
}

[data-testid="stChatInput"] > div:focus-within {
    border-color: var(--accent-cyan) !important;
    box-shadow: 0 0 0 3px rgba(6, 182, 212, 0.15) !important;
}


[data-baseweb="select"] > div {
    background: #131D31 !important;
    border-color: var(--border-color) !important;
    border-radius: 10px !important;
}

[data-baseweb="select"] > div:hover {
    border-color: var(--accent-cyan) !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: #131D31 !important;
    border: 1px dashed var(--border-color) !important;
    border-radius: 12px !important;
}


section.main .stButton > button,
[data-testid="stMain"] .stButton > button,
.stMain .stButton > button {
    height: auto;
    min-height: 2.6rem;
    padding: 0.55rem 0.85rem;
}

section.main .stButton > button [data-testid="stMarkdownContainer"],
[data-testid="stMain"] .stButton > button [data-testid="stMarkdownContainer"],
.stMain .stButton > button [data-testid="stMarkdownContainer"],
section.main .stButton > button p,
[data-testid="stMain"] .stButton > button p,
.stMain .stButton > button p {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    line-height: 1.4;
}

[class*="st-key-sugg_"] button {
    min-height: 3.4rem;
}


[data-testid="stAppDeployButton"],
.stDeployButton {
    display: none !important;
}


::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #334155; border-radius: 8px; }
::-webkit-scrollbar-thumb:hover { background: #475569; }
</style>
""", unsafe_allow_html=True)



# ============================================================
# 3. SESSION STATE INITIALIZATION
# ============================================================

def restore_conversation(conversation_id):

    chat = load_conversation(conversation_id)

    if chat is None:
        return False

    st.session_state.current_conversation_id = conversation_id

    st.session_state.messages = [
        {
            "role": message["role"],
            "content": message.get("content", ""),
            "result": message.get("result"),
            "source_label": message.get("source_label", ""),
        }
        for message in chat["messages"]
    ]

    conversation = chat["conversation"]

    st.session_state.source_choice = (
        conversation.get("source")
        or "General Conversation"
    )

    # Dataset akan kita hubungkan pada tahap berikutnya.
    st.session_state.uploaded_df = None
    st.session_state.uploaded_filename = None
    st.session_state.uploaded_sheet = None
    st.session_state.uploaded_profile = None
    st.session_state.uploaded_file_hash = None

    return True


def initialize_session():

    defaults = {
        "messages": [],
        "uploaded_df": None,
        "uploaded_filename": None,
        "uploaded_sheet": None,
        "uploaded_profile": None,
        "uploaded_file_hash": None,
        "source_choice": "General Conversation",
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if "current_conversation_id" not in st.session_state:

        recent = list_conversations(limit=1)

        if recent:
            restore_conversation(recent[0]["id"])

        else:
            st.session_state.current_conversation_id = (
                create_conversation()
            )


initialize_session()


def new_conversation():

    conversation_id = create_conversation()

    st.session_state.current_conversation_id = conversation_id
    st.session_state.messages = []

    st.session_state.uploaded_df = None
    st.session_state.uploaded_filename = None
    st.session_state.uploaded_sheet = None
    st.session_state.uploaded_profile = None
    st.session_state.uploaded_file_hash = None

    st.session_state.source_choice = "General Conversation"

    if "pending_prompt" in st.session_state:
        del st.session_state["pending_prompt"]

    
# ============================================================
# NOVA PYTHON / JUPYTER CODE GENERATOR
# ============================================================

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:7b"






def is_python_code_request(prompt):

    text = prompt.lower().strip()

    # Hanya aktif jika pengguna secara eksplisit
    # meminta kode atau notebook untuk dibuat.
    signals = [
        # Permintaan kode Python
        "buatkan kode python",
        "buat kode python",
        "tuliskan kode python",
        "generate python",
        "generate code",
        "python code",
        "kode python",
        "script python",
        "buat script",
        "buatkan script",
        "jupyter notebook",
        "notebook python",
        "buat notebook",
        "coding python",
        "program python",
        "contoh kode python",
        "buatkan kode",
        "tuliskan kode",

        # Permintaan implementasi kode secara eksplisit
        "pandas code",
        "matplotlib code",
        "seaborn code",
    ]

    return any(signal in text for signal in signals)






def generate_python_notebook(
    prompt,
    dataframe=None,
    filename=None,
    history=None,
):
    import ast
    import re

    try:
        # ==================================================
        # 1. DETEKSI JENIS ANALISIS
        # ==================================================

        text_prompt = str(prompt).lower()

        analysis_type = "general"

        if any(x in text_prompt for x in [
            "rfm", "segmentasi pelanggan", "segmentasi customer",
            "customer segmentation"
        ]):
            analysis_type = "rfm"

        elif any(x in text_prompt for x in [
            "correlation", "korelasi", "analisis korelasi"
        ]):
            analysis_type = "correlation"

        elif any(x in text_prompt for x in [
            "outlier", "anomali", "deteksi pencilan"
        ]):
            analysis_type = "outlier"

        elif any(x in text_prompt for x in [
            "time series", "deret waktu", "analisis tren",
            "analisis trend", "forecasting", "peramalan"
        ]):
            analysis_type = "timeseries"

        elif any(x in text_prompt for x in [
            "clustering", "cluster", "pengelompokan data"
        ]):
            analysis_type = "clustering"

        elif any(x in text_prompt for x in [
            "statistik deskriptif", "descriptive statistics",
            "descriptive analysis"
        ]):
            analysis_type = "descriptive"

        # ==================================================
        # 2. INFORMASI DATASET
        # ==================================================

        if dataframe is None:
            schema_text = "Tidak ada dataset yang diunggah."
            sample_text = "Tidak ada sampel dataset."
        else:
            columns_info = []

            for column in dataframe.columns:
                columns_info.append({
                    "column": str(column),
                    "dtype": str(dataframe[column].dtype),
                    "non_null": int(dataframe[column].notna().sum()),
                    "unique": int(dataframe[column].nunique()),
                    "sample": str(
                        dataframe[column].dropna().head(3).tolist()
                    ),
                })

            schema_text = pd.DataFrame(
                columns_info
            ).to_string(index=False)

            sample_text = dataframe.head(3).to_string(
                index=False,
                max_cols=30,
                max_colwidth=40
            )

        # ==================================================
        # 3. ATURAN KHUSUS BERDASARKAN ANALISIS
        # ==================================================

        task_instructions = {
            "rfm": """
ANALISIS RFM

- Identifikasi Customer ID, tanggal transaksi, Order ID,
  dan nilai transaksi berdasarkan schema aktual.
- Gunakan data = df.copy(), jangan mengubah df asli.
- Konversi tanggal dengan errors='coerce'.
- Konversi nilai transaksi menjadi numerik.
- Buang hanya baris yang tidak valid untuk kebutuhan RFM.
- Reference date = tanggal transaksi maksimum + 1 hari.
- Recency dihitung dari transaksi TERAKHIR setiap pelanggan.
- Frequency = jumlah Order ID unik per pelanggan jika tersedia.
- Monetary = jumlah nilai transaksi per pelanggan.
- Buat satu baris RFM untuk setiap pelanggan.
- Buat skor kuartil 1-4 dengan penanganan nilai duplikat.
- Recency kecil harus memperoleh skor lebih tinggi.
- Frequency dan Monetary besar memperoleh skor lebih tinggi.
- Jangan menggunakan Series.apply() dengan fungsi yang
  mengharapkan seluruh Series jika yang diterima scalar.
- Buat segmentasi berdasarkan kombinasi skor R, F, M.
- Jangan sekadar menggabungkan skor menjadi label angka.
- Tampilkan distribusi jumlah dan persentase segmen.
- Tampilkan 10 pelanggan dengan Monetary tertinggi.
- Interpretasikan berdasarkan hasil perhitungan aktual.
""",

            "correlation": """
CORRELATION ANALYSIS

- Pilih seluruh kolom numerik secara otomatis.
- Identifikasi dan kecualikan kolom identifier yang tidak relevan.
- Pastikan minimal ada dua kolom numerik.
- Hitung korelasi Pearson.
- Tangani missing values dengan pairwise deletion
  atau metode yang sesuai.
- Jangan menghapus semua baris hanya karena satu nilai kosong.
- Gunakan matriks segitiga atas agar pasangan tidak duplikat.
- Hilangkan korelasi variabel dengan dirinya sendiri.
- Urutkan pasangan berdasarkan nilai absolut korelasi.
- Tampilkan lima pasangan korelasi terkuat.
- Buat heatmap.
- Jelaskan arah dan kekuatan korelasi berdasarkan nilai aktual.
- Jangan menyimpulkan hubungan sebab-akibat.
- Gunakan .items(), bukan .iteritems().
""",

            "outlier": """
OUTLIER DETECTION

- Identifikasi kolom numerik secara otomatis.
- Kecualikan identifier yang tidak relevan.
- Gunakan metode IQR dengan batas 1.5 * IQR.
- Hitung Q1, Q3, IQR, lower bound, upper bound.
- Hitung jumlah dan persentase outlier per kolom.
- Denominator persentase harus menggunakan jumlah
  nilai valid pada kolom tersebut.
- Urutkan ringkasan berdasarkan persentase outlier.
- Buat boxplot untuk kolom yang memiliki outlier.
- Identifikasi baris yang memiliki nilai outlier
  menggunakan mask yang benar.
- Tampilkan maksimal 10 baris dengan outlier terbanyak.
- Jangan menghapus outlier dari dataset asli.
- Interpretasikan hasil aktual.
""",

            "timeseries": """
TIME SERIES ANALYSIS

- Identifikasi kolom tanggal dan kolom target numerik
  berdasarkan schema dan karakteristik nilainya.
- Jangan mengasumsikan nama kolom Sales.
- Jangan mengasumsikan format tanggal tanpa memeriksa data.
- Gunakan data = df.copy().
- Konversi tanggal dengan errors='coerce'.
- Tangani tanggal tidak valid.
- Agregasikan target berdasarkan bulan secara kronologis.
- Tampilkan tabel hasil agregasi.
- Hitung perubahan Month-over-Month jika relevan.
- Identifikasi periode dengan nilai tertinggi dan terendah.
- Buat line chart.
- Interpretasikan tren berdasarkan keseluruhan periode,
  bukan hanya satu nilai positif atau negatif.
- Jangan membuat data contoh.
- Jangan menambahkan kesimpulan sebab-akibat tanpa bukti.
- Jangan menyimpan file kecuali diminta pengguna.
""",

            "descriptive": """
DESCRIPTIVE STATISTICS

- Tampilkan jumlah baris dan kolom.
- Tampilkan tipe data setiap kolom.
- Tampilkan missing values dan persentasenya.
- Tampilkan jumlah duplikasi.
- Identifikasi kolom numerik secara otomatis.
- Tampilkan mean, median, std, min, max, dan kuartil.
- Identifikasi kolom kategorikal.
- Tampilkan distribusi kategori yang relevan.
- Jangan membandingkan mean atau median antarvariabel
  yang memiliki skala atau satuan berbeda.
- Tangani dataset kosong dan kolom tanpa nilai valid.
- Buat interpretasi berdasarkan hasil aktual.
""",

            "clustering": """
CLUSTERING ANALYSIS

- Identifikasi fitur numerik yang relevan.
- Kecualikan identifier dan kolom yang tidak relevan.
- Tangani missing values.
- Lakukan scaling sebelum algoritma yang membutuhkan scaling.
- Gunakan K-Means dengan random_state.
- Tentukan jumlah cluster dengan metode yang sesuai,
  misalnya Elbow atau Silhouette Score.
- Pastikan jumlah cluster tidak melebihi jumlah sampel valid.
- Tampilkan ukuran dan persentase setiap cluster.
- Tampilkan karakteristik setiap cluster berdasarkan
  nilai aktual fitur.
- Buat visualisasi jika memungkinkan.
""",

            "general": """
ANALISIS PYTHON UMUM

- Pahami tujuan permintaan pengguna.
- Identifikasi kolom yang relevan dari schema aktual.
- Pilih metode analisis yang sesuai.
- Gunakan Pandas dan library lain jika diperlukan.
- Tangani missing values dan tipe data secara tepat.
- Tampilkan hasil perhitungan aktual.
- Buat visualisasi jika diminta atau memang relevan.
- Berikan interpretasi yang sesuai dengan hasil.
"""
        }

        specific_instruction = task_instructions[analysis_type]

        # ==================================================
        # 4. RIWAYAT PERCAKAPAN
        # ==================================================

        history_text = ""

        if history:
            recent_messages = history[-2:]

            history_parts = []

            for message in recent_messages:
                role = message.get("role", "user")
                content = str(message.get("content", ""))[:250]

                history_parts.append(
                    f"{role}: {content}"
                )

            history_text = "\n".join(history_parts)

        # ==================================================
        # 5. SYSTEM PROMPT DINAMIS
        # ==================================================

        system_prompt = f"""
Kamu adalah NOVA, AI Data Analyst dan Python Developer.

Tugasmu adalah membuat kode Python yang akurat,
lengkap, executable, dan sesuai dataset pengguna.

==================================================
ATURAN WAJIB
==================================================

1. Jika dataframe tersedia, gunakan dataframe bernama df.

2. DILARANG membuat dataset dummy, sample data,
   atau dataframe buatan untuk menggantikan dataset pengguna.

3. DILARANG menginisialisasi ulang atau menimpa variabel df.

4. DILARANG menggunakan:
   pd.read_csv()
   pd.read_excel()
   untuk membaca ulang dataset jika df sudah tersedia.

5. Gunakan data = df.copy() jika perlu melakukan transformasi.

6. Jangan mengubah dataframe df asli.

7. Gunakan hanya nama kolom yang terdapat dalam schema.

8. Identifikasi kolom berdasarkan nama, tipe data,
   dan contoh nilai aktual.

9. Jangan mengarang angka, hasil, atau kesimpulan.

10. Jangan menghapus seluruh baris menggunakan dropna()
    tanpa alasan yang jelas.

11. Periksa kemungkinan data kosong, nilai duplikat,
    tipe data tidak sesuai, dan dataset kosong.

12. Jika kolom wajib tidak tersedia, jelaskan masalahnya.
    Jangan mengganti kolom dengan kolom yang tidak sesuai.

13. Jangan mengklaim kode sudah dieksekusi.

14. Kode harus lengkap dan dapat dijalankan berurutan
    di Jupyter Notebook.

15. Gunakan bahasa Indonesia untuk penjelasan dan komentar.

16. Jangan menambahkan pembacaan file, penyimpanan file,
    atau proses yang tidak diminta pengguna.

==================================================
JENIS ANALISIS
==================================================

Jenis analisis yang terdeteksi: {analysis_type}

{specific_instruction}

==================================================
FORMAT OUTPUT
==================================================

1. Berikan judul analisis.
2. Jelaskan metode secara singkat.
3. Berikan kode Python lengkap dalam satu code block.
4. Pastikan semua variabel yang digunakan sudah didefinisikan.
5. Sertakan visualisasi jika diminta.
6. Buat interpretasi berdasarkan hasil aktual yang dihitung.
7. Jika kode belum dijalankan, jangan mengarang hasilnya.
8. Jangan memotong kode di tengah proses.

==================================================
INFORMASI DATASET
==================================================

Nama file:
{filename or "Tidak tersedia"}

Schema:
{schema_text}

Contoh data:
{sample_text}

Riwayat percakapan:
{history_text}
"""

        # ==================================================
        # 6. REQUEST KE OLLAMA
        # ==================================================

        start_time = time.perf_counter()

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                "stream": False,
                "keep_alive": KEEP_ALIVE,
                "options": {
                    **RUNNER_OPTIONS,
                    "temperature": 0.1,
                    "num_predict": 2200,
                },
            },
            timeout=300,
        )

        elapsed = time.perf_counter() - start_time

        response.raise_for_status()

        result = response.json()

        # ==================================================
        # 7. PERFORMANCE MONITORING
        # ==================================================

        total_duration = result.get("total_duration", 0) / 1e9
        load_duration = result.get("load_duration", 0) / 1e9
        prompt_duration = result.get("prompt_eval_duration", 0) / 1e9
        eval_duration = result.get("eval_duration", 0) / 1e9

        prompt_tokens = result.get("prompt_eval_count", 0)
        output_tokens = result.get("eval_count", 0)

        tokens_per_second = (
            output_tokens / eval_duration
            if eval_duration > 0 else 0
        )

        print("\n========== NOVA PERFORMANCE ==========")
        print(f"Analysis Type   : {analysis_type}")
        print(f"Total HTTP Time : {elapsed:.2f} seconds")
        print(f"Ollama Total    : {total_duration:.2f} seconds")
        print(f"Model Loading   : {load_duration:.2f} seconds")
        print(f"Prompt Eval     : {prompt_duration:.2f} seconds")
        print(f"Generation      : {eval_duration:.2f} seconds")
        print(f"Prompt Tokens   : {prompt_tokens}")
        print(f"Output Tokens   : {output_tokens}")
        print(f"Tokens / Second : {tokens_per_second:.2f}")
        print("======================================\n")

        generated_code = (
            result.get("message", {})
            .get("content", "")
            .strip()
        )

        if not generated_code:
            return "NOVA belum berhasil menghasilkan kode Python."

        # ==================================================
        # 8. VALIDASI KODE YANG DIHASILKAN
        # ==================================================

        code_blocks = re.findall(
            r"```(?:python)?\s*(.*?)```",
            generated_code,
            flags=re.IGNORECASE | re.DOTALL
        )

        code_to_check = "\n\n".join(code_blocks).strip() or generated_code

        try:
            tree = ast.parse(code_to_check)
        except SyntaxError as error:
            return (
                "NOVA menghasilkan kode Python yang tidak valid.\n"
                f"Baris terdeteksi: {error.lineno or '?'}"
            )

        def target_root_name(target):
            while isinstance(target, (ast.Attribute, ast.Subscript)):
                target = target.value
            return target.id if isinstance(target, ast.Name) else None

        # Validasi assignment dan modifikasi dataframe asli.
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = (
                    node.targets
                    if isinstance(node, ast.Assign)
                    else [node.target]
                )

                # Izinkan df = df.copy() karena membuat salinan.
                safe_copy_assignment = False
                if isinstance(node, ast.Assign):
                    value = node.value
                    safe_copy_assignment = (
                        isinstance(value, ast.Call)
                        and isinstance(value.func, ast.Attribute)
                        and value.func.attr == "copy"
                        and isinstance(value.func.value, ast.Name)
                        and value.func.value.id == "df"
                        and all(
                            isinstance(target, ast.Name)
                            and target.id == "df"
                            for target in targets
                        )
                    )

                for target in targets:
                    if target_root_name(target) == "df" and not safe_copy_assignment:
                        return (
                            "NOVA menghasilkan kode yang mencoba "
                            "mengubah dataframe asli `df`.\n"
                            f"Baris terdeteksi: {getattr(node, 'lineno', '?')}\n"
                            "Gunakan `data = df.copy()` dan lakukan "
                            "seluruh preprocessing pada `data`."
                        )

            # Deteksi operasi inplace=True atau metode mutasi langsung pada df.
            if isinstance(node, ast.Call):
                func = node.func
                if (
                    isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "df"
                ):
                    inplace_true = any(
                        keyword.arg == "inplace"
                        and isinstance(keyword.value, ast.Constant)
                        and keyword.value.value is True
                        for keyword in node.keywords
                    )
                    if inplace_true or func.attr in ["update", "insert", "pop"]:
                        return (
                            "NOVA menghasilkan kode yang mencoba "
                            "memodifikasi dataframe asli `df`.\n"
                            f"Baris terdeteksi: {getattr(node, 'lineno', '?')}\n"
                            "Gunakan `data = df.copy()`."
                        )

                # Larang pembacaan ulang file dataset.
                if (
                    isinstance(func, ast.Attribute)
                    and func.attr in ["read_csv", "read_excel"]
                ):
                    return (
                        "NOVA menghasilkan kode yang mencoba membaca "
                        "ulang CSV/Excel. Karena dataframe sudah tersedia, "
                        "gunakan `df` yang sudah ada."
                    )

        return generated_code

    except Exception as error:
        return f"Gagal menghasilkan kode analisis: {error}"


# ============================================================
# 4. COMPONENTS & RENDERING UTILITIES
# ============================================================

def render_user_message(content):
    safe_content = (
        content
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    st.markdown(
        f"""
        <div class="user-msg-container">
            <div class="user-msg-bubble">
                {safe_content}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_analytics_result(result, source_label, key_prefix="analytics"):
    if not result:
        return

    # ========================================================
    # 1. HANDLE ERROR STATE
    # ========================================================
    if not result.get("success"):
        st.error(
            f"❌ Execution failed at [{result.get('stage', 'Pipeline')}]: "
            f"{result.get('message', 'Unknown Error')}"
        )

        if result.get("sql"):
            with st.expander("🛠️ Debug Executed SQL"):
                st.code(result["sql"], language="sql")

        return

    data = result.get("data")

    if not isinstance(data, pd.DataFrame):
        return

    # ========================================================
    # 2. RESULT HEADER
    # ========================================================
    cols = st.columns([2, 1])

    with cols[0]:
        st.markdown(
            f"<span class='metric-badge'>SOURCE: {source_label.upper()}</span> "
            f"<span class='metric-badge'>ROWS: {result.get('row_count', len(data)):,}</span> "
            f"<span class='metric-badge'>TIME: {result.get('execution_time', 0)}s</span>",
            unsafe_allow_html=True
        )

    st.write("")

    if data.empty:
        st.info("Query executed successfully, but returned 0 rows matching criteria.")
        return

    # ========================================================
    # 3. RESULT TABS
    # ========================================================
    tab_vis, tab_data, tab_sql = st.tabs(
        [
            "📊 Visual Insights",
            "📋 Data Table",
            "💻 SQL Execution & Trace"
        ]
    )

    # ========================================================
    # TAB 1: SMART VISUALIZATION
    # ========================================================
    with tab_vis:

        # ----------------------------------------------------
        # COMPARISON VISUALIZATION
        # ----------------------------------------------------
        if result.get("comparison") and {
            "Kategori", "Nilai", "Kelompok"
        }.issubset(data.columns):

            fig = px.bar(
                data,
                x="Kategori",
                y="Nilai",
                color="Kelompok",
                barmode="group",
                title="Perbandingan Hasil Analisis",
                template="plotly_dark",
            )

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(
                    family="Plus Jakarta Sans",
                    color="#94A3B8"
                ),
                margin=dict(l=20, r=20, t=50, b=20),
                xaxis=dict(gridcolor="#1E293B"),
                yaxis=dict(gridcolor="#1E293B"),
                legend_title_text="Kelompok",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                key=f"{key_prefix}_comparison"
            )

        else:

            
            # ------------------------------------------------
            # DETECT COLUMN TYPES - DATE AWARE
            # ------------------------------------------------

            data = data.copy()

            date_cols = []

            date_keywords = [
                "date", "tanggal", "month", "bulan",
                "year", "tahun", "time", "waktu"
            ]

            # Detect and convert date columns
            for col in data.columns:

                col_name = str(col).lower()
                series = data[col]

                is_datetime = pd.api.types.is_datetime64_any_dtype(
                    series
                )

                looks_like_date = any(
                    word in col_name for word in date_keywords
                )

                if is_datetime:
                    date_cols.append(col)
                    continue

                if looks_like_date:

                    parsed = None

                    # Handle numeric timestamps
                    if pd.api.types.is_numeric_dtype(series):

                        median_value = series.dropna().abs().median()

                        if pd.isna(median_value):
                            continue

                        if median_value >= 1e17:
                            unit = "ns"
                        elif median_value >= 1e14:
                            unit = "us"
                        elif median_value >= 1e11:
                            unit = "ms"
                        else:
                            unit = "s"

                        parsed = pd.to_datetime(
                            series,
                            unit=unit,
                            errors="coerce"
                        )

                    else:
                        parsed = pd.to_datetime(
                            series,
                            errors="coerce"
                        )

                    valid_ratio = (
                        parsed.notna().sum() / max(len(series), 1)
                    )

                    if valid_ratio >= 0.5:
                        data[col] = parsed
                        date_cols.append(col)

            # Detect remaining numeric columns
            num_cols = [
                col for col in data.select_dtypes(
                    include="number"
                ).columns.tolist()
                if col not in date_cols
            ]

            # Detect categorical columns
            cat_cols = [
                col for col in data.select_dtypes(
                    include=["object", "category", "string"]
                ).columns.tolist()
                if col not in date_cols
            ]


            # ------------------------------------------------
            # CHART TYPE DETECTION FROM PROMPT
            # ------------------------------------------------
            prompt = str(
                result.get("prompt", "")
                or result.get("question", "")
                or result.get("user_prompt", "")
            ).lower()

            chart_options = [
                "Auto",
                "Bar Chart",
                "Horizontal Bar",
                "Line Chart",
                "Area Chart",
                "Pie Chart",
                "Donut Chart",
                "Scatter Plot",
                "Histogram",
                "Box Plot",
                "Heatmap",
            ]

            detected_chart = "Auto"

            if any(word in prompt for word in ["donut", "doughnut"]):
                detected_chart = "Donut Chart"

            elif any(word in prompt for word in ["pie chart", "diagram lingkaran"]):
                detected_chart = "Pie Chart"

            elif any(word in prompt for word in ["histogram", "distribusi"]):
                detected_chart = "Histogram"

            elif any(word in prompt for word in ["box plot", "boxplot"]):
                detected_chart = "Box Plot"

            elif any(word in prompt for word in ["heatmap", "heat map"]):
                detected_chart = "Heatmap"

            elif any(word in prompt for word in ["scatter", "korelasi", "correlation"]):
                detected_chart = "Scatter Plot"

            elif any(word in prompt for word in ["area chart", "area graph"]):
                detected_chart = "Area Chart"

            elif any(word in prompt for word in ["line chart", "grafik garis", "tren"]):
                detected_chart = "Line Chart"

            elif any(word in prompt for word in ["horizontal bar"]):
                detected_chart = "Horizontal Bar"

            elif any(word in prompt for word in ["bar chart", "diagram batang"]):
                detected_chart = "Bar Chart"

           
            # ------------------------------------------------
            # AUTO CHART SELECTION - IMPROVED
            # ------------------------------------------------

            if date_cols and num_cols:
                auto_chart = "Line Chart"

            elif cat_cols and num_cols:
                auto_chart = "Horizontal Bar"

            elif len(num_cols) >= 2:
                auto_chart = "Scatter Plot"

            elif len(num_cols) == 1:
                auto_chart = "Histogram"

            else:
                auto_chart = "Bar Chart"


            # ------------------------------------------------
            # CHART CONTROLS
            # ------------------------------------------------
            st.markdown("### 📈 Smart Visualization")

            control1, control2 = st.columns(2)

            with control1:
                selected_chart = st.selectbox(
                    "Visualization Type",
                    chart_options,
                    index=(
                        chart_options.index(detected_chart)
                        if detected_chart in chart_options
                        else 0
                    ),
                    key=f"{key_prefix}_chart_type"
                )

            if selected_chart == "Auto":
                selected_chart = auto_chart

            with control2:
                if num_cols:
                    default_metric = num_cols[0]

                    # Prefer metric mentioned in prompt
                    for col in num_cols:
                        if str(col).lower() in prompt:
                            default_metric = col
                            break

                    selected_metric = st.selectbox(
                        "Numeric Metric",
                        num_cols,
                        index=num_cols.index(default_metric),
                        key=f"{key_prefix}_metric"
                    )
                else:
                    selected_metric = None
                    st.selectbox(
                        "Numeric Metric",
                        ["No numeric column available"],
                        disabled=True,
                        key=f"{key_prefix}_metric_empty"
                    )

            # ------------------------------------------------
            # CATEGORY AND SECOND METRIC
            # ------------------------------------------------
            control3, control4 = st.columns(2)

            with control3:
                available_x = cat_cols + date_cols

                if available_x:
                    selected_x = st.selectbox(
                        "Category / X Axis",
                        available_x,
                        key=f"{key_prefix}_x_axis"
                    )
                else:
                    selected_x = None
                    st.caption("No category or date column available.")

            with control4:
                if len(num_cols) >= 2:
                    second_options = [
                        col for col in num_cols
                        if col != selected_metric
                    ]

                    selected_y = st.selectbox(
                        "Second Numeric Metric",
                        second_options,
                        key=f"{key_prefix}_y_axis"
                    )
                else:
                    selected_y = None
                    st.caption("Second metric is optional.")

            # ------------------------------------------------
            # GENERATE CHART
            # ------------------------------------------------
            try:

                fig = None

                if selected_chart in [
                    "Bar Chart",
                    "Horizontal Bar",
                    "Line Chart",
                    "Area Chart",
                    "Pie Chart",
                    "Donut Chart"
                ]:

                    if selected_x and selected_metric:

                        chart_df = (
                            data.groupby(
                                selected_x,
                                dropna=False,
                                as_index=False
                            )[selected_metric]
                            .sum()
                        )

                        if selected_chart in ["Bar Chart", "Horizontal Bar"]:
                            chart_df = chart_df.sort_values(
                                selected_metric,
                                ascending=False
                            ).head(20)

                            if selected_chart == "Bar Chart":
                                fig = px.bar(
                                    chart_df,
                                    x=selected_x,
                                    y=selected_metric,
                                    title=f"{selected_metric} by {selected_x}",
                                    template="plotly_dark",
                                    color=selected_metric,
                                    color_continuous_scale="Teal"
                                )
                            else:
                                fig = px.bar(
                                    chart_df,
                                    x=selected_metric,
                                    y=selected_x,
                                    orientation="h",
                                    title=f"{selected_metric} by {selected_x}",
                                    template="plotly_dark",
                                    color=selected_metric,
                                    color_continuous_scale="Teal"
                                )

                        elif selected_chart == "Line Chart":
                            chart_df = chart_df.sort_values(selected_x)

                            fig = px.line(
                                chart_df,
                                x=selected_x,
                                y=selected_metric,
                                markers=True,
                                title=f"{selected_metric} Trend",
                                template="plotly_dark"
                            )

                        elif selected_chart == "Area Chart":
                            chart_df = chart_df.sort_values(selected_x)

                            fig = px.area(
                                chart_df,
                                x=selected_x,
                                y=selected_metric,
                                title=f"{selected_metric} Trend",
                                template="plotly_dark"
                            )

                        elif selected_chart in ["Pie Chart", "Donut Chart"]:
                            chart_df = chart_df.sort_values(
                                selected_metric,
                                ascending=False
                            ).head(10)

                            fig = px.pie(
                                chart_df,
                                names=selected_x,
                                values=selected_metric,
                                hole=(
                                    0.5
                                    if selected_chart == "Donut Chart"
                                    else 0
                                ),
                                title=f"{selected_metric} Distribution",
                                template="plotly_dark"
                            )

                
                elif selected_chart == "Scatter Plot":

                    if selected_metric and selected_y:
                        fig = px.scatter(
                            data,
                            x=selected_metric,
                            y=selected_y,
                            title=f"{selected_metric} vs {selected_y}",
                            template="plotly_dark"
                        )


                elif selected_chart == "Histogram":

                    if selected_metric:
                        fig = px.histogram(
                            data,
                            x=selected_metric,
                            nbins=30,
                            title=f"Distribution of {selected_metric}",
                            template="plotly_dark"
                        )

                elif selected_chart == "Box Plot":

                    if selected_metric:
                        if selected_x:
                            fig = px.box(
                                data,
                                x=selected_x,
                                y=selected_metric,
                                title=f"{selected_metric} Distribution by {selected_x}",
                                template="plotly_dark"
                            )
                        else:
                            fig = px.box(
                                data,
                                y=selected_metric,
                                title=f"{selected_metric} Distribution",
                                template="plotly_dark"
                            )

                elif selected_chart == "Heatmap":

                    if len(num_cols) >= 2:
                        corr = data[num_cols].corr(numeric_only=True)

                        fig = px.imshow(
                            corr,
                            text_auto=".2f",
                            aspect="auto",
                            color_continuous_scale="RdBu_r",
                            zmin=-1,
                            zmax=1,
                            title="Numeric Correlation Heatmap",
                            template="plotly_dark"
                        )

                    else:
                        st.warning(
                            "Heatmap membutuhkan minimal dua kolom numerik."
                        )

                # ------------------------------------------------
                # DISPLAY CHART
                # ------------------------------------------------
                if fig is not None:

                    fig.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(
                            family="Plus Jakarta Sans",
                            color="#94A3B8"
                        ),
                        margin=dict(
                            l=30,
                            r=30,
                            t=60,
                            b=30
                        ),
                        xaxis=dict(
                            gridcolor="#1E293B"
                        ),
                        yaxis=dict(
                            gridcolor="#1E293B"
                        ),
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True,
                        key=f"{key_prefix}_smart_chart"
                    )

                else:
                    st.info(
                        f"Visualisasi {selected_chart} belum dapat dibuat. "
                        "Pastikan dataset memiliki kolom yang sesuai."
                    )

            except Exception as e:
                st.error(
                    f"Terjadi kesalahan saat membuat visualisasi: {e}"
                )

    # ========================================================
    # TAB 2: INTERACTIVE DATA TABLE
    # ========================================================
    with tab_data:

        st.dataframe(
            data,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "📥 Export Results as CSV",
            data=data.to_csv(index=False).encode("utf-8"),
            file_name=(
                f"nova_result_"
                f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            ),
            mime="text/csv",
            key=f"{key_prefix}_download",
        )

    # ========================================================
    # TAB 3: SQL CODE & GROUNDING TRACE
    # ========================================================
    with tab_sql:

        if result.get("sql"):
            st.markdown("**Generated SQL Code**")
            st.code(
                result["sql"],
                language="sql"
            )

        else:
            st.caption(
                "No direct SQL code generated for this dataset response."
            )





# ============================================================
# 5. SIDEBAR NAVIGATION & DATA SOURCE CONTROLS
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand-header">
            <div class="brand-badge">NV</div>
            <div>
                <div class="brand-title">NOVA Studio</div>
                <div class="brand-sub">Analytics Agent v2.5</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    # NEW CHAT
    if st.button(
        "➕ New Chat Session",
        use_container_width=True
    ):
        new_conversation()
        st.rerun()

    # RECENT CHATS
    st.markdown("##### 🕘 Recent Chats")

    recent_chats = list_conversations(limit=20)

    # Scrollable Recent Chats Container
    with st.container(height=240, border=False):

        if recent_chats:

            for chat in recent_chats:

                chat_id = chat["id"]
                chat_title = chat["title"] or "New Chat"

                label = (
                    f"● {chat_title}"
                    if chat_id == st.session_state.current_conversation_id
                    else f"　{chat_title}"
                )

                if st.button(
                    label,
                    key=f"open_chat_{chat_id}",
                    use_container_width=True,
                ):
                    restore_conversation(chat_id)
                    st.rerun()

        else:
            st.caption("Belum ada riwayat percakapan.")

    st.markdown(
        '<div style="border-top: 1px solid #1E293B; margin: 1.2rem 0;"></div>',
        unsafe_allow_html=True
    )

    # DATA SOURCE SELECTION
    st.markdown("##### 🗄️ Active Data Source")

    source = st.radio(
        "Data Source Selection",
        [
            "General Conversation",
            "SQL Server · OlistAnalytics",
            "Upload Excel / CSV",
        ],
        label_visibility="collapsed",
        key="source_choice",
    )

    update_conversation(
        st.session_state.current_conversation_id,
        source=source,
    )

    # DYNAMIC UPLOAD CONTROLS
    if source == "Upload Excel / CSV":

        st.write("")

        uploaded_file = st.file_uploader(
            "Choose file (.csv, .xlsx)",
            type=["csv", "xlsx", "xls"],
        )

        if uploaded_file is not None:

            file_bytes = uploaded_file.getvalue()
            file_hash = hashlib.md5(file_bytes).hexdigest()

            try:
                sheets = get_excel_sheets(
                    file_bytes,
                    uploaded_file.name
                )

                selected_sheet = None

                if sheets:
                    selected_sheet = st.selectbox(
                        "Worksheet",
                        sheets
                    )

                df = read_uploaded_file(
                    file_bytes,
                    uploaded_file.name,
                    selected_sheet
                )

                sheet_key = selected_sheet or "default"
                profile_key = f"{file_hash}_{sheet_key}"

                st.session_state.uploaded_df = df
                st.session_state.uploaded_filename = uploaded_file.name
                st.session_state.uploaded_sheet = selected_sheet

                if st.session_state.uploaded_file_hash != profile_key:

                    with st.spinner(
                        "NOVA sedang melakukan dataset profiling..."
                    ):
                        profile = profile_uploaded_dataset(df)

                    st.session_state.uploaded_profile = profile
                    st.session_state.uploaded_file_hash = profile_key

                st.success(
                    f"Loaded {len(df):,} rows × {len(df.columns)} cols"
                )

                with st.expander("🔍 Schema Preview"):
                    st.dataframe(
                        df.head(5),
                        use_container_width=True
                    )

            except Exception as e:
                st.error(f"Error parsing dataset: {e}")

        elif st.session_state.uploaded_df is not None:

            st.info(
                f"📁 Active: {st.session_state.uploaded_filename}"
            )

            if st.button(
                "🗑️ Detach Dataset",
                use_container_width=True
            ):
                st.session_state.uploaded_df = None
                st.session_state.uploaded_filename = None
                st.session_state.uploaded_sheet = None
                st.session_state.uploaded_profile = None
                st.session_state.uploaded_file_hash = None
                st.rerun()

    st.markdown(
        '<div style="border-top: 1px solid #1E293B; margin: 1.2rem 0;"></div>',
        unsafe_allow_html=True
    )

    # SYSTEM STATUS
    st.markdown("##### ⚙️ System Engine")

    st.markdown(
        """
        <div class="status-card">
            <div style="font-size: 0.85rem; font-weight: 700; color: #F8FAFC; margin-bottom: 4px;">
                <span class="status-indicator"></span> Ollama / Qwen 2.5
            </div>
            <div style="font-size: 0.75rem; color: #94A3B8;">
                Context: Grounded Business Rules<br>
                Memory: Session Memory Active
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# Pastikan source tersedia untuk bagian aplikasi lainnya
source = st.session_state.get(
    "source_choice",
    "General Conversation"
)




# ============================================================
# NOVA AUTOMATIC DATASET PROFILING DISPLAY
# ============================================================

def render_dataset_profile(profile, dataframe):

    if not profile or not profile.get("success"):
        return

    st.markdown("## 📊 Automatic Dataset Profiling")

    st.caption(
        "NOVA secara otomatis memeriksa struktur, kualitas, "
        "dan karakteristik dataset."
    )

    total_rows = len(dataframe)
    total_columns = len(dataframe.columns)
    total_missing = int(dataframe.isna().sum().sum())
    duplicate_count = int(dataframe.duplicated().sum())

    memory_mb = dataframe.memory_usage(
        deep=True
    ).sum() / (1024 ** 2)

    # DATASET OVERVIEW
    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Total Rows", f"{total_rows:,}")
    col2.metric("Total Columns", f"{total_columns:,}")
    col3.metric("Missing Values", f"{total_missing:,}")
    col4.metric("Duplicates", f"{duplicate_count:,}")
    col5.metric("Memory Usage", f"{memory_mb:.2f} MB")

    st.divider()

    # COLUMN CLASSIFICATION
    st.markdown("### Column Classification")

    column_profiles = profile.get("columns", [])

    classification_df = pd.DataFrame([
        {
            "Column": item.get("column"),
            "Data Type": item.get("dtype"),
            "Classification": item.get("column_type"),
            "Non-Null": item.get("non_null_count"),
            "Missing": item.get("missing_count"),
            "Unique Values": item.get("unique_values"),
        }
        for item in column_profiles
    ])

    st.dataframe(
        classification_df,
        use_container_width=True,
        hide_index=True
    )

    # AUTOMATIC FINDINGS
    st.markdown("### NOVA Automatic Findings")

    findings = profile.get("findings", [])

    if findings:
        for finding in findings:
            st.markdown(f"- {finding}")
    else:
        st.info("Belum ada temuan otomatis.")

    # STATISTICAL SUMMARY
    numeric_summary = profile.get("numeric_summary", {})

    if numeric_summary:
        st.markdown("### Statistical Summary")

        numeric_df = pd.DataFrame(
            numeric_summary
        ).T

        numeric_df.index.name = "Column"

        st.dataframe(
            numeric_df,
            use_container_width=True
        )

    # DATA QUALITY DETAILS
    with st.expander("🔎 Detailed Data Quality Analysis"):

        missing_by_column = dataframe.isna().sum()

        missing_df = pd.DataFrame({
            "Column": missing_by_column.index,
            "Missing Values": missing_by_column.values,
            "Missing Percentage": (
                missing_by_column.values / max(total_rows, 1) * 100
            ).round(2)
        })

        missing_df = missing_df[
            missing_df["Missing Values"] > 0
        ]

        if missing_df.empty:
            st.success("Tidak ditemukan missing values.")
        else:
            st.dataframe(
                missing_df,
                use_container_width=True,
                hide_index=True
            )

        st.write(f"Duplicate rows: **{duplicate_count:,}**")
        st.write(f"Memory usage: **{memory_mb:.2f} MB**")


# Tampilkan profiling ketika dataset aktif
if (
    source == "Upload Excel / CSV"
    and st.session_state.uploaded_df is not None
    and st.session_state.uploaded_profile is not None
):

    render_dataset_profile(
        st.session_state.uploaded_profile,
        st.session_state.uploaded_df
    )

    st.divider()


# ============================================================
# 6. MAIN CHAT AREA & WELCOME SCREEN
# ============================================================

if not st.session_state.messages:
    st.markdown(
        """
        <div class="welcome-hero">
            <h1>What dataset insight are we unlocking today?</h1>
            <p>NOVA translates complex relational queries into instant business intelligence and visualization.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    cards = [
        (
            "💬 General Chat & Concepts",
            "Ask metrics logic, analytics theory, Python/Pandas workflows, or general questions.",
        ),
        (
            "📊 SQL Relational Engine",
            "Query Olist E-Commerce DB (orders, RFM, delivery SLAs, seller revenue) in plain English.",
        ),
        (
            "📁 Custom Dataset Agent",
            "Upload any CSV or Excel file to analyze trends, aggregations, and stockouts on the fly.",
        ),
    ]

    for col, (title, description) in zip([col1, col2, col3], cards):
        with col:
            st.markdown(
                f"""
                <div class="quick-card">
                    <div class="quick-card-title">{title}</div>
                    <div class="quick-card-desc">{description}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    st.write("")

    st.markdown("<div style='text-align: center; color: #64748B; font-size: 0.8rem; font-weight: 700; letter-spacing: 1px;'>TRY STARTER PROMPTS</div>", unsafe_allow_html=True)
    st.write("")

    suggestions = [
        "Top 10 product categories by total revenue?",
        "Summary of delivery lead times & delays per state.",
        "What is the average order value (AOV) by payment type?",
    ]

    cols = st.columns(3)
    for i, (col, suggestion) in enumerate(zip(cols, suggestions)):
        with col:
            if st.button(f"✨ {suggestion}", key=f"sugg_{i}", use_container_width=True):
                st.session_state.pending_prompt = suggestion
                st.rerun()


# ============================================================
# 7. CONVERSATION RENDERER
# ============================================================

for message_index, message in enumerate(st.session_state.messages):
    if message["role"] == "user":
        render_user_message(message["content"])
    else:
        with st.container(border=True):

            st.markdown(ASSISTANT_HEADER_HTML, unsafe_allow_html=True)

            st.markdown(message["content"])

            if message.get("result"):
                render_analytics_result(
                    message["result"],
                    message.get("source_label", "Dataset"),
                    key_prefix=f"history_{message_index}"
                )
      

# ============================================================
# NOVA FOLLOW-UP ANALYTICS HELPERS
# ============================================================

def refers_to_previous_result(prompt):
    text = prompt.lower().strip()

    signals = [
        "hasil sebelumnya",
        "hasil yang sebelumnya",
        "hasil tadi",
        "hasil yang tadi",
        "hasil analisis sebelumnya",
        "hasil analisis tadi",
        "analisis sebelumnya",
        "analisis tadi",
        "data sebelumnya",
        "data tadi",
        "data tersebut",
        "hasil tersebut",
        "grafik sebelumnya",
        "chart sebelumnya",
    ]

    return any(signal in text for signal in signals)


def is_chart_request(prompt):
    text = prompt.lower().strip()

    signals = [
        "histogram",
        "bar chart",
        "horizontal bar",
        "line chart",
        "area chart",
        "pie chart",
        "donut chart",
        "scatter plot",
        "box plot",
        "heatmap",
        "buat grafik",
        "buatkan grafik",
        "buat chart",
        "buatkan chart",
        "tampilkan grafik",
        "tampilkan chart",
        "visualisasikan",
        "visualisasi",
        "plot",
        "diagram",
    ]

    return any(signal in text for signal in signals)


def is_visualization_request(prompt):
    """
    Hanya True jika pengguna meminta visualisasi
    dari hasil analisis yang sudah ada.
    """

    text = prompt.lower().strip()

    visualization_signals = [
        "visualisasikan",
        "buat grafik",
        "buatkan grafik",
        "buat chart",
        "buatkan chart",
        "tampilkan grafik",
        "tampilkan chart",
        "plot",
        "diagram",
    ]

    return (
        refers_to_previous_result(prompt)
        and any(signal in text for signal in visualization_signals)
    )


def is_sort_request(prompt):
    """
    Sorting hanya menjadi follow-up jika pengguna
    secara eksplisit merujuk hasil sebelumnya.
    """

    text = prompt.lower().strip()

    sort_signals = [
        "urutkan",
        "urutin",
        "ranking",
        "rangking",
        "sortir",
        "sort",
        "ascending",
        "descending",
    ]

    return (
        refers_to_previous_result(prompt)
        and any(signal in text for signal in sort_signals)
    )


def is_comparison_request(prompt):
    text = prompt.lower().strip()

    historical_signals = [
        "hasil analisis sebelumnya",
        "hasil analisis terdahulu",
        "hasil sebelumnya",
        "hasil yang sebelumnya",
        "hasil yang tadi",
        "analisis sebelumnya",
        "analisis terdahulu",
        "analisis tadi",
        "dua hasil analisis",
        "kedua hasil analisis",
        "hasil analisis pertama dan kedua",
        "bandingkan hasil pertama dan kedua",
        "bandingkan kedua hasil",
        "bandingkan dengan analisis tadi",
        "bandingkan dengan analisis sebelumnya",
        "bandingkan dengan hasil sebelumnya",
        "compare previous results",
        "compare previous analysis",
    ]

    return any(signal in text for signal in historical_signals)


def get_recent_dataset_results(messages, source_label, limit=2):
    collected = []
    current_question = ""

    for message in messages:

        if message.get("role") == "user":
            current_question = message.get("content", "")

        elif message.get("role") == "assistant":

            result = message.get("result")

            if not isinstance(result, dict):
                continue

            if not result.get("success"):
                continue

            if result.get("comparison"):
                continue

            data = result.get("data")

            if not isinstance(data, pd.DataFrame) or data.empty:
                continue

            if message.get("source_label") != source_label:
                continue

            collected.append({
                "question": current_question,
                "result": result,
                "data": data.copy()
            })

    return collected[-limit:]


def get_latest_dataset_result(messages, source_label):

    for message in reversed(messages):

        if message.get("role") != "assistant":
            continue

        if message.get("source_label") != source_label:
            continue

        result = message.get("result")

        if not isinstance(result, dict):
            continue

        if not result.get("success"):
            continue

        data = result.get("data")

        if isinstance(data, pd.DataFrame) and not data.empty:
            return result

    return None


def build_sorted_followup_result(messages, source_label, prompt):

    previous_result = get_latest_dataset_result(
        messages,
        source_label
    )

    if previous_result is None:
        return None

    previous_data = previous_result.get("data")

    if not isinstance(previous_data, pd.DataFrame):
        return None

    if previous_data.empty:
        return None

    numeric_columns = previous_data.select_dtypes(
        include="number"
    ).columns.tolist()

    if not numeric_columns:
        return None

    sort_column = numeric_columns[0]

    text_prompt = prompt.lower()

    ascending = any(
        phrase in text_prompt
        for phrase in [
            "terendah",
            "terkecil",
            "ascending",
            "terkecil dulu",
        ]
    )

    sorted_data = previous_data.copy().sort_values(
        by=sort_column,
        ascending=ascending
    ).reset_index(drop=True)

    new_result = previous_result.copy()
    new_result["data"] = sorted_data
    new_result["comparison"] = False
    new_result["row_count"] = len(sorted_data)
    new_result["execution_time"] = 0

    direction = (
        "terendah hingga tertinggi"
        if ascending
        else "tertinggi hingga terendah"
    )

    new_result["insight"] = (
        f"Data berhasil diurutkan berdasarkan {sort_column}, "
        f"dari {direction}."
    )

    return new_result


def build_comparison_result(messages, source_label):

    previous_results = get_recent_dataset_results(
        messages,
        source_label,
        limit=2
    )

    if len(previous_results) < 2:
        return {
            "success": False,
            "stage": "Conversation Memory",
            "message": (
                "Belum ada dua hasil analisis yang berhasil "
                "untuk dibandingkan."
            ),
            "data": None,
            "sql": None,
            "insight": None
        }

    first = previous_results[0]
    second = previous_results[1]

    df1 = first["data"]
    df2 = second["data"]

    cat1 = df1.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    cat2 = df2.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    num1 = df1.select_dtypes(
        include="number"
    ).columns.tolist()

    num2 = df2.select_dtypes(
        include="number"
    ).columns.tolist()

    if not cat1 or not cat2 or not num1 or not num2:
        return {
            "success": False,
            "stage": "Comparison",
            "message": (
                "Hasil analisis harus memiliki kolom kategori "
                "dan minimal satu kolom numerik."
            ),
            "data": None,
            "sql": None,
            "insight": None
        }

    first_data = df1[[cat1[0], num1[0]]].copy()
    second_data = df2[[cat2[0], num2[0]]].copy()

    first_data.columns = ["Kategori", "Nilai"]
    second_data.columns = ["Kategori", "Nilai"]

    first_data["Kelompok"] = (
        first["question"][:55] or "Analisis pertama"
    )

    second_data["Kelompok"] = (
        second["question"][:55] or "Analisis kedua"
    )

    comparison_df = pd.concat(
        [first_data, second_data],
        ignore_index=True
    )

    comparison_df["Nilai"] = pd.to_numeric(
        comparison_df["Nilai"],
        errors="coerce"
    )

    comparison_df = comparison_df.dropna(
        subset=["Kategori", "Nilai"]
    )

    if comparison_df.empty:
        return {
            "success": False,
            "stage": "Comparison",
            "message": "Tidak ada data valid untuk dibandingkan.",
            "data": None,
            "sql": None,
            "insight": None
        }

    return {
        "success": True,
        "stage": "Completed",
        "message": "Perbandingan hasil analisis berhasil dibuat.",
        "data": comparison_df,
        "sql": None,
        "insight": (
            "Berikut perbandingan dua hasil analisis sebelumnya."
        ),
        "row_count": len(comparison_df),
        "execution_time": 0,
        "comparison": True
    }






# ============================================================
# 8. INPUT HANDLER & SMART AGENT ROUTING
# ============================================================

def is_histogram_request(prompt):
    text = str(prompt).lower().strip()

    signals = [
        "histogram",
        "distribusi",
        "distribution",
    ]

    return any(signal in text for signal in signals)


def build_raw_histogram_result(dataframe, prompt):
    """
    Membuat hasil histogram langsung dari dataset asli.
    Tidak menggunakan hasil agregasi Analytics Agent.
    """

    if not isinstance(dataframe, pd.DataFrame) or dataframe.empty:
        return {
            "success": False,
            "stage": "Histogram",
            "message": "Dataset kosong atau tidak tersedia.",
            "data": None,
            "prompt": prompt,
        }

    raw_data = dataframe.copy()

    numeric_columns = raw_data.select_dtypes(
        include="number"
    ).columns.tolist()

    if not numeric_columns:
        return {
            "success": False,
            "stage": "Histogram",
            "message": (
                "Histogram membutuhkan minimal satu kolom numerik."
            ),
            "data": None,
            "prompt": prompt,
        }

    # Cari kolom numerik yang disebut pengguna.
    prompt_lower = str(prompt).lower()

    selected_metric = None

    for column in numeric_columns:
        if str(column).lower() in prompt_lower:
            selected_metric = column
            break

    # Jika tidak disebutkan, gunakan kolom numerik pertama.
    if selected_metric is None:
        selected_metric = numeric_columns[0]

    valid_values = pd.to_numeric(
        raw_data[selected_metric],
        errors="coerce"
    ).dropna()

    if valid_values.empty:
        return {
            "success": False,
            "stage": "Histogram",
            "message": (
                f"Kolom {selected_metric} tidak memiliki "
                "nilai numerik yang valid."
            ),
            "data": None,
            "prompt": prompt,
        }

    return {
        "success": True,
        "stage": "Completed",
        "message": "Histogram berhasil disiapkan dari dataset asli.",
        "data": raw_data,
        "row_count": len(raw_data),
        "execution_time": 0,
        "insight": (
            f"Histogram distribusi {selected_metric} dibuat "
            f"menggunakan dataset asli. "
            f"Jumlah baris dataset: {len(raw_data):,}. "
            f"Jumlah nilai valid pada {selected_metric}: "
            f"{len(valid_values):,}."
        ),
        "prompt": prompt,
        "chart_metric": str(selected_metric),
        "comparison": False,
    }


prompt = st.chat_input("Message NOVA...")

if not prompt and st.session_state.get("pending_prompt"):
    prompt = st.session_state.pop("pending_prompt")


if prompt:

    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
    })

    save_message(
        conversation_id=st.session_state.current_conversation_id,
        role="user",
        content=prompt,
    )

    render_user_message(prompt)

    result = None
    source_label = ""
    reply = ""

    with st.spinner("NOVA is thinking..."):

        try:

            conversation_history = st.session_state.messages[:-1]

            # ------------------------------------------------
            # PRIORITY 1: PYTHON / JUPYTER CODE REQUEST
            # ------------------------------------------------

            if is_python_code_request(prompt):

                if source == "Upload Excel / CSV":

                    dataframe = st.session_state.uploaded_df

                    if dataframe is None:

                        reply = (
                            "Upload file CSV atau Excel terlebih dahulu "
                            "melalui sidebar sebelum membuat kode Python "
                            "berdasarkan dataset."
                        )

                    else:

                        filename = (
                            st.session_state.uploaded_filename
                            or "uploaded_dataset.csv"
                        )

                        reply = generate_python_notebook(
                            prompt=prompt,
                            dataframe=dataframe,
                            filename=filename,
                            history=conversation_history,
                        )

                else:

                    reply = chat_general(
                        prompt,
                        conversation_history,
                    )


            # ------------------------------------------------
            # PRIORITY 2: UPLOADED DATASET
            # ------------------------------------------------

            elif source == "Upload Excel / CSV":

                source_label = (
                    st.session_state.uploaded_filename
                    or "Uploaded Dataset"
                )

                dataframe = st.session_state.uploaded_df

                if dataframe is None:

                    reply = (
                        "Upload file CSV atau Excel terlebih dahulu "
                        "melalui sidebar."
                    )

                # ------------------------------------------------
                # HISTOGRAM: GUNAKAN DATASET ASLI
                # ------------------------------------------------

                elif is_histogram_request(prompt):

                    result = build_raw_histogram_result(
                        dataframe,
                        prompt
                    )

                    if result.get("success"):

                        reply = result["insight"]

                    else:

                        reply = result.get(
                            "message",
                            "Histogram tidak dapat dibuat."
                        )


                # ------------------------------------------------
                # COMPARISON FOLLOW-UP
                # ------------------------------------------------

                elif is_comparison_request(prompt):

                    result = build_comparison_result(
                        conversation_history,
                        source_label
                    )

                    if result["success"]:
                        reply = result["insight"]
                    else:
                        reply = result["message"]


                # ------------------------------------------------
                # SORT FOLLOW-UP
                # ------------------------------------------------

                elif is_sort_request(prompt):

                    result = build_sorted_followup_result(
                        conversation_history,
                        source_label,
                        prompt
                    )

                    if result is not None:

                        result["prompt"] = prompt
                        reply = result["insight"]

                    else:

                        reply = (
                            "Belum ada hasil analisis sebelumnya "
                            "yang memiliki kolom numerik untuk "
                            "diurutkan. Silakan lakukan analisis "
                            "terlebih dahulu."
                        )


                # ------------------------------------------------
                # VISUALIZATION FOLLOW-UP
                # ------------------------------------------------

                elif is_visualization_request(prompt):

                    result = get_latest_dataset_result(
                        conversation_history,
                        source_label
                    )

                    if result is not None:

                        result = result.copy()
                        result["prompt"] = prompt

                        reply = (
                            "Berikut visualisasi berdasarkan "
                            "hasil analisis sebelumnya."
                        )

                    else:

                        reply = (
                            "Belum ada hasil analisis yang bisa "
                            "divisualisasikan. Silakan lakukan "
                            "analisis dataset terlebih dahulu."
                        )


                # ------------------------------------------------
                # NEW ANALYTICS / GENERAL CONVERSATION
                # ------------------------------------------------

                else:

                    if is_chart_request(prompt):

                        intent = "analytics"

                    else:

                        intent = detect_intent(
                            prompt,
                            conversation_history,
                            source,
                            columns=list(dataframe.columns)
                        )


                    if intent == "analytics":

                        analytics_question = resolve_analytics_question(
                            question=prompt,
                            history=conversation_history,
                            source=source
                        )

                        result = ask_dataset_agent(
                            analytics_question,
                            dataframe
                        )

                        if isinstance(result, dict):
                            result["prompt"] = prompt

                        reply = build_analytics_reply(result)

                    else:

                        reply = chat_general(
                            prompt,
                            conversation_history
                        )


            # ------------------------------------------------
            # PRIORITY 3: SQL SERVER
            # ------------------------------------------------

            elif source == "SQL Server · OlistAnalytics":

                total_start = time.perf_counter()

                # --------------------------------------------
                # DETECT INTENT
                # --------------------------------------------

                step_start = time.perf_counter()

                if is_chart_request(prompt):

                    intent = "analytics"

                else:

                    intent = detect_intent(
                        prompt,
                        conversation_history,
                        source
                    )

                print(
                    f"[NOVA SPEED] Detect Intent: "
                    f"{time.perf_counter() - step_start:.2f}s"
                )


                # --------------------------------------------
                # ANALYTICS AGENT
                # --------------------------------------------

                if intent == "analytics":

                    step_start = time.perf_counter()

                    analytics_question = resolve_analytics_question(
                        question=prompt,
                        history=conversation_history,
                        source=source
                    )

                    print(
                        f"[NOVA SPEED] Resolve Question: "
                        f"{time.perf_counter() - step_start:.2f}s"
                    )

                    step_start = time.perf_counter()

                    result = ask_analytics_agent(
                        analytics_question
                    )

                    print(
                        f"[NOVA SPEED] Analytics Agent: "
                        f"{time.perf_counter() - step_start:.2f}s"
                    )

                    source_label = "SQL Server · OlistAnalytics"

                    if isinstance(result, dict):
                        result["prompt"] = prompt

                    reply = build_analytics_reply(result)


                # --------------------------------------------
                # GENERAL CONVERSATION
                # --------------------------------------------

                else:

                    reply = chat_general(
                        prompt,
                        conversation_history
                    )

                print(
                    f"[NOVA SPEED] Total SQL Branch: "
                    f"{time.perf_counter() - total_start:.2f}s"
                )


            # ------------------------------------------------
            # PRIORITY 4: GENERAL CONVERSATION
            # ------------------------------------------------

            else:

                reply = chat_general(
                    prompt,
                    conversation_history
                )


            # ------------------------------------------------
            # RENDER ASSISTANT RESPONSE
            # ------------------------------------------------

            with st.container(border=True):

                st.markdown(ASSISTANT_HEADER_HTML, unsafe_allow_html=True)

                st.markdown(reply)

                if result:

                    render_analytics_result(
                        result,
                        source_label or source,
                        key_prefix="current_response"
                    )


            # ------------------------------------------------
            # SAVE CONVERSATION
            # ------------------------------------------------

            st.session_state.messages.append({
                "role": "assistant",
                "content": reply,
                "result": result,
                "source_label": source_label,
            })

            save_message(
                conversation_id=st.session_state.current_conversation_id,
                role="assistant",
                content=reply,
                source_label=source_label,
                result=result,
            )

            st.rerun()


        except Exception as error:

            error_msg = (
                f"Terjadi kesalahan saat memproses permintaan: {error}"
            )

            st.error(error_msg)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_msg,
            })

            save_message(
                conversation_id=st.session_state.current_conversation_id,
                role="assistant",
                content=error_msg,
            )