from __future__ import annotations

import re
import requests
import pandas as pd

from ollama_client import chat as _shared_chat

MODEL_NAME = "qwen2.5:7b"
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_TIMEOUT = 240
MAX_HISTORY_MESSAGES = 6
MAX_HISTORY_CHARS = 4000

SYSTEM_PROMPT = """
Kamu adalah NOVA, AI assistant yang ramah, jelas, dan membantu.

Aturan utama:
- Jawab dalam bahasa Indonesia kecuali pengguna memakai bahasa lain atau meminta bahasa tertentu.
- Bantu percakapan umum, menjelaskan konsep, brainstorming, dan pekerjaan.
- Gunakan konteks percakapan sebelumnya jika relevan.
- Jangan mengaku telah mengakses internet, file, atau database jika belum dilakukan melalui tool.
- Jika pengguna meminta analisis data tetapi belum ada sumber data yang tersedia, jelaskan dengan singkat.
- Jangan mengarang angka atau hasil analisis yang tidak tersedia dalam konteks.
- Jika tidak tahu, katakan dengan jujur.
"""


ANALYTICS_TERMS = (
    "analisis", "analisa", "analyze", "analysis",
    "dataset", "data saya", "data ini", "data tersebut",
    "penjualan", "sales", "revenue", "omzet",
    "produk", "product", "kategori", "category",
    "order", "pesanan", "transaksi", "transaction",
    "seller", "penjual", "delivery", "pengiriman",
    "review score", "rating", "rata-rata", "average",
    "tertinggi", "terendah", "top 10", "top 5",
    "group by", "sql", "visualisasi", "visualisasi data",
    "grafik", "chart", "dashboard",
    "berapa banyak", "berapa jumlah", "jumlah transaksi",
    "total revenue", "total sales", "total penjualan",
    "per bulan", "per tahun", "per kategori", "per wilayah",
    "berdasarkan kategori", "berdasarkan wilayah",
)

FOLLOW_UP_TERMS = (
    "itu", "tersebut", "tadi", "sebelumnya",
    "bandingkan", "dibandingkan", "perbandingan",
    "lebih tinggi", "lebih rendah", "paling tinggi",
    "paling rendah", "terbesar", "terkecil",
    "urutkan", "ranking", "rangking",
    "filter", "saring", "kelompokkan",
    "kenapa", "mengapa", "alasannya",
    "jelaskan", "detailnya", "rinciannya",
    "bagaimana dengan", "kalau", "lalu",
    "selanjutnya", "berikutnya",
    "yang tertinggi", "yang terendah",
    "bulan sebelumnya", "tahun sebelumnya",
    "dibanding bulan", "dibanding tahun",
    "buatkan grafik", "buat grafik",
    "visualisasikan", "tampilkan",
)


def _ollama_chat(
    messages: list[dict],
    timeout: int = OLLAMA_TIMEOUT,
    temperature: float = 0.4,
    num_predict: int = 1500,
) -> str:
    return _shared_chat(
        messages,
        temperature=temperature,
        num_predict=num_predict,
        timeout=timeout,
        label="assistant_core",
    )


def _clean_text(value, max_chars: int = 3000) -> str:
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return str(value).strip()[:max_chars]



def _extract_result_context(result) -> str:
    """
    Mengambil konteks penting dari hasil analytics sebelumnya.
    Tidak memasukkan seluruh DataFrame ke prompt agar tetap efisien.
    """
    if not isinstance(result, dict):
        return ""

    parts = []

    insight = result.get("insight")
    if insight:
        parts.append(
            f"Insight sebelumnya:\n{_clean_text(insight, 2500)}"
        )

    sql = (
        result.get("sql")
        or result.get("generated_sql")
        or result.get("query")
    )
    if sql:
        parts.append(
            f"SQL sebelumnya:\n{_clean_text(sql, 2000)}"
        )

    dataframe = None

    for key in ("data", "dataframe", "result_df", "result", "df"):
        candidate = result.get(key)

        if isinstance(candidate, pd.DataFrame):
            dataframe = candidate
            break

    if dataframe is None:
        return "\n\n".join(parts)

    parts.append(
        f"Kolom hasil: {', '.join(map(str, dataframe.columns))}"
    )
    parts.append(f"Jumlah baris hasil: {len(dataframe)}")

    if dataframe.empty:
        parts.append("Hasil analisis tidak memiliki baris data.")
        return "\n\n".join(parts)

    # Preview data untuk memberikan gambaran hasil analisis.
    preview = dataframe.head(5).to_string(index=False)
    parts.append(f"Preview hasil:\n{preview[:2500]}")

    # Informasi kategori agar NOVA bisa memahami nilai
    # yang mungkin tidak muncul pada preview lima baris.
    categorical_columns = dataframe.select_dtypes(
        include=["object", "category", "string"]
    ).columns

    for column in categorical_columns[:5]:
        values = (
            dataframe[column]
            .dropna()
            .astype(str)
            .value_counts()
            .head(10)
            .index
            .tolist()
        )

        if values:
            parts.append(
                f"Nilai penting pada kolom {column}: "
                f"{', '.join(values)}"
            )

    # Ringkasan numerik untuk membantu follow-up metrik.
    numeric_columns = dataframe.select_dtypes(
        include="number"
    ).columns

    for column in numeric_columns[:8]:
        series = dataframe[column].dropna()

        if not series.empty:
            parts.append(
                f"Statistik {column}: "
                f"minimum={series.min()}, "
                f"maksimum={series.max()}, "
                f"rata-rata={series.mean():.4f}"
            )

    return "\n\n".join(parts)



def _build_history_context(history: list[dict] | None) -> str:
    """
    Membuat ringkasan konteks percakapan dari pesan sebelumnya,
    termasuk insight dan hasil analytics terstruktur.
    """
    if not history:
        return "Belum ada konteks percakapan sebelumnya."

    context_parts = []

    for item in history[-MAX_HISTORY_MESSAGES:]:
        if not isinstance(item, dict):
            continue

        role = item.get("role")
        content = _clean_text(item.get("content"), 2500)

        if role not in ("user", "assistant"):
            continue

        if content:
            label = "Pengguna" if role == "user" else "NOVA"
            context_parts.append(f"{label}: {content}")

        result_context = _extract_result_context(item.get("result"))

        if result_context:
            context_parts.append(
                f"Konteks hasil analisis sebelumnya:\n{result_context}"
            )

    context = "\n\n".join(context_parts)

    return context[-MAX_HISTORY_CHARS:] or (
        "Belum ada konteks percakapan sebelumnya."
    )




def _has_analytics_result(
    history: list[dict] | None,
    source: str | None = None,
) -> bool:
    """
    Memeriksa apakah terdapat hasil analytics sukses
    yang sesuai dengan sumber data aktif.
    """
    if not history:
        return False

    for item in reversed(history):
        if not isinstance(item, dict):
            continue

        if item.get("role") != "assistant":
            continue

        result = item.get("result")

        if not isinstance(result, dict):
            continue

        if result.get("success") is not True:
            continue

        # Pastikan hasil berasal dari sumber data yang sesuai.
        if source:
            result_source = item.get("source_label")

            if result_source and result_source != source:
                continue

        return True

    return False


def _is_follow_up(question: str) -> bool:
    """
    Mendeteksi apakah pertanyaan bergantung pada konteks sebelumnya.

    Dibuat konservatif: pertanyaan yang sudah lengkap
    (mis. "Berapa rata-rata rating per kategori produk?")
    TIDAK dianggap follow-up, supaya tidak ditulis ulang
    memakai konteks hasil analisis sebelumnya.
    """
    q = re.sub(r"\s+", " ", question.lower().strip())

    if not q:
        return False

    # Referensi eksplisit ke pembahasan sebelumnya.
    reference_patterns = (
        r"\b(itu|tersebut|tadi|sebelumnya)\b",
        r"\b(mereka|dia|hal tersebut)\b",
        r"\b(?!hanya\b|tanya\b|punya\b)\w{3,}nya\b",
        r"\b(kategori itu|produk itu|data tadi)\b",
        r"\b(yang tertinggi|yang terendah)\b",
        r"\b(bulan sebelumnya|tahun sebelumnya)\b",
        r"\b(dibandingkan dengan|bandingkan dengan)\b",
        r"\b(bagaimana dengan|kalau untuk|kalau yang)\b",
        r"\b(lebih tinggi|lebih rendah|lebih besar|lebih kecil)\b",
        r"\b(detailnya|rinciannya|alasannya)\b",
        r"\b(lanjutkan|lanjut|selanjutnya|berikutnya)\b",
    )

    if any(re.search(pattern, q) for pattern in reference_patterns):
        return True

    words = q.split()

    # Pertanyaan SANGAT pendek yang diawali kata sambung.
    if len(words) <= 4:
        short_patterns = (
            r"^(dan|kalau|lalu|terus|terus bagaimana)\b",
            r"^(yang|untuk|dari|di|pada)\b",
            r"^(lebih|bagaimana|gimana|kenapa|mengapa)\b",
        )

        if any(re.search(pattern, q) for pattern in short_patterns):
            return True

    if len(words) <= 3 and re.search(r"^(per|berdasarkan|menurut)\b", q):
        return True

    # Permintaan lanjutan untuk hasil analisis sebelumnya.
    action_patterns = (
        r"^(buatkan|buat|tampilkan|visualisasikan)\s+"
        r"(grafik|chart|visualisasi)",
        r"^(tampilkan|ambil|buat|buatkan)\s+\d+\s+"
        r"(teratas|terbawah|tertinggi|terendah)\b",
        r"^\d+\s+(teratas|terbawah|tertinggi|terendah)\b",
        r"^(urutkan|ranking|rangking)\b",
    )

    if any(re.search(pattern, q) for pattern in action_patterns):
        return True

    return False


_EXTRA_ANALYTICS_CUES = (
    "paling banyak", "terbanyak", "paling sering", "paling besar",
    "paling kecil", "terbesar", "terkecil", "persen", "persentase",
    "jumlah pelanggan", "jumlah transaksi", "rata rata",
)

_DEFINITION_PREFIX = re.compile(
    r"^(apa itu|apa arti|apa maksud|jelaskan|definisi)\b"
)


def _question_mentions_column(question: str, columns) -> bool:
    """
    True jika pertanyaan menyebut istilah yang cocok dengan nama kolom
    dataset aktif (mis. "pembayaran" -> Payment_Method).
    """
    if not columns:
        return False

    try:
        from dataset_agent import (
            COLUMN_TERM_SYNONYMS,
            _GENERIC_COLUMN_TOKENS,
        )
    except Exception:
        COLUMN_TERM_SYNONYMS, _GENERIC_COLUMN_TOKENS = {}, set()

    column_tokens = set()

    for column in columns:
        column_tokens.update(
            token
            for token in re.split(r"[^a-z0-9]+", str(column).lower())
            if token
        )

    for raw in re.findall(r"[a-zA-Z]+", question.lower()):
        term = COLUMN_TERM_SYNONYMS.get(raw, raw)

        if len(term) < 4 or term in _GENERIC_COLUMN_TOKENS:
            continue

        if term in column_tokens:
            return True

    return False


def detect_intent(
    question: str,
    history: list[dict],
    source: str,
    columns=None,
) -> str:
    """
    Menentukan apakah pesan membutuhkan analytics atau percakapan umum.

    Tidak memanggil LLM agar routing tetap ringan.
    `columns`: daftar kolom dataset aktif (opsional) agar pertanyaan yang
    menyebut kolom dataset tidak salah masuk ke percakapan umum.
    """
    q = question.lower().strip()

    if not q:
        return "general"

    if source not in (
        "SQL Server \u00b7 OlistAnalytics",
        "Upload Excel / CSV",
    ):
        return "general"

    # Pertanyaan analisis yang memiliki keyword eksplisit.
    if any(term in q for term in ANALYTICS_TERMS):
        return "analytics"

    if any(term in q for term in _EXTRA_ANALYTICS_CUES):
        return "analytics"

    # Pertanyaan yang menyebut kolom dataset aktif.
    if (
        columns
        and not _DEFINITION_PREFIX.match(q)
        and _question_mentions_column(q, columns)
    ):
        return "analytics"

    # Follow-up menggunakan konteks hasil analisis sebelumnya.
    if _has_analytics_result(history) and _is_follow_up(q):
        return "analytics"

    return "general"



_REWRITE_STOPWORDS = {
    "berapa", "apa", "yang", "dengan", "untuk", "dari", "pada", "saja",
    "aja", "kalau", "bagaimana", "gimana", "adalah", "atau", "itu",
    "tersebut", "tadi", "dalam", "oleh", "saya", "tolong", "coba",
    "mana", "siapa", "kenapa", "mengapa", "tampilkan", "buatkan",
    "buat", "hitung", "lihat", "semua", "setiap", "lebih", "paling",
    "juga", "kita", "bisa", "ada", "dong", "sih",
}


def _content_terms(text: str) -> set[str]:
    terms = set()

    for word in re.findall(r"[a-z0-9_\-]{4,}", text.lower()):
        if word in _REWRITE_STOPWORDS:
            continue

        if len(word) > 5 and word.endswith("nya"):
            word = word[:-3]

        terms.add(word)

    return terms


def _keeps_original_terms(
    original: str,
    rewritten: str,
    threshold: float = 0.6,
) -> bool:
    """
    Pastikan hasil rewrite tidak membuang kata kunci pertanyaan asli
    (mis. "rating" diganti menjadi "omzet").
    """
    terms = _content_terms(original)

    if not terms:
        return True

    rewritten_lower = rewritten.lower()
    kept = sum(1 for term in terms if term in rewritten_lower)

    return kept / len(terms) >= threshold


# Follow-up "filter": "Kalau untuk kategori Electronics saja?"
_FILTER_FOLLOW_UP_PATTERNS = (
    r"^(?:bagaimana |gimana )?(?:kalau|jika)\s+(?:hanya |cuma |khusus )?"
    r"(?:untuk |yang )?(?P<f>.+?)(?:\s+(?:saja|aja|doang))?\s*\??$",
    r"^(?:hanya|cuma|khusus|untuk)\s+(?P<f>.+?)"
    r"(?:\s+(?:saja|aja|doang))?\s*\??$",
)

# Jika filter mengandung kata ini, itu bukan filter murni
# (mengganti metrik/dimensi) -> serahkan ke LLM.
_NOT_PURE_FILTER = re.compile(
    r"\b(per|berdasarkan|rata|jumlah|total|persen|urutkan|grafik|"
    r"chart|bandingkan|dibandingkan|selisih)\b"
)


def _previous_analytics_question(history: list[dict]) -> str | None:
    """Pertanyaan user yang menghasilkan analytics sukses terakhir."""
    for index in range(len(history) - 1, -1, -1):
        item = history[index]

        if not isinstance(item, dict) or item.get("role") != "assistant":
            continue

        result = item.get("result")

        if not isinstance(result, dict) or result.get("success") is not True:
            continue

        for earlier in range(index - 1, -1, -1):
            candidate = history[earlier]

            if isinstance(candidate, dict) and candidate.get("role") == "user":
                content = str(candidate.get("content") or "").strip()
                return content or None

        return None

    return None


def _compose_filter_followup(
    question: str,
    history: list[dict],
) -> str | None:
    """
    Susun follow-up bertipe filter TANPA LLM, supaya metrik dan
    pengelompokan pertanyaan sebelumnya tidak hilang.

    "Kota mana dengan total omzet tertinggi?"
    + "Kalau untuk kategori Electronics saja?"
    -> "Kota mana dengan total omzet tertinggi, hanya untuk kategori Electronics?"
    """
    q = re.sub(r"\s+", " ", question.strip())

    filter_text = None

    for pattern in _FILTER_FOLLOW_UP_PATTERNS:
        match = re.match(pattern, q, flags=re.IGNORECASE)

        if match:
            filter_text = match.group("f").strip(" ,.?!")
            break

    if not filter_text or len(filter_text.split()) > 6:
        return None

    if _NOT_PURE_FILTER.search(filter_text.lower()):
        return None

    previous = _previous_analytics_question(history)

    # Jika pertanyaan sebelumnya juga follow-up, biarkan LLM yang menangani.
    if not previous or _is_follow_up(previous):
        return None

    base = previous.rstrip("?.! ")

    return f"{base}, hanya untuk {filter_text}?"


def _resolve_analytics_question_core(
    question: str,
    history: list[dict],
    source: str,
) -> str:
    """
    Menyusun ulang pertanyaan follow-up menjadi pertanyaan analytics
    yang lengkap berdasarkan konteks percakapan sebelumnya.
    """
    original_question = question.strip()

    if not original_question:
        return original_question

    if not _has_analytics_result(history):
        return original_question

    if not _is_follow_up(original_question):
        return original_question

    composed = _compose_filter_followup(original_question, history)

    if composed:
        return composed

    context = _build_history_context(history)

    rewrite_prompt = f"""
Kamu adalah Query Context Resolver untuk NOVA Analytics Agent.

Sumber data aktif:
{source}

Konteks percakapan sebelumnya:
{context}

Pertanyaan terbaru:
{original_question}

TUGAS:
Susun ulang pertanyaan terbaru menjadi satu pertanyaan analytics
yang lengkap dan dapat dipahami tanpa membaca percakapan sebelumnya.

ATURAN:
1. Identifikasi metrik yang sedang dibahas sebelumnya.
2. WAJIB pertahankan metrik dan pengelompokan (mis. "per kota",
   "per bulan") dari pertanyaan sebelumnya, kecuali pengguna
   jelas menggantinya. Tambahkan filter atau kategori baru
   tanpa membuang dimensi yang sudah ada.
3. Jika pengguna menyebut "nya", "itu", "tersebut", atau
   menggunakan pertanyaan singkat, hubungkan dengan konteks
   yang paling relevan.
4. Jika pengguna meminta perbandingan, pertahankan metrik
   dan dimensi pembanding yang sesuai.
5. Jangan mengarang angka, nama kolom, kategori, atau periode.
6. Jangan mengubah maksud pertanyaan pengguna.
7. Jangan menjawab pertanyaan.
8. Jika konteks tidak cukup, kembalikan pertanyaan asli.

CONTOH:

Konteks:
Pengguna: Kategori mana yang memiliki total penjualan tertinggi?
NOVA: Technology memiliki total penjualan tertinggi.

Pertanyaan:
Berapa profit-nya?

Output:
Berapa total profit dari kategori Technology?

CONTOH:

Konteks:
Pengguna: Tampilkan total penjualan per kategori.
NOVA: Menampilkan total penjualan berdasarkan kategori.

Pertanyaan:
Kalau diurutkan dari yang terendah?

Output:
Urutkan total penjualan setiap kategori dari yang terendah
hingga tertinggi.

CONTOH:

Konteks:
Pengguna: Kota mana dengan total omzet tertinggi?
NOVA: Istanbul memiliki total omzet tertinggi.

Pertanyaan:
Kalau yang kategori Electronics?

Output:
Kota mana dengan total omzet tertinggi untuk kategori Electronics?

OUTPUT:
Hanya satu pertanyaan lengkap. Tanpa penjelasan atau Markdown.
"""

    try:
        rewritten = _ollama_chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Kamu adalah query context resolver. "
                        "Ikuti instruksi dan jangan mengarang konteks."
                    ),
                },
                {
                    "role": "user",
                    "content": rewrite_prompt,
                },
            ],
            temperature=0.1,
            num_predict=256,
        )

        rewritten = rewritten.strip().strip('"').strip("'")

        if not rewritten:
            return original_question

        # Tolak hasil rewrite yang tidak sesuai format.
        if len(rewritten) > 1000:
            return original_question

        if "\n" in rewritten:
            return original_question

        # Hindari hasil berupa penjelasan, bukan pertanyaan.
        if len(rewritten.split()) > 100:
            return original_question

        # Tolak rewrite yang membuang kata kunci pertanyaan asli.
        if not _keeps_original_terms(original_question, rewritten):
            return original_question

        return rewritten

    except Exception:
        return original_question



def resolve_analytics_question(
    question: str,
    history: list[dict],
    source: str,
) -> str:
    """
    Wrapper dengan log: tampilkan pertanyaan asli vs yang dikirim ke agent.
    """
    resolved = _resolve_analytics_question_core(question, history, source)

    if resolved != question.strip():
        print(f"[NOVA REWRITE] asli    : {question!r}")
        print(f"[NOVA REWRITE] dikirim : {resolved!r}")
    else:
        print(f"[NOVA REWRITE] tanpa perubahan: {question!r}")

    return resolved


def chat_general(question: str, history: list[dict]) -> str:
    """
    Percakapan umum dengan bounded history dan konteks hasil analytics.
    """
    context = _build_history_context(history)

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "system",
            "content": (
                "Berikut konteks percakapan sebelumnya. "
                "Gunakan jika relevan, tetapi jangan menganggap "
                "semua informasi sebagai fakta baru.\n\n"
                f"{context}"
            ),
        },
    ]

    # Riwayat pesan asli tetap diberikan agar percakapan natural.
    for item in history[-MAX_HISTORY_MESSAGES:]:
        if not isinstance(item, dict):
            continue

        role = item.get("role")
        content = _clean_text(item.get("content"), 1500)

        if role in ("user", "assistant") and content:
            messages.append(
                {
                    "role": role,
                    "content": content,
                }
            )

    messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    return _ollama_chat(messages)


def build_analytics_reply(result: dict | None) -> str:
    if result is None:
        return (
            "Saya belum menjalankan analisis karena "
            "sumber data belum tersedia."
        )

    if not result.get("success"):
        stage = result.get("stage", "Analisis")
        message = result.get("message", "Terjadi kesalahan.")

        return (
            f"Saya belum berhasil menyelesaikan analisis "
            f"pada tahap **{stage}**.\n\n"
            f"Detail: {message}"
        )

    insight = (
        result.get("insight")
        or "Query berhasil dijalankan. Hasilnya saya tampilkan di bawah."
    )

    return insight