from __future__ import annotations

import io
import os
import re
import time
from typing import Any

import duckdb
import pandas as pd
import requests
import sqlglot
from sqlglot import exp
from sqlglot.optimizer import traverse_scope
from ollama_client import chat as _shared_chat


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_NAME = "qwen2.5:7b"
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_TIMEOUT = 120

MAX_ROWS = 500
MAX_RETRIES = 2
TABLE_NAME = "uploaded_data"


# ============================================================
# 2. FILE READER
# ============================================================

def read_uploaded_file(
    file_bytes: bytes,
    filename: str,
    sheet_name: str | None = None
) -> pd.DataFrame:

    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    if suffix == "csv":
        last_error = None

        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
            try:
                return pd.read_csv(
                    io.BytesIO(file_bytes),
                    encoding=encoding,
                    low_memory=False
                )
            except UnicodeDecodeError as exc:
                last_error = exc

        raise ValueError(f"Gagal membaca encoding CSV: {last_error}")

    if suffix in ("xlsx", "xls"):
        try:
            return pd.read_excel(
                io.BytesIO(file_bytes),
                sheet_name=sheet_name or 0
            )
        except ImportError as exc:
            raise ValueError(
                "Library Excel belum terpasang. "
                "Jalankan: pip install openpyxl"
            ) from exc

    raise ValueError(
        "Format file belum didukung. Gunakan CSV, XLSX, atau XLS."
    )


def get_excel_sheets(file_bytes: bytes, filename: str) -> list[str]:

    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    if suffix not in ("xlsx", "xls"):
        return []

    excel_file = pd.ExcelFile(io.BytesIO(file_bytes))
    return list(excel_file.sheet_names)


# ============================================================
# 3. DATASET PROFILING
# ============================================================

def _schema_description(df: pd.DataFrame) -> str:

    lines = []

    for col in df.columns:
        dtype = str(df[col].dtype)
        examples = df[col].dropna().astype(str).head(3).tolist()

        lines.append(
            f"- {col!r}: {dtype}; contoh nilai: {examples}"
        )

    return "\n".join(lines)


def _dataset_summary(df: pd.DataFrame) -> str:

    return f"""
Jumlah baris: {len(df)}
Jumlah kolom: {len(df.columns)}
Nama kolom: {list(df.columns)}
Jumlah duplikat: {int(df.duplicated().sum())}
Jumlah nilai kosong: {int(df.isna().sum().sum())}
"""


def _dataset_preview(df: pd.DataFrame) -> str:

    return df.head(5).to_string(index=False)


# ============================================================
# 3A. AUTOMATIC DATASET PROFILING
# ============================================================

def profile_uploaded_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """
    Automatically profile an uploaded dataset.

    Returns:
        - Dataset overview
        - Data quality metrics
        - Column-level profiling
        - Statistical summary
        - Automatic findings
    """

    if df is None or df.empty:
        return {
            "success": False,
            "message": "Dataset kosong atau belum tersedia.",
            "overview": {},
            "data_quality": {},
            "columns": [],
            "numeric_summary": {},
            "findings": []
        }

    total_rows = len(df)
    total_columns = len(df.columns)

    # --------------------------------------------------------
    # 1. DATASET OVERVIEW
    # --------------------------------------------------------

    try:
        duplicate_count = int(df.duplicated().sum())
    except Exception:
        duplicate_count = 0

    total_missing = int(df.isna().sum().sum())

    memory_usage = int(
        df.memory_usage(deep=True).sum()
    )

    overview = {
        "total_rows": total_rows,
        "total_columns": total_columns,
        "duplicate_rows": duplicate_count,
        "missing_values": total_missing,
        "memory_usage_mb": round(
            memory_usage / (1024 ** 2), 2
        )
    }

    # --------------------------------------------------------
    # 2. DATA QUALITY
    # --------------------------------------------------------

    missing_by_column = {}

    for col in df.columns:
        missing_count = int(df[col].isna().sum())

        missing_by_column[str(col)] = {
            "count": missing_count,
            "percentage": round(
                missing_count / total_rows * 100, 2
            )
        }

    data_quality = {
        "total_missing_values": total_missing,
        "missing_percentage": round(
            total_missing / (total_rows * total_columns) * 100,
            2
        ),
        "duplicate_rows": duplicate_count,
        "duplicate_percentage": round(
            duplicate_count / total_rows * 100, 2
        ),
        "missing_by_column": missing_by_column
    }

    
    # --------------------------------------------------------
    # 3. COLUMN PROFILING WITH SEMANTIC CLASSIFICATION
    # --------------------------------------------------------

    column_profiles = []

    numeric_columns = []
    categorical_columns = []
    datetime_columns = []
    identifier_columns = []
    geographic_code_columns = []

    for col in df.columns:

        series = df[col]
        col_name = str(col).lower().strip()

        non_null = series.dropna()
        unique_count = int(series.nunique())
        missing_count = int(series.isna().sum())

        # Identify column semantics from column names
        is_geographic_code = any(
            keyword in col_name
            for keyword in [
                "zip_code",
                "zipcode",
                "postal_code",
                "postcode",
                "postal"
            ]
        )

        is_identifier = (
            col_name == "id"
            or col_name.endswith("_id")
            or col_name.startswith("id_")
            or "uuid" in col_name
            or "guid" in col_name
        )

        # Classify columns
        if is_geographic_code:
            column_type = "Geographic Code"
            geographic_code_columns.append(col)

        elif is_identifier:
            column_type = "Identifier"
            identifier_columns.append(col)

        elif pd.api.types.is_datetime64_any_dtype(series):
            column_type = "Datetime"
            datetime_columns.append(col)

        elif pd.api.types.is_numeric_dtype(series):
            column_type = "Numeric"
            numeric_columns.append(col)

        elif (
            pd.api.types.is_object_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(series)
        ):
            column_type = "Categorical"
            categorical_columns.append(col)

        else:
            column_type = "Other"

        profile = {
            "column": str(col),
            "dtype": str(series.dtype),
            "column_type": column_type,
            "non_null_count": int(series.count()),
            "missing_count": missing_count,
            "missing_percentage": round(
                missing_count / total_rows * 100, 2
            ),
            "unique_values": unique_count,
            "sample_values": non_null.astype(str).head(3).tolist()
        }

        if column_type == "Numeric":

            profile["statistics"] = {
                "mean": round(float(series.mean()), 4),
                "median": round(float(series.median()), 4),
                "min": round(float(series.min()), 4),
                "max": round(float(series.max()), 4),
                "std": round(float(series.std()), 4)
                    if non_null.size > 1 else None
            }

        elif column_type == "Categorical":

            top_values = series.value_counts(
                dropna=True
            ).head(5)

            profile["top_values"] = [
                {
                    "value": str(value),
                    "count": int(count)
                }
                for value, count in top_values.items()
            ]

        elif column_type == "Datetime" and non_null.size:

            profile["date_range"] = {
                "earliest": str(series.min()),
                "latest": str(series.max())
            }

        column_profiles.append(profile)

    # --------------------------------------------------------
    # 4. NUMERIC SUMMARY
    # --------------------------------------------------------

    numeric_summary = {}

    for col in numeric_columns:
        numeric_summary[str(col)] = {
            "mean": round(float(df[col].mean()), 4),
            "median": round(float(df[col].median()), 4),
            "min": round(float(df[col].min()), 4),
            "max": round(float(df[col].max()), 4)
        }

    # --------------------------------------------------------
    # 5. AUTOMATIC FINDINGS
    # --------------------------------------------------------

    findings = []

    if total_missing == 0:
        findings.append("Dataset tidak memiliki missing values.")
    else:
        findings.append(
            f"Dataset memiliki {total_missing:,} missing values."
        )

    if duplicate_count == 0:
        findings.append("Tidak ditemukan baris duplikat.")
    else:
        findings.append(
            f"Ditemukan {duplicate_count:,} baris duplikat."
        )

    if numeric_columns:
        findings.append(
            f"Terdapat {len(numeric_columns)} kolom numerik."
        )

    if categorical_columns:
        findings.append(
            f"Terdapat {len(categorical_columns)} kolom kategorikal."
        )

    if identifier_columns:
        findings.append(
            f"Terdapat {len(identifier_columns)} kolom identifier: "
            f"{', '.join(map(str, identifier_columns[:10]))}."
        )

    if geographic_code_columns:
        findings.append(
            f"Terdapat {len(geographic_code_columns)} kolom kode geografis: "
            f"{', '.join(map(str, geographic_code_columns[:10]))}."
        )

    # --------------------------------------------------------
    # 6. RETURN PROFILING RESULT
    # --------------------------------------------------------

    return {
        "success": True,
        "overview": overview,
        "data_quality": data_quality,
        "columns": column_profiles,
        "numeric_summary": numeric_summary,
        "findings": findings
    }


# ============================================================
# 4. OLLAMA HELPER
# ============================================================




def _call_ollama(
    prompt: str,
    temperature: float = 0,
    num_predict: int = 1024,
    timeout: int | None = None,
    label: str = "dataset_agent",
) -> str:

    return _shared_chat(
        [{"role": "user", "content": prompt}],
        temperature=temperature,
        num_predict=num_predict,
        timeout=timeout or OLLAMA_TIMEOUT,
        label=label,
    )





# ============================================================
# 5. SQL EXTRACTION
# ============================================================

def _extract_sql(text: str) -> str:

    sql = text.strip()

    match = re.search(
        r"```(?:sql|duckdb)?\s*(.*?)```",
        sql,
        flags=re.I | re.S
    )

    if match:
        sql = match.group(1).strip()

    sql = re.sub(
        r"^\s*(SQL|QUERY)\s*:\s*",
        "",
        sql,
        flags=re.I
    )

    return sql.strip().rstrip(";").strip()



# ============================================================
# 6. SQL VALIDATION AND NORMALIZATION
# ============================================================

def _validate_and_normalize_dataset_sql(
    query: str,
    dataframe: pd.DataFrame | None = None
) -> tuple[bool, str, str | None]:

    if not isinstance(query, str) or not query.strip():
        return False, "Query kosong.", None

    try:

        # ---------------------------------------------
        # 1. PARSE SQL
        # ---------------------------------------------

        statements = sqlglot.parse(
            query,
            read="duckdb"
        )

        if len(statements) != 1 or statements[0] is None:
            return (
                False,
                "Hanya satu statement SQL yang diperbolehkan.",
                None
            )

        ast = statements[0]

        allowed_roots = {
            "select",
            "union",
            "intersect",
            "except"
        }

        if ast.key.lower() not in allowed_roots:
            return (
                False,
                "Hanya SELECT, CTE SELECT, UNION, atau UNION ALL "
                "yang diperbolehkan.",
                None
            )

        # ---------------------------------------------
        # 2. COLLECT CTE NAMES
        # ---------------------------------------------

        cte_names = {
            cte.alias_or_name.lower()
            for cte in ast.find_all(exp.CTE)
        }

        # ---------------------------------------------
        # 3. VALIDATE SELECT PROJECTIONS
        # ---------------------------------------------

        for select_node in ast.find_all(exp.Select):

            if select_node.args.get("into") is not None:
                return False, "SELECT INTO tidak diperbolehkan.", None

            for item in select_node.expressions:

                if isinstance(item, exp.Star):
                    return (
                        False,
                        "SELECT * tidak diperbolehkan.",
                        None
                    )

                if isinstance(item, exp.Column) and item.is_star:
                    return (
                        False,
                        "SELECT table.* tidak diperbolehkan.",
                        None
                    )

        # ---------------------------------------------
        # 4. VALIDATE TABLE REFERENCES
        # ---------------------------------------------

        for table in ast.find_all(exp.Table):

            table_source = table.this

            if isinstance(table_source, exp.Subquery):
                continue

            if not isinstance(table_source, exp.Identifier):
                return (
                    False,
                    "Table function atau sumber eksternal "
                    "tidak diperbolehkan.",
                    None
                )

            name = table.name.lower()

            if name not in cte_names and name != TABLE_NAME.lower():
                return (
                    False,
                    f"Query hanya boleh membaca tabel {TABLE_NAME}. "
                    f"Tabel ditemukan: {name}",
                    None
                )

            if table.db or table.catalog:
                return (
                    False,
                    "Schema atau cross-database reference "
                    "tidak diperbolehkan.",
                    None
                )

        # ---------------------------------------------
        # 5. BLOCK FORBIDDEN FUNCTIONS
        # ---------------------------------------------

        forbidden_functions = {
            "read_csv",
            "read_csv_auto",
            "read_parquet",
            "read_json",
            "read_json_auto",
            "read_text",
            "read_blob",
            "glob",
            "query",
            "query_table",
            "sqlite_scan",
            "postgres_scan",
            "mysql_scan",
            "parquet_scan",
            "csv_scan",
            "httpfs",
            "install",
            "load",
            "copy",
            "attach",
            "detach",
            "export_database",
            "pragma"
        }

        for function in ast.find_all(exp.Func):

            function_name = (function.name or "").lower()

            if function_name in forbidden_functions:
                return (
                    False,
                    f"Fungsi {function_name} tidak diperbolehkan.",
                    None
                )

        for function in ast.find_all(exp.Anonymous):

            function_name = (function.name or "").lower()

            if function_name in forbidden_functions:
                return (
                    False,
                    f"Fungsi {function_name} tidak diperbolehkan.",
                    None
                )

        # ---------------------------------------------
        # 6. VALIDATE COLUMN REFERENCES
        # ---------------------------------------------

       
        # ---------------------------------------------
        # 6B. VALIDATE CTE COLUMN REFERENCES
        # ---------------------------------------------

        if dataframe is not None:

            available_columns = {
                str(column).lower()
                for column in dataframe.columns
            }

            for scope in traverse_scope(ast):

                # Map source aliases without case sensitivity
                source_map = {
                    str(alias).lower(): source
                    for alias, source in scope.sources.items()
                }

                for column in scope.columns:

                    if column.is_star or not column.table:
                        continue

                    table_alias = column.table.lower()
                    column_name = column.name.lower()

                    source = source_map.get(table_alias)

                    if source is None:
                        continue

                    # Source is a CTE or subquery
                    if not isinstance(source, exp.Table):

                        projected_columns = {
                            str(name).lower()
                            for name in source.expression.named_selects
                        }

                        if column_name not in projected_columns:

                            return (
                                False,
                                f"Kolom '{column.name}' tidak tersedia "
                                f"pada CTE atau subquery '{column.table}'. "
                                f"Kolom yang tersedia: "
                                f"{sorted(projected_columns)}",
                                None
                            )

                    # Source is the original uploaded dataset
                    elif source.name.lower() == TABLE_NAME.lower():

                        if column_name not in available_columns:

                            return (
                                False,
                                f"Kolom '{column.name}' tidak ditemukan "
                                f"di dataset.",
                                None
                            )


        # ---------------------------------------------
        # 7. ENSURE RESULT LIMIT
        # ---------------------------------------------

        limit_node = ast.args.get("limit")

        if limit_node is None:
            ast = ast.limit(MAX_ROWS)
        else:
            try:
                if int(limit_node.expression.name) > MAX_ROWS:
                    ast = ast.limit(MAX_ROWS)
            except (AttributeError, TypeError, ValueError):
                pass

        normalized_query = ast.sql(dialect="duckdb")

        return (
            True,
            "Query lolos validasi.",
            normalized_query
        )

    except Exception as exc:

        return (
            False,
            f"SQL gagal diparse: {exc}",
            None
        )


def validate_dataset_sql(query: str) -> tuple[bool, str]:

    valid, message, _ = _validate_and_normalize_dataset_sql(query)

    return valid, message

def _requests_all_categories(question: str) -> bool:
    """
    Mendeteksi permintaan untuk menampilkan seluruh kategori.
    """

    question_lower = question.lower()

    keywords = [
        "setiap kategori",
        "seluruh kategori",
        "semua kategori",
        "masing-masing kategori",
        "per kategori",
        "untuk tiap kategori",
        "setiap category",
        "all categories",
        "each category",
        "every category",
        "per category"
    ]

    return any(
        keyword in question_lower
        for keyword in keywords
    )


def _preserve_all_categories(
    sql: str,
    question: str
) -> str:
    """
    Menghapus LIMIT yang tidak diminta ketika pengguna
    meminta seluruh kategori dan query menggunakan GROUP BY.
    """

    if not _requests_all_categories(question):
        return sql

    question_lower = question.lower()

    # Pertahankan LIMIT jika pengguna secara eksplisit
    # meminta Top N atau sejumlah kategori teratas.
    explicit_top_n = bool(
        re.search(r"\btop\s*\d+\b", question_lower)
        or re.search(
            r"\b\d+\s+(?:kategori\s+)?"
            r"(?:teratas|tertinggi|terbesar)\b",
            question_lower
        )
    )

    if explicit_top_n:
        return sql

    try:
        ast = sqlglot.parse_one(
            sql,
            read="duckdb"
        )

        # Hanya koreksi query yang menggunakan GROUP BY.
        has_group_by = any(
            select.args.get("group") is not None
            for select in ast.find_all(exp.Select)
        )

        if not has_group_by:
            return sql

        # Hapus LIMIT pada query utama.
        if ast.args.get("limit") is not None:

            ast.set("limit", None)

            print(
                "[NOVA VALIDATION] LIMIT dihapus karena "
                "pengguna meminta seluruh kategori."
            )

            return ast.sql(dialect="duckdb")

    except Exception as exc:
        print(
            "[NOVA WARNING] Gagal memeriksa LIMIT:",
            str(exc)
        )

    return sql



# ============================================================
# 7. DATASET SQL GENERATION - OPTIMIZED
# ============================================================

def generate_dataset_sql(
    question: str,
    dataframe: pd.DataFrame,
    previous_error: str | None = None
) -> dict[str, Any]:

    question_lower = question.lower()

    # --------------------------------------------------------
    # DETECT SPECIAL ANALYSIS
    # --------------------------------------------------------

    # RFM sudah ditangani run_rfm_analysis() di ask_dataset_agent(),
    # jadi prompt SQL selalu memakai instruksi umum.
    is_rfm = False

    # --------------------------------------------------------
    # RETRY CONTEXT
    # --------------------------------------------------------

    retry_context = ""

    if previous_error:
        retry_context = f"""
PERBAIKI ERROR SQL BERIKUT:
{previous_error}

Buat query baru yang memperbaiki penyebab error.
Jangan mengulang kesalahan yang sama.
"""

    # --------------------------------------------------------
    # SPECIAL INSTRUCTIONS
    # --------------------------------------------------------

    if is_rfm:

        analysis_instruction = """
ANALISIS KHUSUS: RFM ANALYSIS

Identifikasi kolom Customer ID, Order Date, Order ID,
dan Sales berdasarkan schema aktual.

Hitung:

1. Recency:
   Selisih hari antara tanggal transaksi terakhir
   setiap pelanggan dan tanggal acuan.

2. Tanggal acuan:
   Satu hari setelah tanggal transaksi terakhir
   dalam seluruh dataset.

3. Frequency:
   COUNT(DISTINCT Order ID) per pelanggan.
   Jangan menghitung jumlah baris sebagai Frequency.

4. Monetary:
   SUM(Sales) per pelanggan.

PENTING:
- Dataset transaksi dapat memiliki beberapa baris
  untuk satu Order ID.
- Semua baris transaksi yang valid harus diperhitungkan
  dalam Monetary.
- Tanggal harus dikonversi sebelum agregasi tanggal.

Jika Order Date bertipe VARCHAR:
- Gunakan TRY_STRPTIME dengan format sesuai contoh data.
- Simpan hasilnya dalam alias parsed_order_date.
- Gunakan alias tersebut untuk seluruh perhitungan tanggal.
- Jangan mengurangi kolom tanggal VARCHAR dengan TIMESTAMP.

Gunakan CTE untuk parsing tanggal dan tanggal acuan.
Hasilkan satu baris per Customer ID.
Tampilkan Customer ID, Recency, Frequency, Monetary.


ATURAN WAJIB UNTUK RFM ANALYSIS:

1. Jika membuat CTE reference_date yang menghasilkan satu baris berisi tanggal acuan global, hubungkan ke CTE pelanggan menggunakan CROSS JOIN.
2. DILARANG menggunakan JOIN reference_date ON Customer ID karena reference_date tidak memiliki kolom Customer ID.
3. Untuk menghitung Recency pada DuckDB, gunakan:
   DATE_DIFF('day', tanggal_transaksi_terakhir, tanggal_acuan)
4. DILARANG menggunakan JULIANDAY(), karena bukan fungsi DuckDB.
5. Pastikan setiap kolom yang dipanggil melalui alias benar-benar tersedia pada CTE atau tabel tersebut.
6. Frequency harus menghitung transaksi unik menggunakan COUNT(DISTINCT Order ID).
7. Monetary harus dihitung menggunakan SUM(Sales).
8. Jangan mengarang nama kolom. Gunakan nama kolom sesuai schema dataset.
9. Sebelum mengeluarkan SQL, periksa kembali seluruh alias, JOIN, dan nama kolom.

ATURAN KONSISTENSI KOLOM CTE:
- Setiap CTE hanya boleh menggunakan kolom yang dideklarasikan dalam SELECT-nya.
- Jika query utama menggunakan alias CTE untuk mengakses kolom tertentu,
  pastikan kolom tersebut sudah dipilih oleh CTE tersebut.
- Untuk RFM, jika parsed_data digunakan untuk menghitung Recency,
  Frequency, dan Monetary, CTE parsed_data wajib membawa:
  Customer ID, Order ID, Sales, dan parsed_order_date.
- Jangan mengakses Order ID atau Sales melalui alias CTE jika kolom tersebut tidak tersedia.

IMPORTANT: CTE COLUMN ALIAS CONSISTENCY

When creating the reference_date CTE:
- If you define the column as MAX(parsed_order_date) AS max_order_date,
  you MUST reference it as rd.max_order_date.
- If you reference rd.reference_date, you MUST define the column as
  MAX(parsed_order_date) AS reference_date.
- Never use a column alias that was not explicitly defined in its CTE.

For Recency:
- First, calculate MAX(parsed_order_date) per Customer ID.
- Then calculate Recency using DATE_DIFF('day', last_order_date, ref_date).
- The reference_date CTE must return exactly one row.
- Use CROSS JOIN between customer-level dates and reference_date.
- The final result must contain exactly one row per Customer ID.

ATURAN GROUP BY WAJIB:

- Jika SELECT menggunakan kolom non-agregat dari tabel
  atau CTE yang di-CROSS JOIN, kolom tersebut wajib
  dimasukkan ke GROUP BY.
- Pada perhitungan Recency yang menggunakan
  rd.reference_date, wajib gunakan:
  GROUP BY pd."Customer ID", rd.reference_date.
- Jangan menghilangkan rd.reference_date dari GROUP BY
  ketika digunakan bersama MAX(parsed_order_date).
- Pastikan hasil akhir tetap satu baris per Customer ID.

ATURAN KONSISTENSI TABLE ALIAS:

- Setiap alias tabel harus dideklarasikan dalam FROM atau JOIN.
- Dilarang menggunakan alias tabel yang tidak dideklarasikan.
- Jika parsed_data diberi alias cd, seluruh kolom dari
  parsed_data wajib menggunakan prefix cd.
- Jika parsed_data diberi alias pd, seluruh kolom dari
  parsed_data wajib menggunakan prefix pd.
- Jangan mencampur alias pd dan cd dalam satu query
  jika keduanya merujuk pada tabel yang sama.
- Periksa seluruh referensi alias pada SELECT, JOIN,
  WHERE, GROUP BY, dan ORDER BY sebelum menghasilkan SQL.

STRUKTUR WAJIB CTE parsed_data:

CTE parsed_data WAJIB menggunakan SELECT yang membawa
KEEMPAT kolom berikut:

1. "Customer ID"
2. "Order ID"
3. "Sales"
4. TRY_STRPTIME("Order Date", '%m/%d/%Y')
   AS parsed_order_date

Contoh struktur:

parsed_data AS (
    SELECT
        "Customer ID",
        "Order ID",
        "Sales",
        TRY_STRPTIME("Order Date", '%m/%d/%Y')
            AS parsed_order_date
    FROM uploaded_data
)

DILARANG:
- Menghilangkan parsed_order_date dari SELECT parsed_data.
- Menghitung Recency menggunakan Order Date yang belum dikonversi.
- Mengakses parsed_order_date melalui alias CTE
  jika kolom tersebut belum diproyeksikan.s
"""

    else:

        analysis_instruction = """
ANALISIS UMUM

Pahami kebutuhan analisis pengguna dan buat query
berdasarkan kolom serta tipe data aktual.

Jika analisis menggunakan tanggal:
- Periksa tipe dan format tanggal pada schema serta contoh data.
- Jika VARCHAR, konversikan menggunakan TRY_STRPTIME
  dengan format yang sesuai.
- Gunakan hasil konversi untuk seluruh operasi tanggal.
- Jangan melakukan operasi tanggal pada VARCHAR.
- Gunakan CTE jika parsing perlu digunakan berulang kali.

Pastikan agregasi, GROUP BY, filter, dan pengurutan
sesuai dengan pertanyaan pengguna.

ATURAN KELENGKAPAN HASIL:

- Jika pengguna meminta analisis untuk setiap kategori,
  seluruh kategori, semua kategori, atau per kategori,
  WAJIB tampilkan seluruh kategori menggunakan GROUP BY.

- DILARANG menggunakan LIMIT 1 untuk permintaan
  seluruh kategori.

- Jangan mengartikan permintaan mencari kategori dengan
  nilai tertinggi sebagai permintaan Top 1.
  Tampilkan seluruh kategori terlebih dahulu agar
  seluruh metrik dapat dibandingkan.

- LIMIT hanya digunakan jika pengguna secara eksplisit
  meminta Top N atau sejumlah hasil tertentu.

- Jika pengguna meminta jumlah transaksi dan tersedia
  kolom Order ID atau Transaction ID, gunakan
  COUNT(DISTINCT kolom_transaksi), bukan COUNT(*).

- Jika tidak tersedia identifier transaksi, jelaskan
  bahwa COUNT(*) menghitung jumlah baris, bukan
  transaksi unik.
"""

    # --------------------------------------------------------
    # COMPACT PROMPT
    # --------------------------------------------------------

    prompt = f"""
Kamu adalah NOVA, AI Data Analyst dan DuckDB SQL Engineer.

TUGAS:
Buat satu query DuckDB SQL untuk menjawab pertanyaan
pengguna berdasarkan dataset aktif.

{analysis_instruction}

ATURAN SQL:

1. Gunakan sintaks DuckDB.
2. Sumber data hanya "{TABLE_NAME}".
3. Gunakan hanya kolom yang tersedia pada schema.
4. Nama kolom harus persis sama dengan schema.
5. Gunakan double quotes untuk identifier yang mengandung
   spasi atau karakter khusus, misalnya "Nama Kolom".
   Jangan mengubah nama kolom (jangan mengganti spasi dengan
   underscore atau sebaliknya).
6. Jangan gunakan SELECT *.
7. Hanya satu query SELECT; CTE diperbolehkan.
8. Jangan menggunakan perintah INSERT, UPDATE, DELETE,
   DROP, ALTER, COPY, ATTACH, INSTALL, atau LOAD.
9. Jangan mengakses file, jaringan, atau database eksternal.
10. Jangan mengarang data, angka, maupun kategori.
11. Semua hasil agregasi harus dihitung dari data aktual.
12. Jika diminta Top N, gunakan LIMIT sesuai permintaan.
13. Gunakan GROUP BY yang sesuai dengan agregasi.
14. Jangan menghilangkan kategori kecuali diminta.
15. Query harus dapat dijalankan pada DuckDB.
16. Hasil maksimal {MAX_ROWS} baris jika tidak ada
    kebutuhan khusus yang mengharuskan hasil lebih banyak.

DATASET:
Nama tabel: {TABLE_NAME}

INFORMASI:
{_dataset_summary(dataframe)}

SCHEMA:
{_schema_description(dataframe)}

CONTOH DATA:
{_dataset_preview(dataframe)}

PERTANYAAN:
{question}

{retry_context}

PEMERIKSAAN AKHIR:
- Nama kolom sesuai schema.
- Identifier menggunakan quoting yang benar.
- Tipe data dan operasi sesuai.
- Sintaks DuckDB valid.
- Tidak ada tabel selain {TABLE_NAME}.

OUTPUT:
Hanya satu query SQL.
Tanpa penjelasan, Markdown, atau code fence.
"""

    # --------------------------------------------------------
    # GENERATE SQL
    # --------------------------------------------------------

    try:

        print("\\n" + "=" * 50)
        print("[NOVA DEBUG] OPTIMIZED SQL GENERATION")
        print("=" * 50)

        print(f"Prompt length : {len(prompt):,} characters")
        print(f"Prompt tokens : approximately {len(prompt) // 4:,}")
        print(f"Model         : {MODEL_NAME}")
        print(f"Timeout       : {OLLAMA_TIMEOUT} seconds")
        print(f"Analysis type : {'RFM' if is_rfm else 'GENERAL'}")

        start_time = time.perf_counter()

        if os.getenv("NOVA_DEBUG_PROMPT") == "1":
            with open(
                "nova_debug_prompt.txt",
                "w",
                encoding="utf-8"
            ) as file:
                file.write(prompt)

        raw_response = _call_ollama(prompt)

        elapsed = time.perf_counter() - start_time

        print(f"Generation time: {elapsed:.2f} seconds")
        print("=" * 50)

        # ----------------------------------------------------
        # EXTRACT SQL
        # ----------------------------------------------------

        sql = _extract_sql(raw_response)

       # Pastikan seluruh kategori tidak terpotong LIMIT 1.
        sql = _preserve_all_categories(
          sql,
          question
      ) 

        print("[NOVA DEBUG] GENERATED SQL:")
        print(sql)

        # ----------------------------------------------------
        # VALIDATE SQL
        # ----------------------------------------------------

        valid, message, normalized_sql = (
            _validate_and_normalize_dataset_sql(
                sql,
                dataframe
            )
        )

        print(f"[NOVA DEBUG] SQL Valid: {valid}")
        print(f"[NOVA DEBUG] Validation: {message}")

        return {
            "success": valid,
            "sql": normalized_sql if valid else sql,
            "message": message
        }

    except Exception as exc:

        print("\\n[NOVA ERROR] SQL GENERATION")
        print(f"Error: {type(exc).__name__}: {exc}")

        return {
            "success": False,
            "sql": None,
            "message": str(exc)
        }




# ============================================================
# 8. DATASET SQL EXECUTION
# ============================================================

def execute_dataset_sql(
    query: str,
    dataframe: pd.DataFrame
) -> dict[str, Any]:

    valid, message, normalized_query = (
    _validate_and_normalize_dataset_sql(
        query,
        dataframe
    )
)

    if not valid:

        return {
            "success": False,
            "message": message,
            "data": None,
            "row_count": 0,
            "execution_time": 0
        }

    start = time.time()
    conn = None

    try:

        conn = duckdb.connect(
            database=":memory:",
            config={"enable_external_access": False}
        )

        conn.register(TABLE_NAME, dataframe)

        result = conn.execute(
            normalized_query
        ).fetchdf()

        if len(result) > MAX_ROWS:

            return {
                "success": False,
                "message": f"Hasil melebihi batas {MAX_ROWS} baris.",
                "data": None,
                "row_count": len(result),
                "execution_time": round(time.time() - start, 3)
            }

        return {
            "success": True,
            "message": "Analisis dataset berhasil dijalankan.",
            "data": result,
            "row_count": len(result),
            "execution_time": round(time.time() - start, 3)
        }

    except Exception as exc:

        return {
            "success": False,
            "message": str(exc),
            "data": None,
            "row_count": 0,
            "execution_time": round(time.time() - start, 3)
        }

    finally:

        if conn is not None:
            conn.close()


# ============================================================
# 9. AI DATASET INSIGHT
# ============================================================


def build_result_validation_context(
    question: str,
    result_df: pd.DataFrame
) -> str:
    """
    Menghitung fakta numerik dari hasil analisis menggunakan Pandas.
    Hasil perhitungan ini menjadi acuan bagi AI saat membuat insight.
    """

    if result_df is None or result_df.empty:
        return "Tidak tersedia data untuk divalidasi."

    df = result_df.copy()

    numeric_columns = []
    numeric_data = {}

    # ==========================================
    # 1. IDENTIFIKASI KOLOM NUMERIK
    # ==========================================

    for col in df.columns:

        if (
            pd.api.types.is_bool_dtype(df[col])
            or pd.api.types.is_datetime64_any_dtype(df[col])
        ):
            continue

        converted = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        valid_count = converted.notna().sum()

        if valid_count > 0 and valid_count >= max(
            1,
            int(len(df) * 0.8)
        ):
            numeric_columns.append(col)
            numeric_data[col] = converted

    # ==========================================
    # 2. IDENTIFIKASI KOLOM KATEGORI
    # ==========================================

    categorical_columns = []

    for col in df.columns:

        if col in numeric_columns:
            continue

        if not (
            pd.api.types.is_object_dtype(df[col])
            or pd.api.types.is_string_dtype(df[col])
            or isinstance(df[col].dtype, pd.CategoricalDtype)
        ):
            continue

        unique_count = df[col].dropna().astype(str).nunique()

        if 2 <= unique_count <= 20:
            categorical_columns.append(col)

    categorical_columns = categorical_columns[:3]
    numeric_columns = numeric_columns[:5]

    facts = []

    facts.append("FAKTA HASIL VALIDASI PYTHON")
    facts.append(f"Jumlah baris hasil: {len(df)}")
    facts.append(f"Kolom numerik: {numeric_columns}")
    facts.append(f"Kolom kategori: {categorical_columns}")

    # ==========================================
    # 3. STATISTIK NUMERIK
    # ==========================================

    for metric in numeric_columns:

        values = numeric_data[metric].dropna()

        if values.empty:
            continue

        facts.append("")
        facts.append(f"METRIK: {metric}")
        facts.append(f"Total: {values.sum():,.6f}")
        facts.append(f"Rata-rata: {values.mean():,.6f}")
        facts.append(f"Minimum: {values.min():,.6f}")
        facts.append(f"Maksimum: {values.max():,.6f}")

    # ==========================================
    # 4. RANKING DAN SELISIH ANTARKATEGORI
    # ==========================================

    for category in categorical_columns:

        for metric in numeric_columns:

            working = pd.DataFrame({
                "label": df[category].astype(str),
                "value": numeric_data[metric]
            })

            working = working.dropna(
                subset=["value"]
            )

            if working.empty:
                continue

            ranking = working.sort_values(
                "value",
                ascending=False
            )

            facts.append("")
            facts.append(
                f"RANKING {category} BERDASARKAN {metric}"
            )

            for rank, (_, row) in enumerate(
                ranking.head(15).iterrows(),
                start=1
            ):
                facts.append(
                    f"{rank}. {row['label']}: "
                    f"{row['value']:,.6f}"
                )

            # ==================================
            # 5. PERHITUNGAN SELISIH
            # ==================================

            comparison_keywords = [
                "selisih",
                "perbandingan",
                "bandingkan",
                "dibandingkan",
                "beda",
                "difference",
                "compare",
                "compare with"
            ]

            comparison_requested = any(
                keyword in question.lower()
                for keyword in comparison_keywords
            )

            if comparison_requested and len(ranking) <= 10:

                facts.append("")
                facts.append(
                    f"SELISIH ANTARKATEGORI UNTUK {metric}"
                )

                records = [
                    (
                        str(row["label"]),
                        float(row["value"])
                    )
                    for _, row in ranking.iterrows()
                ]

                for i in range(len(records)):

                    for j in range(i + 1, len(records)):

                        label_a, value_a = records[i]
                        label_b, value_b = records[j]

                        difference = value_a - value_b

                        facts.append(
                            f"{label_a} - {label_b} = "
                            f"{difference:,.6f}"
                        )

                        facts.append(
                            f"{label_b} - {label_a} = "
                            f"{-difference:,.6f}"
                        )

    return "\n".join(facts)



def format_number(value):
    """Format angka dengan pemisah ribuan dan desimal seperlunya."""
    try:
        number = float(value)

        if number.is_integer():
            return f"{number:,.0f}"

        return f"{number:,.4f}".rstrip("0").rstrip(".")

    except (ValueError, TypeError):
        return str(value)




def generate_dataset_insight(
    question: str,
    result_df: pd.DataFrame
) -> str:

    if result_df is None or result_df.empty:
        return "Tidak ada baris hasil yang dapat dianalisis."

    df = result_df.copy()

    # ========================================================
    # 1. IDENTIFIKASI KOLOM NUMERIK
    # ========================================================

    numeric_data = {}

    for col in df.columns:

        if (
            pd.api.types.is_bool_dtype(df[col])
            or pd.api.types.is_datetime64_any_dtype(df[col])
        ):
            continue

        converted = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        valid_count = converted.notna().sum()

        if (
            valid_count > 0
            and valid_count >= max(1, int(len(df) * 0.8))
        ):
            numeric_data[col] = converted

    numeric_columns = list(numeric_data.keys())[:8]

    # ========================================================
    # 2. IDENTIFIKASI DIMENSI KATEGORI
    # ========================================================

    categorical_columns = []

    excluded_tokens = {
        "id", "uuid", "guid",
        "code", "kode",
        "number", "nomor",
        "date", "tanggal",
        "time", "waktu",
        "postal", "postcode",
        "zip", "phone", "telepon"
    }

    for col in df.columns:

        if col in numeric_data:
            continue

        col_lower = str(col).strip().lower()

        tokens = set(
            re.findall(r"[a-z0-9]+", col_lower)
        )

        if tokens.intersection(excluded_tokens):
            continue

        if not (
            pd.api.types.is_object_dtype(df[col])
            or pd.api.types.is_string_dtype(df[col])
            or isinstance(df[col].dtype, pd.CategoricalDtype)
        ):
            continue

        unique_count = (
            df[col].dropna().astype(str).nunique()
        )

        if 2 <= unique_count <= 20:
            categorical_columns.append(col)

    categorical_columns = categorical_columns[:2]

    # ========================================================
    # 3. IDENTIFIKASI JENIS METRIK
    # ========================================================

    def classify_metric(metric_name):

        name = str(metric_name).lower()

        if any(
            keyword in name
            for keyword in [
                "sales", "penjualan",
                "revenue", "omzet"
            ]
        ):
            return "sales"

        if any(
            keyword in name
            for keyword in [
                "profit", "laba"
            ]
        ):
            return "profit"

        if any(
            keyword in name
            for keyword in [
                "transaction", "transaksi",
                "order", "count"
            ]
        ):
            return "transaction"

        if any(
            keyword in name
            for keyword in [
                "quantity", "qty",
                "jumlah", "unit"
            ]
        ):
            return "quantity"

        return "general"

    # ========================================================
    # 4. FAKTA DASAR HASIL ANALISIS
    # ========================================================

    facts = []

    facts.append("## Fakta Hasil Analisis")
    facts.append("")

    facts.append(
        f"Jumlah baris hasil analisis: {len(df):,}"
    )

    facts.append(
        "Seluruh angka dan ranking berikut dihitung "
        "secara deterministik menggunakan Python."
    )

    facts.append("")
    facts.append("### Ringkasan Metrik")

    for metric in numeric_columns:

        series = numeric_data[metric].dropna()

        if series.empty:
            continue

        facts.append(
    f"- **{metric}:** "
    f"Total = {format_number(series.sum())}; "
    f"Rata-rata = {format_number(series.mean())}; "
    f"Minimum = {format_number(series.min())}; "
    f"Maksimum = {format_number(series.max())}"
    )

    # ========================================================
    # 5. RANKING KATEGORI
    # ========================================================

    verified_rankings = {}

    for category in categorical_columns:

        facts.append("")
        facts.append(f"### Dimensi: {category}")

        category_values = df[category].astype("string")

        valid_categories = category_values.dropna()

        duplicated_categories = (
            valid_categories.duplicated(keep=False).any()
        )

        if duplicated_categories:

            facts.append(
                f"Ranking untuk {category} tidak dibuat karena "
                "terdapat kategori yang muncul lebih dari satu "
                "kali. Data perlu diagregasi terlebih dahulu."
            )

            continue

        verified_rankings[category] = {}

        for metric in numeric_columns:

            working = pd.DataFrame({
                "category": category_values,
                "value": numeric_data[metric]
            })

            working = working.dropna(
                subset=["category", "value"]
            )

            if working.empty:
                continue

            ranking = (
                working
                .sort_values(
                    "value",
                    ascending=False,
                    kind="stable"
                )
                .reset_index(drop=True)
            )

            verified_rankings[category][metric] = ranking

            facts.append("")
            facts.append(
                f"**Ranking berdasarkan {metric}:**"
            )

            for rank, row in ranking.iterrows():

                facts.append(
    f"{rank + 1}. {row['category']}: "
    f"{format_number(row['value'])}"
         )

            if len(ranking) >= 2:

                difference = (
                    float(ranking.iloc[0]["value"])
                    - float(ranking.iloc[1]["value"])
                )

                facts.append("")
                facts.append(
                    f"**Selisih posisi pertama dan kedua:** "
                    f"{format_number(difference)}"
                )

    # ========================================================
    # 6. KESIMPULAN FAKTUAL
    # ========================================================

    deterministic_insights = []

    for category, metric_rankings in verified_rankings.items():

        for metric, ranking in metric_rankings.items():

            if ranking.empty:
                continue

            metric_type = classify_metric(metric)

            top_name = str(
                ranking.iloc[0]["category"]
            )

            bottom_name = str(
                ranking.iloc[-1]["category"]
            )

            if len(ranking) == 1:
                continue

            deterministic_insights.append(
                f"- Berdasarkan {metric}, kategori "
                f"**{top_name}** memiliki nilai tertinggi, "
                f"sedangkan **{bottom_name}** memiliki "
                f"nilai terendah."
            )

            difference = (
                float(ranking.iloc[0]["value"])
                - float(ranking.iloc[-1]["value"])
            )

            deterministic_insights.append(
                f"- Rentang nilai {metric} antara kategori "
                f"tertinggi dan terendah adalah "
                f"{format_number(difference)}."
            )

    facts.append("")
    facts.append("### Kesimpulan Faktual")

    if deterministic_insights:
        facts.extend(deterministic_insights)
    else:
        facts.append(
            "Belum tersedia data kategori yang cukup "
            "untuk menghasilkan kesimpulan ranking."
        )

    # ========================================================
    # 7. INTERPRETASI BISNIS DETERMINISTIK
    # ========================================================

    interpretations = []
    recommendations = []

    for category, metric_rankings in verified_rankings.items():

        for metric, ranking in metric_rankings.items():

            if len(ranking) < 2:
                continue

            metric_type = classify_metric(metric)

            top_name = str(
                ranking.iloc[0]["category"]
            )

            bottom_name = str(
                ranking.iloc[-1]["category"]
            )

            if metric_type == "sales":

                interpretations.append(
                    f"Kategori {top_name} memimpin dari sisi "
                    f"penjualan, sementara {bottom_name} "
                    f"memiliki nilai penjualan terendah. "
                    f"Hal ini menunjukkan adanya perbedaan "
                    f"kontribusi penjualan antarkategori."
                )

                recommendations.append(
                    f"Pertahankan performa penjualan kategori "
                    f"{top_name} dan evaluasi peluang peningkatan "
                    f"penjualan pada kategori {bottom_name}."
                )

                recommendations.append(
                    "Analisis komposisi produk, pelanggan, "
                    "dan periode penjualan untuk memahami "
                    "faktor yang berkontribusi terhadap "
                    "perbedaan performa."
                )

            elif metric_type == "profit":

                interpretations.append(
                    f"Kategori {top_name} menghasilkan nilai "
                    f"profit tertinggi, sedangkan {bottom_name} "
                    f"memiliki profit terendah. Performa "
                    f"penjualan dan profit perlu dievaluasi "
                    f"secara terpisah."
                )

                recommendations.append(
                    f"Evaluasi struktur biaya, diskon, "
                    f"dan potensi retur pada kategori "
                    f"{bottom_name} untuk mengidentifikasi "
                    f"peluang peningkatan profitabilitas."
                )

            elif metric_type == "transaction":

                interpretations.append(
                    f"Kategori {top_name} memiliki jumlah "
                    f"transaksi tertinggi, sedangkan "
                    f"{bottom_name} memiliki jumlah transaksi "
                    f"terendah. Perbedaan ini menunjukkan "
                    f"distribusi aktivitas transaksi "
                    f"yang tidak merata."
                )

                recommendations.append(
                    f"Pelajari pola pembelian pelanggan "
                    f"dan karakteristik transaksi pada kategori "
                    f"{top_name} serta {bottom_name}."
                )

            elif metric_type == "quantity":

                interpretations.append(
                    f"Kategori {top_name} memiliki kuantitas "
                    f"tertinggi, sedangkan {bottom_name} "
                    f"memiliki kuantitas terendah."
                )

                recommendations.append(
                    f"Evaluasi pola permintaan dan ketersediaan "
                    f"stok pada kategori {top_name} dan "
                    f"{bottom_name} untuk mendukung perencanaan "
                    f"inventaris."
                )

            else:

                interpretations.append(
                    f"Berdasarkan {metric}, terdapat perbedaan "
                    f"nilai antara kategori {top_name} dan "
                    f"{bottom_name}. Perbedaan tersebut dapat "
                    f"digunakan sebagai dasar evaluasi lebih lanjut."
                )

    # ========================================================
    # 8. PERBANDINGAN SALES DAN PROFIT
    # ========================================================

    for category, metric_rankings in verified_rankings.items():

        sales_metrics = [
            metric for metric in metric_rankings
            if classify_metric(metric) == "sales"
        ]

        profit_metrics = [
            metric for metric in metric_rankings
            if classify_metric(metric) == "profit"
        ]

        if sales_metrics and profit_metrics:

            sales_ranking = metric_rankings[sales_metrics[0]]
            profit_ranking = metric_rankings[profit_metrics[0]]

            if len(sales_ranking) >= 2 and len(profit_ranking) >= 2:

                sales_leader = str(
                    sales_ranking.iloc[0]["category"]
                )

                profit_leader = str(
                    profit_ranking.iloc[0]["category"]
                )

                if sales_leader != profit_leader:

                    interpretations.append(
                        f"Kategori dengan penjualan tertinggi "
                        f"({sales_leader}) berbeda dari kategori "
                        f"dengan profit tertinggi ({profit_leader}). "
                        f"Karena itu, penilaian performa bisnis "
                        f"sebaiknya tidak hanya menggunakan "
                        f"total penjualan."
                    )

                    recommendations.append(
                        "Bandingkan struktur biaya, diskon, "
                        "dan profitabilitas setiap kategori "
                        "sebelum menentukan prioritas bisnis."
                    )

    # ========================================================
    # 9. SUSUN INTERPRETASI DAN REKOMENDASI
    # ========================================================

    # Hilangkan rekomendasi duplikat.
    recommendations = list(dict.fromkeys(recommendations))

    # Batasi jumlah rekomendasi.
    recommendations = recommendations[:3]

    # Batasi interpretasi agar tidak terlalu panjang.
    interpretations = list(dict.fromkeys(interpretations))
    interpretations = interpretations[:4]

    facts.append("")
    facts.append("## Interpretasi dan Rekomendasi Bisnis")

    facts.append("")
    facts.append("### Interpretasi Bisnis")

    if interpretations:

        for item in interpretations:
            facts.append(f"- {item}")

    else:

        facts.append(
            "Data belum cukup untuk menghasilkan interpretasi "
            "bisnis berbasis perbandingan kategori."
        )

    facts.append("")
    facts.append("### Rekomendasi")

    if recommendations:

        for item in recommendations:
            facts.append(f"- {item}")

    else:

        facts.append(
            "Lakukan pemeriksaan lebih lanjut terhadap "
            "struktur data dan metrik yang tersedia sebelum "
            "menentukan rekomendasi bisnis."
        )

    # ========================================================
    # 10. RETURN FINAL RESPONSE
    # ========================================================

    return "\n".join(facts)





# ============================================================
# 10. MAIN DATASET AGENT WITH AUTOMATIC RETRY
# ============================================================


def run_rfm_analysis(dataframe):
    """
    Deterministic RFM Analysis menggunakan Pandas.
    Tidak menggunakan LLM atau SQL Generator.
    """

    import pandas as pd

    df = dataframe.copy()

    # ==========================================
    # 1. IDENTIFIKASI KOLOM
    # ==========================================

    def _normalize(name):
        return re.sub(r"[^a-z0-9]", "", str(name).lower())

    column_mapping = {
        _normalize(col): col
        for col in df.columns
    }

    # Alias nama kolom (sudah dinormalisasi: huruf kecil, tanpa spasi/_/-).
    rfm_column_aliases = {
        "customer": [
            "customerid", "customer", "custid", "clientid", "userid",
            "idpelanggan", "pelangganid", "pelanggan", "idcustomer",
        ],
        "order": [
            "orderid", "transactionid", "invoiceid", "invoiceno",
            "ordernumber", "idorder", "idtransaksi", "transaksiid",
        ],
        "date": [
            "orderdate", "date", "transactiondate", "purchasedate",
            "invoicedate", "tanggal", "tanggalorder", "tanggaltransaksi",
        ],
        "sales": [
            "sales", "totalamount", "totalsales", "revenue", "amount",
            "totalprice", "grandtotal", "omzet", "penjualan",
            "totalpenjualan",
        ],
    }

    resolved_columns = {}
    missing_columns = []

    for role, aliases in rfm_column_aliases.items():
        found = next(
            (column_mapping[alias] for alias in aliases if alias in column_mapping),
            None
        )

        if found is None:
            missing_columns.append(role)
        else:
            resolved_columns[role] = found

    if missing_columns:
        raise ValueError(
            f"Kolom wajib RFM tidak ditemukan: {missing_columns} "
            f"(dibutuhkan: ID pelanggan, ID order, tanggal, nilai penjualan). "
            f"Kolom tersedia: {list(df.columns)}"
        )

    customer_col = resolved_columns["customer"]
    order_col = resolved_columns["order"]
    date_col = resolved_columns["date"]
    sales_col = resolved_columns["sales"]

    # ==========================================
    # 2. DATA PREPARATION
    # ==========================================

    df[date_col] = pd.to_datetime(
        df[date_col],
        format="mixed",
        errors="coerce"
    )

    df[sales_col] = pd.to_numeric(
        df[sales_col],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            customer_col,
            order_col,
            date_col,
            sales_col
        ]
    )

    if df.empty:
        raise ValueError(
            "Tidak ada transaksi valid untuk RFM Analysis."
        )

    # ==========================================
    # 3. REFERENCE DATE
    # ==========================================

    reference_date = (
        df[date_col].max() + pd.Timedelta(days=1)
    )

    # ==========================================
    # 4. RECENCY
    # ==========================================

    recency = (
        df.groupby(customer_col)[date_col]
        .max()
        .reset_index()
    )

    recency["Recency"] = (
        reference_date - recency[date_col]
    ).dt.days

    recency = recency[
        [customer_col, "Recency"]
    ]

    # ==========================================
    # 5. FREQUENCY
    # ==========================================

    frequency = (
        df.groupby(customer_col)[order_col]
        .nunique()
        .reset_index(name="Frequency")
    )

    # ==========================================
    # 6. MONETARY
    # ==========================================

    monetary = (
        df.groupby(customer_col)[sales_col]
        .sum()
        .reset_index(name="Monetary")
    )

    # ==========================================
    # 7. MERGE RFM
    # ==========================================

    rfm = (
        recency
        .merge(frequency, on=customer_col)
        .merge(monetary, on=customer_col)
    )

        # ==========================================
    # 8. RFM SCORING
    # ==========================================

    def calculate_score(series, ascending):
        percentile_rank = series.rank(
            method="first",
            ascending=ascending,
            pct=True
        )

        return (
            percentile_rank
            .mul(5)
            .apply(lambda score: int(score + 0.999999))
            .clip(1, 5)
            .astype(int)
        )

    # Recency: semakin kecil semakin baik
    rfm["R_Score"] = calculate_score(
        rfm["Recency"],
        ascending=False
    )

    # Frequency: semakin besar semakin baik
    rfm["F_Score"] = calculate_score(
        rfm["Frequency"],
        ascending=True
    )

    # Monetary: semakin besar semakin baik
    rfm["M_Score"] = calculate_score(
        rfm["Monetary"],
        ascending=True
    )

    rfm["RFM_Score"] = (
        rfm["R_Score"].astype(str)
        + rfm["F_Score"].astype(str)
        + rfm["M_Score"].astype(str)
    )

    # ==========================================
    # 9. CUSTOMER SEGMENTATION
    # ==========================================

    def assign_segment(row):

        r = row["R_Score"]
        f = row["F_Score"]
        m = row["M_Score"]

        if r >= 4 and f >= 4 and m >= 4:
            return "Champions"

        elif r >= 3 and f >= 3:
            return "Loyal Customers"

        elif r >= 4 and f <= 2:
            return "New Customers"

        elif r <= 2 and f >= 3 and m >= 3:
            return "At Risk"

        elif r <= 2 and f <= 2:
            return "Lost Customers"

        else:
            return "Potential Loyalists"

    rfm["Segment"] = rfm.apply(
        assign_segment,
        axis=1
    )

    # ==========================================
    # 10. SORT RESULT
    # ==========================================

    rfm = rfm.sort_values(
        by="Monetary",
        ascending=False
    ).reset_index(drop=True)

    return {
        "data": rfm,
        "reference_date": reference_date,
        "total_customers": len(rfm),
        "total_transactions": df[order_col].nunique(),
        "total_sales": df[sales_col].sum(),
        "total_rows": len(df)
    }


def _rfm_segment_summary(rfm_result):
    """Ringkasan per segmen (urut dari kontribusi Monetary terbesar)."""
    rfm = rfm_result["data"]

    summary = (
        rfm.groupby("Segment")
        .agg(
            Pelanggan=("Recency", "count"),
            Recency=("Recency", "mean"),
            Frekuensi=("Frequency", "mean"),
            Monetary=("Monetary", "mean"),
            Total_Monetary=("Monetary", "sum"),
        )
        .reset_index()
    )

    total_customers = int(summary["Pelanggan"].sum())
    total_monetary = float(summary["Total_Monetary"].sum())

    summary["pct_pelanggan"] = summary["Pelanggan"] / total_customers * 100
    summary["pct_monetary"] = (
        summary["Total_Monetary"] / total_monetary * 100
        if total_monetary else 0
    )

    return summary.sort_values("Total_Monetary", ascending=False)


def _rfm_segment_table_lines(summary):
    lines = [
        "| Segmen | Pelanggan | % Pelanggan | Recency (hari) | Frekuensi | Monetary rata-rata | % Monetary |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for _, row in summary.iterrows():
        lines.append(
            f"| {row['Segment']} | {int(row['Pelanggan']):,} | "
            f"{row['pct_pelanggan']:.1f}% | {row['Recency']:.0f} | "
            f"{row['Frekuensi']:.2f} | {row['Monetary']:,.2f} | "
            f"{row['pct_monetary']:.1f}% |"
        )

    return lines


def build_rfm_segment_table_markdown(rfm_result) -> str:
    """Tabel segmen RFM yang dihitung otomatis (tanpa LLM)."""
    summary = _rfm_segment_summary(rfm_result)

    return "\n".join(
        ["## Tabel Segmen RFM (dihitung otomatis)"]
        + _rfm_segment_table_lines(summary)
    )


def _clean_rfm_ai_text(text: str) -> str:
    """Bersihkan narasi AI: buang rekomendasi buatan AI dan simbol $."""
    text = re.split(r"\n#+\s*Rekomendasi", text, maxsplit=1)[0]
    text = re.sub(r"\$\s?(?=\d)", "", text)

    return text.strip()


def _numbers_in(text: str) -> set:
    """Kumpulan angka yang muncul di teks (dibulatkan 2 desimal)."""
    # Abaikan penanda daftar bernomor di awal baris ("1. ", "2) ").
    text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)

    numbers = set()

    for token in re.findall(r"\d[\d.,]*", text):
        token = token.replace(",", "").rstrip(".")

        try:
            numbers.add(round(float(token), 2))
        except ValueError:
            continue

    return numbers


def _rfm_fact_sections(rfm_result) -> str:
    """
    Fakta terverifikasi (dihitung kode): bagian Ringkasan dan Insight
    dari interpretasi berbasis aturan.
    """
    text = build_rfm_rule_based_interpretation(rfm_result)

    ringkasan = text[
        text.index("## Ringkasan RFM"):text.index("## Analisis Segmentasi Pelanggan")
    ].strip()

    insight = text[
        text.index("## Insight Bisnis"):text.index("## Rekomendasi Strategis")
    ].strip()

    return ringkasan + "\n\n" + insight


def build_rfm_ai_interpretation(rfm_result):
    """
    AI hanya MENULIS ULANG fakta yang sudah dihitung kode menjadi narasi.
    Jika narasi memuat angka yang tidak ada pada fakta, hasilnya ditolak
    (pemanggil akan memakai interpretasi berbasis aturan).
    """
    facts = _rfm_fact_sections(rfm_result)

    prompt = f"""
Anda adalah AI Data Analyst profesional.

Di bawah ini adalah FAKTA hasil analisis RFM yang sudah dihitung
dan terverifikasi. Tulis ulang menjadi narasi singkat
(maksimal 120 kata, 2 paragraf) dalam bahasa Indonesia.

ATURAN:
1. Hanya gunakan fakta dan angka yang tertulis di bawah.
   Salin angka persis seperti tertulis.
2. Jangan menambah fakta, angka, atau perhitungan baru.
3. Jangan menyebut peringkat (tertinggi, terendah, terbesar)
   kecuali memang tertulis pada fakta.
4. Jangan menulis simbol mata uang dan jangan memakai
   daftar bernomor.
5. Jangan menulis rekomendasi.

FAKTA:
{facts}

NARASI:
"""

    ai_text = _clean_rfm_ai_text(
        _call_ollama(
            prompt,
            temperature=0,
            num_predict=250,
            timeout=240,
            label="rfm_interpretation",
        )
    )

    if not ai_text:
        raise ValueError("Narasi AI kosong.")

    unknown = sorted(_numbers_in(ai_text) - _numbers_in(facts))

    if unknown:
        print(
            "[NOVA WARNING] Narasi RFM ditolak, angka tidak ada pada data:",
            unknown[:6]
        )

        raise ValueError(
            "Narasi AI memuat angka yang tidak sesuai dengan data."
        )

    return "## Interpretasi RFM\n" + ai_text


_RFM_SEGMENT_PLAYBOOK = {
    "champions": (
        "pelanggan terbaik: baru belanja, sering, dan bernilai tinggi",
        "beri reward eksklusif, akses awal produk baru, dan minta review atau referral",
    ),
    "loyal customers": (
        "pelanggan yang belanja rutin dan stabil",
        "tawarkan upsell/cross-sell dan program poin agar naik menjadi Champions",
    ),
    "potential loyalists": (
        "pelanggan yang belum lama belanja dengan frekuensi menengah",
        "dorong pembelian ulang lewat bundling, kupon pembelian berikutnya, dan rekomendasi produk",
    ),
    "new customers": (
        "pelanggan baru dengan frekuensi masih rendah",
        "kirim onboarding dan insentif pembelian kedua dalam 30 hari pertama",
    ),
    "promising": (
        "pelanggan baru dengan potensi tumbuh",
        "pertahankan komunikasi dan tawarkan produk pelengkap",
    ),
    "need attention": (
        "pelanggan bernilai menengah yang mulai jarang kembali",
        "kirim penawaran terbatas waktu dan pengingat personal",
    ),
    "about to sleep": (
        "pelanggan yang aktivitasnya menurun",
        "aktifkan kembali dengan konten relevan dan diskon ringan",
    ),
    "at risk": (
        "pelanggan yang dulu bernilai tinggi tetapi sudah lama tidak kembali",
        "prioritaskan kampanye win-back personal dan cari tahu alasan mereka berhenti",
    ),
    "cannot lose them": (
        "pelanggan bernilai sangat tinggi yang mulai menghilang",
        "hubungi langsung dengan penawaran khusus sebelum benar-benar hilang",
    ),
    "hibernating": (
        "pelanggan yang lama tidak aktif dan bernilai rendah",
        "gunakan kampanye reaktivasi berbiaya rendah",
    ),
    "lost customers": (
        "pelanggan yang sudah lama tidak belanja dengan frekuensi dan nilai rendah",
        "gunakan kampanye reaktivasi murah (email atau diskon terbatas) tanpa anggaran besar",
    ),
}


def _rfm_recommendation_lines(summary):
    """Rekomendasi per segmen (SEMUA segmen), dari playbook, tanpa LLM."""
    lines = ["## Rekomendasi Strategis"]

    for _, row in summary.iterrows():
        description, action = _RFM_SEGMENT_PLAYBOOK.get(
            str(row["Segment"]).lower(),
            (
                "segmen dengan pola belanja tersendiri",
                "pelajari pola Recency, Frekuensi, dan Monetary-nya sebelum menentukan strategi",
            ),
        )

        lines.append(f"- **{row['Segment']}** ({description}): {action}.")

    return lines


def build_rfm_recommendations_markdown(rfm_result) -> str:
    summary = _rfm_segment_summary(rfm_result)

    return "\n".join(_rfm_recommendation_lines(summary))


def build_rfm_rule_based_interpretation(rfm_result) -> str:
    """
    Interpretasi RFM tanpa LLM: instan dan hanya memakai angka aktual.
    Dipakai sebagai cadangan jika AI lambat atau gagal.
    """
    summary = _rfm_segment_summary(rfm_result)

    biggest = summary.sort_values("Pelanggan", ascending=False).iloc[0]
    top_value = summary.iloc[0]

    lines = [
        "## Ringkasan RFM",
        f"- Total pelanggan: **{rfm_result['total_customers']:,}**; "
        f"transaksi: **{rfm_result['total_transactions']:,}**; "
        f"total penjualan: **{rfm_result['total_sales']:,.2f}**; "
        f"tanggal acuan: **{str(rfm_result['reference_date'])[:10]}**.",
        f"- Segmen terbesar berdasarkan jumlah pelanggan: "
        f"**{biggest['Segment']}** ({int(biggest['Pelanggan']):,} pelanggan, "
        f"{biggest['pct_pelanggan']:.1f}%).",
        f"- Kontribusi Monetary terbesar: **{top_value['Segment']}** "
        f"({top_value['pct_monetary']:.1f}% dari total Monetary "
        f"dengan {top_value['pct_pelanggan']:.1f}% pelanggan).",
        "",
        "## Analisis Segmentasi Pelanggan",
    ]

    lines += _rfm_segment_table_lines(summary)

    lines += ["", "## Insight Bisnis"]

    lines.append(
        f"- {top_value['Segment']} adalah segmen paling bernilai: "
        f"{top_value['pct_pelanggan']:.1f}% pelanggan menyumbang "
        f"{top_value['pct_monetary']:.1f}% Monetary."
    )

    risky = summary[summary["Segment"].str.lower().isin(
        ["at risk", "cannot lose them"]
    )]

    for _, row in risky.iterrows():
        lines.append(
            f"- {row['Segment']}: {int(row['Pelanggan']):,} pelanggan "
            f"({row['pct_pelanggan']:.1f}%) dengan Monetary rata-rata "
            f"{row['Monetary']:,.2f} tetapi Recency {row['Recency']:.0f} hari. "
            f"Nilai historisnya besar, namun mereka berisiko hilang."
        )

    inactive = summary[summary["Segment"].str.lower().isin(
        ["lost customers", "hibernating"]
    )]

    for _, row in inactive.iterrows():
        lines.append(
            f"- {row['Segment']}: {row['pct_pelanggan']:.1f}% pelanggan "
            f"tetapi hanya {row['pct_monetary']:.1f}% Monetary "
            f"(Recency {row['Recency']:.0f} hari)."
        )

    lines += [""] + _rfm_recommendation_lines(summary)

    lines.append("")
    lines.append(
        "_Interpretasi ini disusun otomatis dari angka RFM aktual "
        "tanpa model bahasa._"
    )

    return "\n".join(lines)


def build_monthly_trend_sql(
    question: str,
    dataframe: pd.DataFrame
) -> str | None:
    """
    Membentuk SQL tren bulanan secara deterministik.
    Hanya aktif jika pengguna meminta omzet dan transaksi per bulan.
    """

    question_lower = question.lower()

    monthly_keywords = [
        "per bulan",
        "berdasarkan bulan",
        "tiap bulan",
        "setiap bulan",
        "tren bulanan",
        "trend bulanan",
        "monthly",
        "by month"
    ]

    asks_monthly = any(
        keyword in question_lower
        for keyword in monthly_keywords
    )

    asks_revenue = any(
        keyword in question_lower
        for keyword in [
            "omzet",
            "omset",
            "revenue",
            "sales",
            "penjualan",
            "total amount",
            "total_amount"
        ]
    )

    asks_transactions = any(
        keyword in question_lower
        for keyword in [
            "transaksi",
            "transaction",
            "jumlah order",
            "jumlah pesanan",
            "order"
        ]
    )

    if not (asks_monthly and asks_revenue and asks_transactions):
        return None

    # Normalisasi nama kolom
    column_map = {
        str(col).strip().lower(): str(col)
        for col in dataframe.columns
    }

    # Cari kolom tanggal
    date_candidates = [
        "date",
        "order_date",
        "transaction_date",
        "tanggal",
        "tanggal_transaksi"
    ]

    date_col = next(
        (
            column_map[name]
            for name in date_candidates
            if name in column_map
        ),
        None
    )

    # Cari kolom nominal transaksi
    amount_candidates = [
        "total_amount",
        "total_sales",
        "sales",
        "revenue",
        "omzet",
        "omset",
        "amount"
    ]

    amount_col = next(
        (
            column_map[name]
            for name in amount_candidates
            if name in column_map
        ),
        None
    )

    # Cari identifier transaksi
    transaction_candidates = [
        "order_id",
        "transaction_id",
        "invoice_id",
        "transaction",
        "order"
    ]

    transaction_col = next(
        (
            column_map[name]
            for name in transaction_candidates
            if name in column_map
        ),
        None
    )

    if not all([
        date_col,
        amount_col,
        transaction_col
    ]):
        print(
            "[NOVA MONTHLY] Kolom tanggal, nominal, "
            "atau transaksi tidak ditemukan."
        )
        return None

    # Escape nama kolom untuk SQL
    date_sql = '"' + date_col.replace('"', '""') + '"'
    amount_sql = '"' + amount_col.replace('"', '""') + '"'
    transaction_sql = (
        '"' + transaction_col.replace('"', '""') + '"'
    )

    sql = f"""
    WITH parsed_data AS (
        SELECT
            COALESCE(
                TRY_CAST(
                    CAST({date_sql} AS VARCHAR)
                    AS TIMESTAMP
                ),
                TRY_STRPTIME(
                    CAST({date_sql} AS VARCHAR),
                    '%Y-%m-%d'
                ),
                TRY_STRPTIME(
                    CAST({date_sql} AS VARCHAR),
                    '%d/%m/%Y'
                ),
                TRY_STRPTIME(
                    CAST({date_sql} AS VARCHAR),
                    '%m/%d/%Y'
                ),
                TRY_STRPTIME(
                    CAST({date_sql} AS VARCHAR),
                    '%d-%m-%Y'
                ),
                TRY_STRPTIME(
                    CAST({date_sql} AS VARCHAR),
                    '%Y/%m/%d'
                ),
                TRY_STRPTIME(
                    CAST({date_sql} AS VARCHAR),
                    '%Y-%m-%d %H:%M:%S'
                ),
                TRY_STRPTIME(
                    CAST({date_sql} AS VARCHAR),
                    '%d/%m/%Y %H:%M:%S'
                ),
                TRY_STRPTIME(
                    CAST({date_sql} AS VARCHAR),
                    '%m/%d/%Y %H:%M:%S'
                )
            ) AS parsed_date,

            TRY_CAST(
                {amount_sql} AS DOUBLE
            ) AS amount_value,

            {transaction_sql} AS transaction_id

        FROM {TABLE_NAME}
    ),

    monthly_data AS (
        SELECT
            DATE_TRUNC(
                'month',
                parsed_date
            ) AS bulan,

            SUM(amount_value) AS total_omzet,

            COUNT(
                DISTINCT transaction_id
            ) AS jumlah_transaksi

        FROM parsed_data

        WHERE parsed_date IS NOT NULL

        GROUP BY 1
    )

    SELECT
        bulan,
        total_omzet,
        jumlah_transaksi

    FROM monthly_data

    ORDER BY bulan ASC
    """

    print(
        "[NOVA MONTHLY] Deterministic monthly SQL activated."
    )

    return sql.strip()


# ============================================================
# GROUNDING: pastikan SQL memakai kolom yang disebut di pertanyaan
# ============================================================

# Kata umum yang terlalu sering muncul di nama kolom -> diabaikan.
_GENERIC_COLUMN_TOKENS = {
    "total", "amount", "date", "time", "count", "number", "name",
    "type", "order", "customer", "unit", "value", "days", "minutes",
    "status", "method", "product", "id",
}

# Istilah pertanyaan (Indonesia) -> kata pada nama kolom (Inggris).
# Tambahkan sesuai kolom dataset lu.
COLUMN_TERM_SYNONYMS = {
    "diskon": "discount",
    "usia": "age",
    "umur": "age",
    "kota": "city",
    "kategori": "category",
    "pembayaran": "payment",
    "perangkat": "device",
    "kuantitas": "quantity",
    "jumlah_barang": "quantity",
}


def _column_tokens(column: str) -> set[str]:
    return {
        token
        for token in re.split(r"[^a-z0-9]+", str(column).lower())
        if token
    }


def _find_ungrounded_terms(
    question: str,
    sql: str,
    dataframe: pd.DataFrame
) -> str | None:
    """
    Jika pertanyaan menyebut istilah yang cocok dengan nama kolom
    (mis. "rating" -> Customer_Rating) tetapi SQL tidak memakai
    satupun kolom tersebut, kembalikan pesan koreksi untuk LLM.
    """
    sql_lower = sql.lower()
    problems = []
    seen_terms = set()

    for raw in re.findall(r"[a-zA-Z]+", question.lower()):
        term = COLUMN_TERM_SYNONYMS.get(raw, raw)

        if len(term) < 4 or term in _GENERIC_COLUMN_TOKENS:
            continue

        if term in seen_terms:
            continue

        seen_terms.add(term)

        matched = [
            column for column in dataframe.columns
            if term in _column_tokens(column)
        ]

        if not matched:
            continue

        if any(str(column).lower() in sql_lower for column in matched):
            continue

        columns_text = ", ".join(f'"{column}"' for column in matched)

        problems.append(
            f"Pertanyaan menyebut \"{raw}\" yang sesuai dengan kolom "
            f"{columns_text}, tetapi query sebelumnya tidak memakai kolom itu."
        )

    if not problems:
        return None

    return (
        " ".join(problems)
        + " Gunakan kolom tersebut sebagai metrik atau dimensi utama."
    )


def ask_dataset_agent(
    question: str,
    dataframe: pd.DataFrame
) -> dict[str, Any]:

    # ==========================================
    # 1. DATASET VALIDATION
    # ==========================================

    if dataframe is None or dataframe.empty:
        return {
            "success": False,
            "stage": "Dataset Validation",
            "message": "Dataset kosong atau belum tersedia.",
            "sql": None,
            "data": None,
            "insight": None,
            "attempts": 0
        }

    # ==========================================
    # 2. RFM INTENT DETECTION
    # ==========================================

    question_lower = question.lower()

    is_rfm = (
        "rfm" in question_lower
        or (
            "recency" in question_lower
            and "frequency" in question_lower
            and "monetary" in question_lower
        )
    )

    # ==========================================
    # 3. DETERMINISTIC RFM ENGINE
    # ==========================================

    if is_rfm:

        start_time = time.perf_counter()

        try:
            # Hitung RFM menggunakan Python
            rfm_result = run_rfm_analysis(dataframe)

            if not isinstance(rfm_result, dict):
                raise ValueError(
                    "run_rfm_analysis() tidak mengembalikan dictionary."
                )

            if rfm_result.get("data") is None:
                raise ValueError(
                    "Hasil perhitungan RFM tidak memiliki data."
                )

            # Interpretasi: AI jika tersedia, jika tidak -> berbasis aturan.
            # Set NOVA_RFM_AI=0 untuk selalu memakai versi berbasis aturan (instan).
            if os.getenv("NOVA_RFM_AI", "1") == "0":
                insight = build_rfm_rule_based_interpretation(rfm_result)

            else:
                try:
                    ai_text = build_rfm_ai_interpretation(
                        rfm_result
                    )

                    # Tabel angka aktual selalu ditampilkan di atas narasi AI.
                    insight = (
                        build_rfm_segment_table_markdown(rfm_result)
                        + "\n\n"
                        + ai_text
                        + "\n\n"
                        + build_rfm_recommendations_markdown(rfm_result)
                    )

                except Exception as ai_error:
                    print(
                        "[NOVA WARNING] RFM AI Interpretation:",
                        str(ai_error)
                    )

                    insight = (
                        "> \u2139\ufe0f Interpretasi AI tidak tersedia "
                        f"({str(ai_error)[:140]}). "
                        "Berikut interpretasi otomatis dari angka RFM aktual.\n\n"
                        + build_rfm_rule_based_interpretation(rfm_result)
                    )

            execution_time = (
                time.perf_counter() - start_time
            )

            return {
                "success": True,
                "stage": "Completed",
                "message": (
                    "RFM Analysis berhasil dihitung "
                    "menggunakan Python Engine."
                ),
                "sql": None,
                "data": rfm_result["data"],
                "insight": insight,
                "row_count": len(rfm_result["data"]),
                "execution_time": round(execution_time, 3),
                "attempts": 1,
                "analysis_type": "RFM",
                "reference_date": str(
                    rfm_result["reference_date"]
                ),
                "total_customers": rfm_result[
                    "total_customers"
                ],
                "total_transactions": rfm_result[
                    "total_transactions"
                ],
                "total_sales": rfm_result["total_sales"]
            }

        except Exception as e:
            import traceback

            print("\n[NOVA ERROR] RFM ANALYSIS")
            traceback.print_exc()

            return {
                "success": False,
                "stage": "RFM Analysis",
                "message": (
                    f"RFM Analysis gagal dijalankan. "
                    f"Detail: {str(e)}"
                ),
                "sql": None,
                "data": None,
                "insight": None,
                "attempts": 1
            }

    
    # ==========================================
    # 4. DETERMINISTIC MONTHLY TREND ENGINE
    # ==========================================

    monthly_sql = build_monthly_trend_sql(
        question,
        dataframe
    )

    if monthly_sql:

        monthly_execution = execute_dataset_sql(
            monthly_sql,
            dataframe
        )

        if monthly_execution["success"]:

            monthly_insight = generate_dataset_insight(
                question,
                monthly_execution["data"]
            )

            return {
                "success": True,
                "stage": "Completed",
                "message": (
                    "Analisis tren bulanan berhasil "
                    "dijalankan menggunakan SQL deterministik."
                ),
                "sql": monthly_sql,
                "data": monthly_execution["data"],
                "insight": monthly_insight,
                "row_count": monthly_execution["row_count"],
                "execution_time": monthly_execution["execution_time"],
                "attempts": 1,
                "analysis_type": "MONTHLY_TREND"
            }

        print(
            "[NOVA MONTHLY WARNING] Deterministic SQL failed:",
            monthly_execution["message"]
        )

    # ==========================================
    # 5. GENERAL ANALYTICS - EXISTING SQL ENGINE
    # ==========================================

    previous_error = None
    last_sql = None
    last_stage = "SQL Generation / Validation"

    for attempt in range(1, MAX_RETRIES + 1):

        # ----------------------------------------------
        # GENERATE + VALIDATE SQL
        # ----------------------------------------------

        sql_result = generate_dataset_sql(
            question,
            dataframe,
            previous_error=previous_error
        )

        last_sql = sql_result.get("sql") or last_sql

        if not sql_result.get("success"):
            last_stage = "SQL Generation / Validation"
            previous_error = sql_result.get("message")
            continue

        # ----------------------------------------------
        # GROUNDING CHECK (kolom yang disebut di pertanyaan)
        # ----------------------------------------------

        grounding_note = _find_ungrounded_terms(
            question,
            sql_result["sql"],
            dataframe
        )

        if grounding_note and attempt < MAX_RETRIES:
            last_stage = "SQL Grounding"
            previous_error = grounding_note
            continue

        # ----------------------------------------------
        # EXECUTE SQL
        # ----------------------------------------------

        execution = execute_dataset_sql(
            sql_result["sql"],
            dataframe
        )

        if not execution["success"]:
            last_stage = "SQL Execution"
            previous_error = execution["message"]
            continue

        # ----------------------------------------------
        # HASIL TERPOTONG? (mencapai batas baris)
        # ----------------------------------------------

        truncated = execution["row_count"] >= MAX_ROWS

        if truncated and attempt < MAX_RETRIES:
            last_stage = "Result Size"
            previous_error = (
                f"Hasil mencapai batas {MAX_ROWS} baris sehingga terpotong "
                f"dan total/rata-rata menjadi tidak akurat. Pastikan GROUP BY "
                f"hanya memakai dimensi yang diminta. Jangan mengelompokkan "
                f"per kolom ID (misalnya Customer_ID atau Order_ID) kecuali "
                f"pengguna meminta per pelanggan atau per order."
            )
            continue

        # ----------------------------------------------
        # INSIGHT + RESULT
        # ----------------------------------------------

        insight = generate_dataset_insight(
            question,
            execution["data"]
        )

        if truncated:
            insight = (
                f"> \u26a0\ufe0f Catatan: hasil mencapai batas {MAX_ROWS} baris "
                f"sehingga mungkin terpotong. Total dan rata-rata di bawah "
                f"hanya untuk baris yang tampil.\n\n"
                f"{insight}"
            )

        if grounding_note:
            insight = (
                f"> \u26a0\ufe0f Catatan: "
                f"{grounding_note.replace('query sebelumnya', 'query ini')} "
                f"Periksa SQL sebelum memakai hasil ini.\n\n"
                f"{insight}"
            )

        return {
            "success": True,
            "stage": "Completed",
            "message": "Analisis dataset berhasil dijalankan.",
            "sql": sql_result["sql"],
            "data": execution["data"],
            "insight": insight,
            "row_count": execution["row_count"],
            "execution_time": execution["execution_time"],
            "attempts": attempt,
            "analysis_type": "GENERAL"
        }

    return {
        "success": False,
        "stage": last_stage,
        "message": (
            f"NOVA gagal menyelesaikan analisis setelah "
            f"{MAX_RETRIES} percobaan. "
            f"Kesalahan terakhir: {previous_error}"
        ),
        "sql": last_sql,
        "data": None,
        "insight": None,
        "attempts": MAX_RETRIES
    }