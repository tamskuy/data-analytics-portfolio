#!/usr/bin/env python
# coding: utf-8

from __future__ import annotations

from pathlib import Path
import re
import time

import pandas as pd
import requests
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope
from sqlalchemy import create_engine, inspect
from sqlalchemy.engine import URL

from ollama_client import chat as _shared_chat

# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
METADATA_DIR = BASE_DIR / "Metadata"

MODEL_NAME = "qwen2.5:7b"
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_TIMEOUT = 180

MAX_ROWS = 500
QUERY_TIMEOUT = 30
MAX_SQL_ATTEMPTS = 2

# =====================================================
# 2. DATABASE CONNECTION
# =====================================================

connection_url = URL.create(
    "mssql+pyodbc",
    host=r".\SQLEXPRESS",
    database="OlistAnalytics",
    query={
        "driver": "ODBC Driver 18 for SQL Server",
        "trusted_connection": "yes",
        "TrustServerCertificate": "yes",
    },
)

engine = create_engine(connection_url, fast_executemany=True)

# =====================================================
# 3. LOAD AGENT CONTEXT
# =====================================================

context_file = METADATA_DIR / "agent_context.txt"
if not context_file.exists():
    raise FileNotFoundError(f"File metadata tidak ditemukan: {context_file}")

with open(context_file, "r", encoding="utf-8") as file:
    AGENT_CONTEXT = file.read()

# =====================================================
# 4. GET ALLOWED DATABASE OBJECTS AND REAL COLUMN SCHEMA
# =====================================================

inspector = inspect(engine)

ALLOWED_OBJECTS = {
    name.lower()
    for name in (
        inspector.get_table_names(schema="dbo")
        + inspector.get_view_names(schema="dbo")
    )
}


def get_database_schema() -> dict[str, set[str]]:
    """Read actual column names for every allowed dbo table/view."""
    schema: dict[str, set[str]] = {}

    for object_name in ALLOWED_OBJECTS:
        columns = inspector.get_columns(object_name, schema="dbo")
        schema[object_name.lower()] = {
            column["name"].lower() for column in columns
        }

    return schema


DATABASE_SCHEMA = get_database_schema()

# =====================================================
# 5. BUILD SQL PROMPT
# =====================================================

SCHEMA_DESCRIPTION = """
DATABASE: OlistAnalytics
DBMS: Microsoft SQL Server
SCHEMA: dbo

Use the following analytical views as the primary sources:

1. dbo.vw_monthly_sales
   - sales_year
   - sales_month
   - total_orders
   - total_items
   - total_product_revenue
   - total_freight
   - total_item_value

2. dbo.vw_order_item_detail
   - order_id
   - customer_id
   - customer_city
   - customer_state
   - order_status
   - order_purchase_timestamp
   - order_delivered_customer_date
   - order_estimated_delivery_date
   - order_item_id
   - product_id
   - product_category_name
   - product_category_name_english
   - seller_id
   - seller_city
   - seller_state
   - price
   - freight_value
   - total_item_value

3. dbo.vw_product_performance
   - product_id
   - product_category_name
   - product_category_name_english
   - total_items_sold
   - total_orders
   - total_revenue
   - avg_selling_price

4. dbo.vw_seller_performance
   - seller_id
   - seller_city
   - seller_state
   - total_orders
   - total_items_sold
   - total_revenue
   - avg_freight_value

5. dbo.vw_delivery_performance
   - order_id
   - customer_id
   - order_status
   - order_purchase_timestamp
   - order_delivered_customer_date
   - order_estimated_delivery_date
   - actual_delivery_days
   - estimated_delivery_days
   - delivery_delay_days
   - delivery_status

6. dbo.vw_review_performance
   - review_id
   - order_id
   - review_score
   - review_comment_title
   - review_comment_message
   - review_creation_date
   - review_answer_timestamp
   - review_sentiment_category

7. dbo.vw_order_payment_summary
   - order_id
   - payment_count
   - total_payment
   - avg_installments
   - payment_methods

BUSINESS RULES:
- vw_monthly_sales is already aggregated to one row per year/month.
- For monthly order counts, select total_orders directly. NEVER use order_id,
  COUNT(DISTINCT order_id), or SUM(total_orders) on vw_monthly_sales.
- For monthly product revenue, select total_product_revenue directly.
- For month-over-month comparisons, use LAG(total_orders) OVER
  (ORDER BY sales_year, sales_month). Do not self-join this monthly view.
- Product category revenue comes from vw_product_performance, using
  SUM(total_revenue) grouped by product_category_name_english when needed.
- Seller performance comes from vw_seller_performance. total_orders is already
  available; do not join sellers and orders for seller performance.
- Average delivery time is AVG(actual_delivery_days) from
  vw_delivery_performance; exclude NULL actual_delivery_days.
- Review and delivery analysis can join vw_review_performance and
  vw_delivery_performance on order_id. Aggregate at order level first if needed
  to avoid duplicate rows.
- Orders by customer state use vw_order_item_detail and COUNT(DISTINCT order_id)
  grouped by customer_state.
- Never invent columns or relationships. Use only columns listed above.
"""


def build_sql_prompt(user_question: str, previous_error: str | None = None) -> str:
    retry_context = ""
    if previous_error:
        retry_context = f"""

PREVIOUS ATTEMPT FAILED:
{previous_error}

Generate a corrected query. Do not repeat the same error.
"""

    return f"""You are an expert Microsoft SQL Server T-SQL business data analyst.

DATABASE SCHEMA AND BUSINESS RULES:
{SCHEMA_DESCRIPTION}

ADDITIONAL PROJECT CONTEXT:
{AGENT_CONTEXT}

STRICT SQL OUTPUT RULES:

1. Return exactly one executable Microsoft SQL Server T-SQL SELECT statement.
2. Use only dbo analytical views listed in the schema above.
3. Use only columns explicitly listed for the selected view(s).
4. Never use SELECT *.
5. Never generate INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE, EXEC,
   SELECT INTO, or any data-modification statement.
6. Use SQL Server syntax exclusively.
   - Use SELECT TOP (N), never LIMIT.
   - Do not use ILIKE, backticks, or PostgreSQL/MySQL-specific syntax.
   - Use SQL Server-compatible functions and expressions.
7. If the user asks for Top 10, use TOP (10).
   If no row count is requested, use TOP ({MAX_ROWS}).
   Never return more than {MAX_ROWS} rows.
8. ORDER BY must appear at the end of the final query.
9. Do not reference an alias before it is defined.
10. Qualify columns with table aliases whenever more than one table source exists.
11. Never invent table names, column names, values, or relationships.
12. Never hardcode analytical results, counts, totals, or statistics.
    Always calculate them from the actual database.
13. Never fabricate missing categories or append manually invented rows.
14. Use UNION or UNION ALL only when logically necessary.
    Every SELECT in a UNION must return the same number of compatible columns.
    Apply ORDER BY only once, at the end of the complete UNION query.
15. Do not use LIMIT, even after UNION.
16. For vw_monthly_sales, use total_orders and total_product_revenue directly.
    Do not count order_id or aggregate those monthly metrics again.
17. For month-over-month comparisons, use a CTE with LAG() OVER
    (ORDER BY sales_year, sales_month). Name the LAG output explicitly,
    then reference that output from the outer SELECT.
18. Avoid unnecessary joins and avoid double counting.
19. Do not include Markdown fences, explanations, or text outside SQL.
20. Do not create aliases containing spaces or bracketed display labels.
21. Generate a query that directly answers the user's question.
    Do not add arbitrary filters or exclusions unless requested or
    required by the business rules.

USER QUESTION:
{user_question}
{retry_context}

Return only the SQL query.
"""

# =====================================================
# 6. SQL EXTRACTION AND VALIDATION
# =====================================================


def extract_sql(text: str) -> str:
    """Extract a single SQL statement from the model response."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Respons model kosong.")

    content = text.strip()
    fenced = re.search(r"```(?:sql|tsql)?\s*(.*?)```", content, flags=re.I | re.S)
    if fenced:
        content = fenced.group(1).strip()
    else:
        content = re.sub(r"^```(?:sql|tsql)?\s*", "", content, flags=re.I)
        content = re.sub(r"\s*```$", "", content).strip()

    # If the model adds a short preamble, start at the first SELECT/WITH.
    match = re.search(r"\b(SELECT|WITH)\b", content, flags=re.I)
    if not match:
        raise ValueError("Respons model tidak mengandung SELECT/WITH.")
    content = content[match.start():].strip()

    # Remove trailing semicolons only; reject multiple statements in validator.
    return content.rstrip().rstrip(";").strip()


def _output_columns(scope) -> set[str]:
    """Column names exposed by a CTE or derived-table scope."""
    names = set()
    for select_expression in scope.expression.selects:
        alias = select_expression.alias_or_name
        if alias:
            names.add(alias.lower())
        elif isinstance(select_expression, exp.Column):
            names.add(select_expression.name.lower())
    return names


def _source_column_names(source) -> set[str] | None:
    """Return known columns for a SQLGlot Table or derived Scope."""
    if isinstance(source, exp.Table):
        name = source.name.lower()
        return DATABASE_SCHEMA.get(name)
    if hasattr(source, "expression") and hasattr(source, "sources"):
        return _output_columns(source)
    return None


def validate_column_schema(ast) -> tuple[bool, str]:
    """Validate referenced columns against real dbo schemas and CTE outputs."""
    errors: list[str] = []

    try:
        scopes = list(traverse_scope(ast))
    except Exception as error:
        return False, f"Gagal memeriksa scope SQL: {error}"

    # SQLGlot scope validation handles aliases, joins, CTEs and subqueries.
    for scope in scopes:
        sources = scope.sources
        available_by_alias: dict[str, set[str] | None] = {}
        for alias, source in sources.items():
            available_by_alias[alias.lower()] = _source_column_names(source)

        select_aliases = {
            expression.alias.lower()
            for expression in scope.expression.selects
            if isinstance(expression, exp.Alias) and expression.alias
        }

        for column in scope.columns:
            name = column.name.lower()
            qualifier = column.table.lower() if column.table else ""

            if name == "*":
                continue

            # ORDER BY may legally refer to a SELECT-list alias.
            if not qualifier and name in select_aliases:
                continue

            if qualifier:
                source_columns = available_by_alias.get(qualifier)
                if source_columns is None:
                    # A source may be an unsupported derived expression; do not
                    # guess its schema. SQL Server will still validate it at execution.
                    continue
                if name not in source_columns:
                    errors.append(
                        f"Kolom '{column.name}' tidak tersedia pada sumber '{qualifier}'."
                    )
            else:
                known_sources = [cols for cols in available_by_alias.values() if cols is not None]
                matches = sum(1 for cols in known_sources if name in cols)
                if matches == 0 and known_sources:
                    errors.append(
                        f"Kolom '{column.name}' tidak ditemukan pada objek yang digunakan."
                    )
                elif matches > 1:
                    errors.append(
                        f"Kolom '{column.name}' ambigu. Gunakan alias tabel secara eksplisit."
                    )

    if errors:
        return False, "Schema validation gagal:\n- " + "\n- ".join(dict.fromkeys(errors))
    return True, "Kolom sesuai dengan schema database."


def validate_sql(query: str) -> tuple[bool, str]:
    if not isinstance(query, str) or not query.strip():
        return False, "Query kosong."

    try:
        statements = sqlglot.parse(query, read="tsql")
        if len(statements) != 1 or statements[0] is None:
            return False, "Hanya satu SQL statement diperbolehkan."

        ast = statements[0]
        if not isinstance(ast, exp.Query):
            return False, "Hanya SELECT/WITH SELECT yang diperbolehkan."

        # Reject commands and SELECT INTO.
        if ast.find(exp.Into):
            return False, "SELECT INTO tidak diperbolehkan."

        for node in ast.walk():
            if isinstance(node, (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Alter, exp.Command)):
                return False, "Statement modifikasi/perintah tidak diperbolehkan."

        cte_names = {cte.alias_or_name.lower() for cte in ast.find_all(exp.CTE)}
        for table in ast.find_all(exp.Table):
            if not isinstance(table.this, exp.Identifier):
                return False, "Table-valued function tidak diperbolehkan."

            table_name = table.name.lower()
            if table_name in cte_names:
                continue
            if table_name not in ALLOWED_OBJECTS:
                return False, f"Objek database tidak dikenal: {table.name}"

            if table.db and table.db.lower() != "dbo":
                return False, "Hanya schema dbo yang diperbolehkan."
            if table.catalog:
                return False, "Cross-database query tidak diperbolehkan."

        forbidden_functions = {
            "openrowset", "openquery", "opendatasource", "xp_cmdshell", "sp_executesql"
        }
        for function in ast.find_all(exp.Anonymous):
            if function.name.lower() in forbidden_functions:
                return False, "Fungsi database tidak diperbolehkan."

        columns_ok, columns_message = validate_column_schema(ast)
        if not columns_ok:
            return False, columns_message

        return True, "Query lolos validasi SQL dan schema."

    except Exception as error:
        return False, f"SQL gagal diparse: {error}"

# =====================================================
# 7. GENERATE SQL USING OLLAMA WITH ONE CORRECTION RETRY
# =====================================================


def _ollama_generate(prompt: str) -> str:
    return _shared_chat(
        [{"role": "user", "content": prompt}],
        temperature=0,
        num_predict=1024,
        timeout=OLLAMA_TIMEOUT,
        label="agent.sql",
    )


def generate_sql(user_question: str, previous_error: str | None = None) -> dict:
    last_sql = None
    last_message = "SQL belum berhasil dibuat."
    correction_error = previous_error

    for attempt in range(1, MAX_SQL_ATTEMPTS + 1):
        try:
            raw_response = _ollama_generate(
                build_sql_prompt(user_question, correction_error)
            )
            last_sql = extract_sql(raw_response)
            is_valid, last_message = validate_sql(last_sql)

            if is_valid:
                return {
                    "success": True,
                    "sql": last_sql,
                    "message": last_message,
                    "attempt": attempt,
                }

            correction_error = last_message

        except Exception as error:
            last_message = str(error)
            correction_error = last_message

    return {
        "success": False,
        "sql": last_sql,
        "message": last_message,
        "attempt": MAX_SQL_ATTEMPTS,
    }

# =====================================================
# 8. EXECUTE SQL
# =====================================================


def execute_sql(query: str) -> dict:
    is_valid, message = validate_sql(query)
    if not is_valid:
        return {
            "success": False,
            "message": message,
            "data": None,
            "row_count": 0,
            "execution_time": 0,
        }

    raw_conn = None
    cursor = None
    start_time = time.time()

    try:
        raw_conn = engine.raw_connection()
        raw_conn.timeout = QUERY_TIMEOUT
        cursor = raw_conn.cursor()
        cursor.execute(query)

        if cursor.description is None:
            raise ValueError("Query tidak menghasilkan result set.")

        columns = [column[0] for column in cursor.description]
        rows = cursor.fetchmany(MAX_ROWS + 1)

        if len(rows) > MAX_ROWS:
            return {
                "success": False,
                "message": f"Hasil melebihi batas {MAX_ROWS} baris.",
                "data": None,
                "row_count": len(rows),
                "execution_time": round(time.time() - start_time, 3),
            }

        dataframe = pd.DataFrame.from_records(rows, columns=columns)
        return {
            "success": True,
            "message": "Query berhasil dijalankan.",
            "data": dataframe,
            "row_count": len(dataframe),
            "execution_time": round(time.time() - start_time, 3),
        }

    except Exception as error:
        return {
            "success": False,
            "message": str(error),
            "data": None,
            "row_count": 0,
            "execution_time": round(time.time() - start_time, 3),
        }

    finally:
        if cursor is not None:
            cursor.close()
        if raw_conn is not None:
            raw_conn.rollback()
            raw_conn.close()

# =====================================================
# 9. GENERATE BUSINESS INSIGHT
# =====================================================


def generate_insight(user_question: str, dataframe: pd.DataFrame) -> str:
    if dataframe is None or dataframe.empty:
        return "Tidak ada data yang dapat dianalisis."

    sample = dataframe.head(50).to_string(index=False)
    prompt = f"""Kamu adalah AI Business Data Analyst.

PERTANYAAN:
{user_question}

JUMLAH BARIS HASIL:
{len(dataframe)}

DATA HASIL SQL:
{sample}

INSTRUKSI:
1. Jawab dalam bahasa Indonesia.
2. Gunakan angka yang tersedia saja.
3. Jangan mengarang nilai atau penyebab.
4. Jangan menyimpulkan total seluruh data dari sampel.
5. Jika data yang diberikan merupakan sampel, jelaskan keterbatasannya.
6. Berikan ringkasan hasil, temuan utama, dan kesimpulan bisnis.
"""

    try:
        return _shared_chat(
            [{"role": "user", "content": prompt}],
            temperature=0,
            num_predict=700,
            timeout=OLLAMA_TIMEOUT,
            label="agent.insight",
        )
    except Exception as error:
        return f"Gagal menghasilkan insight: {error}"

# =====================================================
# 10. MAIN AI ANALYTICS AGENT
# =====================================================


def ask_analytics_agent(user_question: str) -> dict:
    last_sql = None
    last_error = None

    # Up to two full attempts: generate -> validate -> execute.
    # If SQL Server rejects the first query, the error is fed back to Qwen.
    for attempt in range(1, MAX_SQL_ATTEMPTS + 1):
        sql_result = generate_sql(user_question, previous_error=last_error)

        if not sql_result["success"]:
            return {
                "success": False,
                "stage": "SQL Generation / Validation",
                "message": sql_result["message"],
                "sql": sql_result.get("sql"),
                "data": None,
                "insight": None,
            }

        last_sql = sql_result["sql"]
        execution = execute_sql(last_sql)

        if execution["success"]:
            insight = generate_insight(user_question, execution["data"])
            return {
                "success": True,
                "stage": "Completed",
                "message": "Analisis berhasil.",
                "sql": last_sql,
                "data": execution["data"],
                "insight": insight,
                "row_count": execution["row_count"],
                "execution_time": execution["execution_time"],
            }

        last_error = execution["message"]

    return {
        "success": False,
        "stage": "SQL Execution",
        "message": (
            f"Query gagal setelah {MAX_SQL_ATTEMPTS} percobaan. "
            f"Error terakhir: {last_error}"
        ),
        "sql": last_sql,
        "data": None,
        "insight": None,
    }