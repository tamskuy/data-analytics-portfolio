"""
check_versions.py
Jalankan di folder yang sama dengan app.py:

    python check_versions.py

Skrip ini memeriksa apakah tiap file NOVA sudah versi terbaru.
Tidak mengubah file apa pun.
"""

import importlib
import inspect
import os
import sys

FOLDER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, FOLDER)

# file -> penanda yang HARUS ada di versi terbaru
MARKERS = {
    "ollama_client.py": [
        "RUNNER_OPTIONS",
        "def warm_up_background",
        "TimeoutError(",
    ],
    "dataset_agent.py": [
        "from ollama_client import",
        "for attempt in range(1, MAX_RETRIES + 1)",
        "_find_ungrounded_terms",
        "rfm_column_aliases",
        'previous_error = (\n                f"Hasil mencapai batas',
        "build_rfm_rule_based_interpretation",
        "build_rfm_segment_table_markdown",
        "build_rfm_recommendations_markdown",
        "_rfm_fact_sections",
        "**Selisih posisi pertama dan kedua:**",
        "NOVA_RFM_AI",
    ],
    "assistant_core.py": [
        "from ollama_client import",
        "columns=None",
        "_compose_filter_followup",
        "_keeps_original_terms",
        "[NOVA REWRITE]",
    ],
    "agent.py": [
        "from ollama_client import",
    ],
    "app.py": [
        "from ollama_client import",
        "columns=list(dataframe.columns)",
        "_warm_up_ollama",
        "ASSISTANT_HEADER_HTML",
    ],
}

all_ok = True

print(f"Folder: {FOLDER}\n")

for filename, markers in MARKERS.items():
    path = os.path.join(FOLDER, filename)

    if not os.path.exists(path):
        print(f"[HILANG ] {filename} tidak ada di folder ini")
        all_ok = False
        continue

    with open(path, encoding="utf-8") as file:
        content = file.read()

    missing = [m for m in markers if m not in content]

    if missing:
        all_ok = False
        print(f"[LAMA   ] {filename}  -> belum versi terbaru")

        for marker in missing:
            print(f"            tidak ditemukan: {marker.splitlines()[0]!r}")
    else:
        print(f"[OK     ] {filename}")

# Tema (opsional tetapi disarankan).
config_path = os.path.join(FOLDER, ".streamlit", "config.toml")

if os.path.exists(config_path):
    print("[OK     ] .streamlit/config.toml (tema NOVA)")
else:
    print("[INFO   ] .streamlit/config.toml belum ada (opsional): "
          "warna aksen akan memakai merah bawaan Streamlit")

# Cek juga versi yang benar-benar di-import Python.
print("\nCek modul yang di-import:")

try:
    core = importlib.import_module("assistant_core")
    params = inspect.signature(core.detect_intent).parameters

    print(
        "  assistant_core.detect_intent punya parameter 'columns':",
        "ya" if "columns" in params else "TIDAK (file lama terbaca)",
    )

    print("  assistant_core dibaca dari:", core.__file__)

except Exception as error:
    print("  gagal import assistant_core:", error)

print()

if all_ok:
    print("Semua file sudah versi terbaru. Restart Streamlit sepenuhnya.")
else:
    print("Ada file yang masih lama. Timpa file bertanda [LAMA]/[HILANG],")
    print("lalu restart Streamlit sepenuhnya (Ctrl+C, jalankan lagi).")