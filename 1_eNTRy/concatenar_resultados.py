import os
import glob
import pandas as pd


# ============================================================
# CONFIGURAÇÃO
# ============================================================

RESULTS_DIR = "results"

OUTPUT_ALL = os.path.join(
    RESULTS_DIR,
    "df-hit_entry-rules_final.csv"
)

OUTPUT_FILTERED = os.path.join(
    RESULTS_DIR,
    "df-hit_entry-rules_final_filtered.csv"
)


# ============================================================
# ENCONTRAR OS CSVs
# ============================================================

pattern = os.path.join(
    RESULTS_DIR,
    "df-hit_entry-rules_*.csv"
)

files = sorted(glob.glob(pattern))

print(f"Arquivos encontrados: {len(files)}")

for file in files:
    print(f"  {file}")


# ============================================================
# CONCATENAR OS DATAFRAMES
# ============================================================

dfs = []

for file in files:
    print(f"\nLendo: {file}")

    df = pd.read_csv(file)

    print(f"  Moléculas: {len(df)}")

    dfs.append(df)


df_final = pd.concat(
    dfs,
    ignore_index=True
)


# ============================================================
# SALVAR DF COMPLETO
# ============================================================

df_final.to_csv(
    OUTPUT_ALL,
    index=False
)

print("\n========================================")
print("DATAFRAME FINAL")
print("========================================")
print(f"Total de moléculas: {len(df_final)}")
print(f"Arquivo: {OUTPUT_ALL}")


# ============================================================
# APLICAR OS DOIS FILTROS
# ============================================================

df_filtered = df_final[
    (df_final["Low_Flexibility"] == True) &
    (df_final["Low_Globularity"] == True)
].copy()


# ============================================================
# RESULTADO
# ============================================================

print("\n========================================")
print("FILTRO COMBINADO")
print("========================================")

print(
    f"Moléculas com baixa flexibilidade E "
    f"baixa globularidade: {len(df_filtered)}"
)

print(
    f"Percentual do total: "
    f"{len(df_filtered) / len(df_final) * 100:.2f}%"
)


# ============================================================
# SALVAR MOLÉCULAS FILTRADAS
# ============================================================

df_filtered.to_csv(
    OUTPUT_FILTERED,
    index=False
)

print(f"\nArquivo filtrado: {OUTPUT_FILTERED}")
