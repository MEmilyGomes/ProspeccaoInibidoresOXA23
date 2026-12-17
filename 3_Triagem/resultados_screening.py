import os
import json
import glob
import pandas as pd

# Pastas com os diferentes lotes de resultados do Boltz
results_dirs = [
    "boltz_results_yamls_1/predictions",
    "boltz_results_yamls_2/predictions",
    "boltz_results_yamls_3/predictions",
    "boltz_results_yamls_4/predictions",
]

rows = []

# Percorre todos os lotes de resultados
for base_dir in results_dirs:

    for folder in os.listdir(base_dir):

        folder_path = os.path.join(base_dir, folder)

        if not os.path.isdir(folder_path):
            continue

        # O nome da pasta corresponde ao Catalog ID
        row = {"Catalog ID": folder}

        # Coleta os dados de affinity
        affinity_files = glob.glob(
            os.path.join(folder_path, "affinity_*.json")
        )

        if affinity_files:
            with open(affinity_files[0], "r") as f:
                affinity_data = json.load(f)

            row.update(affinity_data)

        # Coleta confidence_score e ligand_iptm
        confidence_files = glob.glob(
            os.path.join(folder_path, "confidence_*.json")
        )

        if confidence_files:
            with open(confidence_files[0], "r") as f:
                confidence_data = json.load(f)

            row["confidence_score"] = confidence_data.get("confidence_score")
            row["ligand_iptm"] = confidence_data.get("ligand_iptm")

        rows.append(row)

# Cria um único DataFrame com todos os resultados
df = pd.DataFrame(rows)

# Ordena pela affinity_probability_binary (maior = melhor)
df = df.sort_values(
    by="affinity_probability_binary",
    ascending=False
).reset_index(drop=True)

# Cria o ranking global
df.insert(0, "rank", range(1, len(df) + 1))

# Salva todos os resultados em um único CSV
df.to_csv("boltz_affinity_dataset.csv", index=False)

print(f"Total de moléculas: {len(df)}")
print("Arquivo salvo: boltz_affinity_dataset.csv")
