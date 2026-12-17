import os
import json
import glob
import pandas as pd

base_dir = "boltz_results_yamls_5_CO2/predictions"

rows = []

for folder in os.listdir(base_dir):
    folder_path = os.path.join(base_dir, folder)

    if not os.path.isdir(folder_path):
        continue

    row = {"Catalog ID": folder}

    # affinity_*.json
    affinity_files = glob.glob(os.path.join(folder_path, "affinity_*.json"))
    if affinity_files:
        with open(affinity_files[0], "r") as f:
            affinity_data = json.load(f)

        row.update(affinity_data)

    # confidence_*.json
    confidence_files = glob.glob(os.path.join(folder_path, "confidence_*.json"))
    if confidence_files:
        with open(confidence_files[0], "r") as f:
            confidence_data = json.load(f)

        row["confidence_score"] = confidence_data.get("confidence_score")
        row["ligand_iptm"] = confidence_data.get("ligand_iptm")

    rows.append(row)

# Cria dataframe
df = pd.DataFrame(rows)

# Ordena pela melhor afinidade prevista
df = df.sort_values(
    by="affinity_probability_binary",
    ascending=False
).reset_index(drop=True)

# Rank: 1 = melhor molécula
df.insert(0, "rank", range(1, len(df) + 1))

# Salva
df.to_csv("boltz_affinity_dataset_CO2.csv", index=False)

