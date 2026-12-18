import pandas as pd
import os

# Ler CSV
df = pd.read_csv("top_15000_retention_EBM_IDs.csv", skiprows=1)

# Ler template YAML
with open("template-oxa23.yaml", "r") as f:
    template = f.read()

# Criar pasta de saída
os.makedirs("triagem_enamine/yamls", exist_ok=True)

# Gerar um YAML para cada linha
for _, row in df.iterrows():
    conteudo = template.replace("Clean SMILES", str(row["Clean SMILES"]))

    catalog_id = str(row["Catalog ID"])top_15000_retention_EBM.csv

    # Remover caracteres problemáticos para nomes de arquivos
    #catalog_id = catalog_id.replace("/", "_").replace("\\", "_")

    arquivo_saida = f"triagem_enamine/yamls/{catalog_id}.yaml"

    with open(arquivo_saida, "w") as f:
        f.write(conteudo)

