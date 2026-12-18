import pandas as pd
import os
import math

# =========================
# Configurações
# =========================

csv_file = "top_15000_retention_EBM_IDs.csv"
template_file = "template-oxa23.yaml"

pasta_base = "../../../3_Triagem"

# Ler CSV
df = pd.read_csv(csv_file)

# Quantidade de linhas do CSV
n_linhas = len(df)

# Quantidade de pastas desejada
n_pastas = 4


# =========================
# Calcular divisão
# =========================

# Quantidade máxima de YAMLs por pasta
yaml_por_pasta = math.ceil(n_linhas / n_pastas)

print(f"Total de linhas: {n_linhas}")
print(f"Número de pastas: {n_pastas}")
print(f"Máximo de YAMLs por pasta: {yaml_por_pasta}")


# =========================
# Ler template YAML
# =========================

with open(template_file, "r") as f:
    template = f.read()


# =========================
# Gerar YAMLs
# =========================

for i, (_, row) in enumerate(df.iterrows()):

    # Descobrir em qual pasta colocar
    numero_pasta = (i // yaml_por_pasta) + 1

    pasta_saida = os.path.join(
        pasta_base,
        f"yamls_{numero_pasta}"
    )

    os.makedirs(pasta_saida, exist_ok=True)

    # Substituir SMILES no template
    conteudo = template.replace(
        "SMILES",
        str(row["Clean SMILES"])
    )

    # Catalog ID será o nome do arquivo
    catalog_id = str(row["Catalog ID"])

    # Evitar problemas com "/" ou "\" no nome
    #catalog_id = catalog_id.replace("/", "_").replace("\\", "_")

    arquivo_saida = os.path.join(
        pasta_saida,
        f"{catalog_id}.yaml"
    )

    # Salvar YAML
    with open(arquivo_saida, "w") as f:
        f.write(conteudo)


