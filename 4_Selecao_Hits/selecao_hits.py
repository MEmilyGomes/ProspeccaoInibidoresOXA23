# Script concebido para rodar em HPC para definição das melhores moléculas a serem analisadas 
# com seus respectivos clusteres de similaridade e de UMAPs anotados desde a biblioteca inicial 
# de diversidade até os leads selecionados

import os
import random as rd
import numpy as np
import pandas as pd
from math import sqrt

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina

import locale
import umap
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm

bib_input_file = "df-hit_entry-rules_final.csv"
bib_output_file = "df-hit_entry-rules_final-umap.csv"
entry_file = "df-hit_entry-rules_final_filtered.csv"
input_file = "boltz_affinity_dataset.csv"
dists_file = "boltz_affinity_dataset_distances.csv"
presel_file = "boltz_preselected_clustered.csv"
est_sim_csv = "estatisticas_similaridade.csv"
resumo_clusters_csv = "resumo_clusters.csv"
ref_vs_ids_file = "top_15000_retention_EBM_IDs.csv"

pasta_similaridades = "similaridades"
os.makedirs(pasta_similaridades, exist_ok=True)

semente = 200404

prob_media_limite = 0.6 # limite inferior
distancia_limite_1 = 5.0 # limite superior (Å) para análise de top moléculas que impedem estericamente o bolso
distancia_limite_2 = 3.0 # limite superior (Å) para análise de top moléculas que ocupam o bolso do CO2
tanimoto_limite = 0.25 # similaridade mínima para incorporação por cluster

atomos_referencia = [
    {"chainID": "A", "resid": 48, "name": "NZ"}, # lisina catalítica
    {"chainID": "A", "resid": 131, "name": "NE1"}, # triptofano estabilizador de carbamato
]

ligand_chain = "B"

df = pd.read_csv(dists_file) # parte do dataframe com distâncias calculadas

biblioteca = pd.read_csv(bib_input_file)
entry_df = pd.read_csv(entry_file)
retencao_pre_vs_df = pd.read_csv(ref_vs_ids_file)
distancias_df = pd.read_csv(dists_file)
distancias_filtradas_df = distancias_df[distancias_df["distancia_media_minima"] <= distancia_limite_1].copy()

# Pré-seleciona estruturas que satisfazem ambos os critérios
pre_selecionadas = df[(df["distancia_media_minima"] <= distancia_limite_1) &
                      (df["affinity_probability_binary"] >= prob_media_limite)].copy()

# Reseta o índice considerando apenas as moléculas mantidas
pre_selecionadas = pre_selecionadas.reset_index(drop=True) 

# Reconstrói o rank apenas com as moléculas pré-selecionadas
pre_selecionadas["rank"] = range(1, len(pre_selecionadas) + 1)

print(f"Pré-selecionadas (probabilidade ≥ {prob_media_limite} e distância ≤ {distancia_limite_1}): {len(pre_selecionadas)}")
print()

# Top 10
top10_1 = pre_selecionadas.head(10)

# Grava o pertencimento ao top no dataset de pré-seleção
pre_selecionadas["top10_dist1"] = pre_selecionadas["Catalog ID"].isin(top10_1["Catalog ID"])

pre_selecionadas_2 = df[(df["distancia_media_minima"] <= distancia_limite_2) &
                        (df["affinity_probability_binary"] >= prob_media_limite)].copy()

pre_selecionadas_2 = pre_selecionadas_2.reset_index(drop=True)
pre_selecionadas_2["rank"] = range(1, len(pre_selecionadas_2) + 1)

print(f"Pré-selecionadas (probabilidade ≥ {prob_media_limite} e distância ≤ {distancia_limite_2} Å): {len(pre_selecionadas_2)}")
print()

top10_2 = pre_selecionadas_2.head(10)

pre_selecionadas["top10_dist2"] = pre_selecionadas["Catalog ID"].isin(top10_2["Catalog ID"])

# Gera fingerprints Morgan (ECFP4)
gerador_morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

mols = [Chem.MolFromSmiles(smiles) for smiles in pre_selecionadas["Clean SMILES"]]

fingerprints = [gerador_morgan.GetFingerprint(mol) for mol in mols]

# Calcula as distâncias de Tanimoto
distancias_tanimoto = []

for i in range(1, len(fingerprints)):
    similaridades = DataStructs.BulkTanimotoSimilarity(fingerprints[i], fingerprints[:i])
    distancias_tanimoto.extend([1 - sim for sim in similaridades])

# Clusterização Butina
distancia_tanimoto_limite = 1 - tanimoto_limite

clusters = Butina.ClusterData(distancias_tanimoto, len(fingerprints), distancia_tanimoto_limite, isDistData=True)

print(f"Clusters encontrados: {len(clusters)}")

# Ordena os clusters em ordem decrescente pelo máximo de probabilidade de ligação de seus elementos
clusters = sorted(clusters, reverse=True,
                  key=lambda cluster: np.max([pre_selecionadas.iloc[idx]["affinity_probability_binary"] for idx in cluster]))

cluster_id = {}
cluster_size = {}

for i, cluster in enumerate(clusters, start=1):
    for idx in cluster:
        cluster_id[idx] = i
        cluster_size[idx] = len(cluster)

pre_selecionadas["cluster"] = [cluster_id[i] for i in range(len(pre_selecionadas))]
pre_selecionadas["cluster_size"] = [cluster_size[i] for i in range(len(pre_selecionadas))]
pre_selecionadas = pre_selecionadas.sort_values(["cluster", "rank"]) # já ordena por classificação do grupo e da molécula
ns_clusters = list(range(1, len(clusters) + 1)) # IDs dos clusters respeitando a ordem de probabilidade máxima

# Faz a análise das moléculas pré-selecionadas clusterizadas junto às top 10 próximas ao bolso e que entram no bolso
clusters_1 = set(pre_selecionadas.loc[pre_selecionadas["Catalog ID"].isin(top10_1["Catalog ID"]), "cluster"])
moleculas_clusters_1 = pre_selecionadas[pre_selecionadas["cluster"].isin(clusters_1)].copy()

clusters_2 = set(pre_selecionadas.loc[pre_selecionadas["Catalog ID"].isin(top10_2["Catalog ID"]), "cluster"])
moleculas_clusters_2 = pre_selecionadas[pre_selecionadas["cluster"].isin(clusters_2)].copy()

print(f"Clusters com moléculas top 10 de distâncias abaixo de {distancia_limite_1} Å: {len(clusters_1)}")
print(f"Moléculas pré-selecionadas nesses grupos: {len(moleculas_clusters_1)}")
print()
print(f"Clusters com moléculas top 10 de distâncias abaixo de {distancia_limite_2} Å: {len(clusters_2)}")
print(f"Moléculas pré-selecionadas nesses grupos: {len(moleculas_clusters_2)}")
print()

# Faz a análise unificada para comparar ao conjunto total de pré-selecionadas quantas serão olhadas
clusters_uniao = clusters_1.union(clusters_2)
moleculas_clusters_uniao = pre_selecionadas[pre_selecionadas["cluster"].isin(clusters_uniao)].copy()

print(f"Clusters com moléculas top 10 dos dois conjuntos: {len(clusters_uniao)}")
print(f"Moléculas pré-selecionadas nesses grupos: {len(moleculas_clusters_uniao)}")

clusters_comuns = clusters_1.intersection(clusters_2)
print(f"Clusters presentes nos dois critérios: {len(clusters_comuns)}")

# Resumo dos clusters
resumo_clusters = (pre_selecionadas.groupby("cluster")
                   .agg(tamanho=("cluster", "size"), probabilidade_maxima=("affinity_probability_binary", "max"),
                        probabilidade_minima=("affinity_probability_binary", "min"),
                        probabilidade_media=("affinity_probability_binary", "mean"), 
                        probabilidade_mediana=("affinity_probability_binary", "median"),
                        desvio_padrao=("affinity_probability_binary", "std")).reset_index()
                   .sort_values("probabilidade_maxima", ascending=False))

# Salvamento em CSV
resumo_clusters.to_csv(resumo_clusters_csv, index=False)

plt.rcParams.update({
    "font.size": 18,
    "font.family": "sans-serif",
    "axes.titlesize": 22,
    "axes.labelsize": 20,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 18,
    "axes.linewidth": 1.5,
    "xtick.major.width": 1.5,
    "ytick.major.width": 1.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "axes.formatter.use_locale": True,
    "lines.markeredgewidth": 2,
    "figure.figsize": (8, 5),
    "figure.dpi": 600,
    "savefig.dpi": 600,
})

# Converte as fingerprints de Morgan da biblioteca de diversidade para uma matriz binária utilizada pelo UMAP
bib_mols = [Chem.MolFromSmiles(s) for s in biblioteca["SMILES_Without_Salt"].dropna()]

bib_fingerprints = [gerador_morgan.GetFingerprint(m) for m in bib_mols if m is not None]

X_biblioteca = np.zeros((len(bib_fingerprints), 2048), dtype=np.uint8)

for i, fp in enumerate(bib_fingerprints):
    DataStructs.ConvertToNumpyArray(fp, X_biblioteca[i])

# Ajusta o UMAP utilizando apenas a biblioteca de diversidade
reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.15, metric="jaccard", compatibility_layout=True,
                    n_jobs=1, random_state=semente, transform_seed=semente)

bib_embedding = reducer.fit_transform(X_biblioteca)

# Salva as coordenadas UMAP da biblioteca utilizada no ajuste
biblioteca["UMAP1"] = bib_embedding[:, 0]
biblioteca["UMAP2"] = bib_embedding[:, 1]

# Salva os resultados com variáveis do plot de UMAP para pré-seleção
biblioteca.to_csv(bib_output_file, index=False)

# Projeta as moléculas pré-selecionadas no espaço UMAP já ajustado
pre_mols = [Chem.MolFromSmiles(s) for s in pre_selecionadas["Clean SMILES"]]

pre_fingerprints = [gerador_morgan.GetFingerprint(m) for m in pre_mols if m is not None]

X_pre = np.zeros((len(pre_fingerprints), 2048), dtype=np.uint8)

for i, fp in enumerate(pre_fingerprints):
    DataStructs.ConvertToNumpyArray(fp, X_pre[i])

pre_embedding = reducer.transform(X_pre)

# Salva as coordenadas UMAP das moléculas pré-selecionadas
pre_selecionadas["UMAP1"] = pre_embedding[:, 0]
pre_selecionadas["UMAP2"] = pre_embedding[:, 1]

# Salva os resultados com variáveis do plot de UMAP para pré-seleção
pre_selecionadas.to_csv(presel_file, index=False)

print("UMAP ajustado na biblioteca de diversidade e projetado para as pré-selecionadas.")

# Distribuição dos clusters no espaço químico
n_cls = len(clusters)
cmap = plt.get_cmap("turbo", n_cls)

bounds = np.arange(0.5, n_cls + 1.5, 1)
norm = BoundaryNorm(bounds, cmap.N)

fig, ax = plt.subplots()

scatter = ax.scatter(pre_selecionadas["UMAP1"], pre_selecionadas["UMAP2"], c=pre_selecionadas["cluster"],
                     cmap=cmap, norm=norm, s=100, alpha=0.85)

ax.set_xlabel("UMAP 1")
ax.set_ylabel("UMAP 2")

cbar = fig.colorbar(scatter, ticks=range(1, n_cls + 1, 3))
cbar.set_label("Cluster")
cbar.minorticks_off()

plt.tight_layout()
plt.savefig("UMAP_clusters.png", bbox_inches="tight", dpi=600)
plt.show()

# Destaca os clusters que contêm moléculas do top 10 com distância 1
fig, ax = plt.subplots()

clusters_top10_1 = sorted(pre_selecionadas.loc[pre_selecionadas["top10_dist1"], "cluster"].unique())

paleta_5_cores = [
    "#440154",  # Roxo escuro  do Viridis
    "#2ca02c",  # Verde brilhante
    "#ff7f0e",  # Laranja escuro
    "#e377c2",  # Rosa / Magenta
    "#1f77b4"   # Azul claro
]

cores_clusters = {cluster: paleta_5_cores[i % len(paleta_5_cores)] for i, cluster in enumerate(clusters_top10_1)}
cor_pre = "lightgray"

ax.scatter(pre_selecionadas.loc[~pre_selecionadas["cluster"].isin(clusters_top10_1), "UMAP1"],
           pre_selecionadas.loc[~pre_selecionadas["cluster"].isin(clusters_top10_1), "UMAP2"],
           color=cor_pre, alpha=1, s=100)

handles = []

for cluster in clusters_top10_1:
    cor = cores_clusters[cluster]

    mask = pre_selecionadas["cluster"] == cluster

    ax.scatter(pre_selecionadas.loc[mask, "UMAP1"], pre_selecionadas.loc[mask, "UMAP2"],
               color=cor, s=100, alpha=0.70)

    handles.append(plt.Line2D([0], [0], marker="o", linestyle="", markersize=15, color=cor, label=f"Cluster {cluster}"))
    
handles.append(plt.Line2D([0], [0], marker="*", linestyle="", markersize=15, markerfacecolor="white",
                          markeredgecolor="black", color="black", linewidth=0.2, 
                          label=f"Top 10 ≤ {distancia_limite_1} Å".replace(".", ",")))

handles.append(plt.Line2D([0], [0], marker="o", linestyle="", markersize=15, markerfacecolor=cor_pre,
                          markeredgecolor=cor_pre, color=cor_pre, linewidth=0.2, label="Pré-selecionada"))

top10_1_plot = pre_selecionadas[pre_selecionadas["top10_dist1"]]

for _, linha in top10_1_plot.iterrows():
    ax.scatter(linha["UMAP1"], linha["UMAP2"], color=cores_clusters[linha["cluster"]], marker="*",
               s=120, alpha=1.0, edgecolors="white", linewidth=1, zorder=10)

ax.set_xlabel("UMAP 1")
ax.set_ylabel("UMAP 2")

ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)

plt.savefig("UMAP_clusters_top10_dist1.png", bbox_inches="tight")
plt.show()

# Destaca os clusters que contêm moléculas do top 10 com distância 2
fig, ax = plt.subplots()

clusters_top10_2 = sorted(pre_selecionadas.loc[pre_selecionadas["top10_dist2"], "cluster"].unique())

paleta_5_cores = [
    "#440154",  # Roxo escuro  do Viridis
    "#2ca02c",  # Verde brilhante
    "#ff7f0e",  # Laranja escuro
    "#e377c2",  # Rosa / Magenta
    "#1f77b4"   # Azul claro
]

cores_clusters = {cluster: paleta_5_cores[i % len(paleta_5_cores)] for i, cluster in enumerate(clusters_top10_2)}
cor_pre = "lightgray"

ax.scatter(pre_selecionadas.loc[~pre_selecionadas["cluster"].isin(clusters_top10_2), "UMAP1"],
           pre_selecionadas.loc[~pre_selecionadas["cluster"].isin(clusters_top10_2), "UMAP2"],
           color=cor_pre, alpha=1, s=100)

handles = []

for cluster in clusters_top10_2:
    cor = cores_clusters[cluster]

    mask = pre_selecionadas["cluster"] == cluster

    ax.scatter(pre_selecionadas.loc[mask, "UMAP1"], pre_selecionadas.loc[mask, "UMAP2"],
               color=cor, s=100, alpha=0.70)

    handles.append(plt.Line2D([0], [0], marker="o", linestyle="", markersize=15, color=cor, label=f"Cluster {cluster}"))
    
handles.append(plt.Line2D([0], [0], marker="*", linestyle="", markersize=15, markerfacecolor="white",
                          markeredgecolor="black", color="black", linewidth=0.2, 
                          label=f"Top 10 ≤ {distancia_limite_2} Å".replace(".", ",")))

handles.append(plt.Line2D([0], [0], marker="o", linestyle="", markersize=15, markerfacecolor=cor_pre,
                          markeredgecolor=cor_pre, color=cor_pre, linewidth=0.2, label="Pré-selecionada"))

top10_2_plot = pre_selecionadas[pre_selecionadas["top10_dist2"]]

for _, linha in top10_2_plot.iterrows():
    ax.scatter(linha["UMAP1"], linha["UMAP2"], color=cores_clusters[linha["cluster"]], marker="*",
               s=120, alpha=1.0, edgecolors="white", linewidth=1, zorder=10)

ax.set_xlabel("UMAP 1")
ax.set_ylabel("UMAP 2")

ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)

plt.savefig("UMAP_clusters_top10_dist2.png", bbox_inches="tight")
plt.show()

# Destaca a evolução da seleção até o top 10 do primeiro critério
# Conjuntos em ordem de seleção
conjuntos = [("Regras eNTRy", entry_df, "SMILES_Without_Salt"),
             ("Modelo de retenção", retencao_pre_vs_df, "Clean SMILES"),
             ("Filtro de distância", distancias_filtradas_df, "Clean SMILES"),
             ("Distância e probabilidade", pre_selecionadas, "Clean SMILES"),]

# Coordenadas originais da biblioteca
coords = (biblioteca.drop_duplicates("SMILES_Without_Salt").set_index("SMILES_Without_Salt")[["UMAP1", "UMAP2"]])

# Escala cromática sequencial
cores = plt.cm.plasma(np.linspace(0.15, 0.95, len(conjuntos)))

fig, ax = plt.subplots(figsize=(10, 8))

# Biblioteca completa
ax.scatter(biblioteca["UMAP1"], biblioteca["UMAP2"], color="lightgray", s=50, alpha=1,
           label=f"Biblioteca (n={len(biblioteca):,})".replace(",", "."))

# Sobreposição progressiva das etapas
for (nome, df, chave), cor in zip(conjuntos, cores):

    ids = df[chave].dropna().unique()
    pontos = coords.reindex(ids).dropna()

    ax.scatter(pontos["UMAP1"], pontos["UMAP2"], color=cor, s=50, alpha=0.5, label=f"{nome} (n={len(pontos)})", zorder=2)

# Top 10 em destaque
ids_top10 = top10_1["Clean SMILES"].dropna().unique()
pontos_top10 = coords.reindex(ids_top10).dropna()

ax.scatter(pontos_top10["UMAP1"], pontos_top10["UMAP2"], color="black", marker="D", s=65, edgecolors="white", 
           linewidths=0.8, label=f"Top 10 (n={len(pontos_top10)})", zorder=10)    
    
ax.set_xlabel("UMAP 1")
ax.set_ylabel("UMAP 2")

ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, markerscale=1.8)

plt.savefig("UMAP_evolucao_selecao_dist1.png")
plt.show()

# Destaca a evolução da seleção até o top 10 do segundo critério
# Conjuntos em ordem de seleção
conjuntos = [("Regras eNTRy", entry_df, "SMILES_Without_Salt"),
             ("Modelo de retenção", retencao_pre_vs_df, "Clean SMILES"),
             ("Filtro de distância", distancias_filtradas_df, "Clean SMILES"),
             ("Distância e probabilidade", pre_selecionadas, "Clean SMILES"),]

# Coordenadas originais da biblioteca
coords = (biblioteca.drop_duplicates("SMILES_Without_Salt").set_index("SMILES_Without_Salt")[["UMAP1", "UMAP2"]])

# Escala cromática sequencial
cores = plt.cm.magma(np.linspace(0.15, 0.95, len(conjuntos)))

fig, ax = plt.subplots(figsize=(10, 8))

# Biblioteca completa
ax.scatter(biblioteca["UMAP1"], biblioteca["UMAP2"], color="lightgray", s=50, alpha=1,
           label=f"Biblioteca (n={len(biblioteca):,})".replace(",", "."))

# Sobreposição progressiva das etapas
for (nome, df, chave), cor in zip(conjuntos, cores):

    ids = df[chave].dropna().unique()
    pontos = coords.reindex(ids).dropna()

    ax.scatter(pontos["UMAP1"], pontos["UMAP2"], color=cor, s=50, alpha=0.5, label=f"{nome} (n={len(pontos)})", zorder=2)

# Top 10 em destaque
ids_top10 = top10_2["Clean SMILES"].dropna().unique()
pontos_top10 = coords.reindex(ids_top10).dropna()

ax.scatter(pontos_top10["UMAP1"], pontos_top10["UMAP2"], color="black", marker="D", s=65, edgecolors="white", 
           linewidths=0.8, label=f"Top 10 (n={len(pontos_top10)})", zorder=10)    
    
ax.set_xlabel("UMAP 1")
ax.set_ylabel("UMAP 2")

ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, markerscale=1.8)

plt.savefig("UMAP_evolucao_selecao_dist2.png")
plt.show()

def calcular_estatisticas_tanimoto(df, coluna_smiles, max_pares=None, semente=200404, retornar_similaridades=False):
    """
    Calcula estatísticas descritivas das similaridades de Tanimoto
    entre moléculas utilizando fingerprints de Morgan (ECFP4).

    Args:
        df: DataFrame contendo as estruturas moleculares.
        coluna_smiles: Nome da coluna contendo os SMILES.
        max_pares: Número máximo de pares a serem avaliados. Se None, todos os pares são utilizados.
        semente: Semente para amostragem aleatória.
        retornar_similaridades: Se True, retorna também o vetor de similaridades calculadas.

    Returns:
      Dicionário contendo:
        - numero_moleculas: Número de moléculas válidas utilizadas.
        - numero_pares: Número de pares avaliados.
        - similaridade_mediana: Mediana das similaridades de Tanimoto.
        - similaridade_media: Similaridade média de Tanimoto.
        - desvio_padrao: Desvio padrão das similaridades.
        - similaridade_minima: Menor similaridade observada.
        - similaridade_maxima: Maior similaridade observada.
        - similaridades (opcional): Vetor com todas as similaridades calculadas.
    """

    smiles = (df[coluna_smiles].dropna().drop_duplicates().tolist())

    moleculas = [Chem.MolFromSmiles(s) for s in smiles]
    moleculas = [m for m in moleculas if m is not None]

    fingerprints = [gerador_morgan.GetFingerprint(m) for m in moleculas]

    numero_moleculas = len(fingerprints)

    if numero_moleculas < 2:

        resultado = {
            "numero_moleculas": numero_moleculas,
            "numero_pares": 0,
            "similaridade_mediana": None,
            "similaridade_media": None,
            "desvio_padrao": None,
            "similaridade_minima": None,
            "similaridade_maxima": None,
        }

        if retornar_similaridades:
            resultado["similaridades"] = np.array([], dtype=np.float32)

        return resultado

    total_pares_possiveis = (numero_moleculas * (numero_moleculas - 1)) // 2

    if (max_pares is not None and total_pares_possiveis > max_pares):

        similaridades = np.empty(max_pares, dtype=np.float32)
        gerador_aleatorio = rd.Random(semente)

        for indice in range(max_pares):
            i, j = gerador_aleatorio.sample(range(numero_moleculas), 2)
            similaridades[indice] = (DataStructs.TanimotoSimilarity(fingerprints[i], fingerprints[j]))

    else:

        similaridades = np.empty(total_pares_possiveis, dtype=np.float32)
        indice = 0

        for i in range(1, numero_moleculas):

            similaridades_lote = (DataStructs.BulkTanimotoSimilarity(fingerprints[i], fingerprints[:i]))
            tamanho_lote = len(similaridades_lote)
            similaridades[indice:indice + tamanho_lote] = similaridades_lote
            
            indice += tamanho_lote

    similaridade_mediana = float(np.median(similaridades))
    similaridade_media = float(np.mean(similaridades))
    desvio_padrao = float(np.std(similaridades))
    similaridade_minima = float(np.min(similaridades))
    similaridade_maxima = float(np.max(similaridades) )

    resultado = {
        "numero_moleculas": numero_moleculas,
        "numero_pares": len(similaridades),
        "similaridade_mediana": similaridade_mediana,
        "similaridade_media": similaridade_media,
        "desvio_padrao": desvio_padrao,
        "similaridade_minima": similaridade_minima,
        "similaridade_maxima": similaridade_maxima,
    }

    if retornar_similaridades:
        resultado["similaridades"] = similaridades

    return resultado

conjuntos_analise = {
                     "bib": {"nome": "Biblioteca de diversidade", "df": biblioteca, 
                             "coluna_smiles": "SMILES_Without_Salt", "max_pares": 150_000_000,},
                     "entry": {"nome": "Após regras enTRy", "df": entry_df,
                               "coluna_smiles": "SMILES_Without_Salt", "max_pares": 150_000_000,},
                     "ret": {"nome": "Selecionadas pelo modelo de retenção", "df": retencao_pre_vs_df, 
                             "coluna_smiles": "Clean SMILES", "max_pares": None,},
                     "dist": {"nome": f"Filtro de distância ≤ {distancia_limite_1} Å", "df": distancias_filtradas_df,
                              "coluna_smiles": "Clean SMILES", "max_pares": None,},
                     "pre": {"nome": "Filtro de distância + probabilidade", "df": pre_selecionadas, 
                             "coluna_smiles": "Clean SMILES", "max_pares": None,},
                     "top10_1": {"nome": f"Top 10 ≤ {distancia_limite_1} Å", "df": top10_1,
                                 "coluna_smiles": "Clean SMILES", "max_pares": None,},
                     "top10_2": {"nome": f"Top 10 ≤ {distancia_limite_2} Å", "df": top10_2, 
                                 "coluna_smiles": "Clean SMILES", "max_pares": None,},
}

estatisticas_conjuntos = []

for id_conjunto, info in conjuntos_analise.items():

    val_sim_parquet = f"similaridades_{id_conjunto}.parquet"
    
    resultado = calcular_estatisticas_tanimoto(info["df"], info["coluna_smiles"], max_pares=info["max_pares"], 
                                               semente=semente, retornar_similaridades=True,)

    print(info["nome"])
    print(f"Moléculas: {resultado['numero_moleculas']:,}")
    print(f"Pares analisados: {resultado['numero_pares']:,}")
    print(f"Mediana: {resultado['similaridade_mediana']:.4f}")
    print(f"Média: {resultado['similaridade_media']:.4f}")
    print(f"Desvio padrão: {resultado['desvio_padrao']:.4f}")
    print(f"Mínimo: {resultado['similaridade_minima']:.4f}")
    print(f"Máximo: {resultado['similaridade_maxima']:.4f}")
    print()

    pd.DataFrame({"similaridade": resultado["similaridades"]}).to_parquet(os.path.join(pasta_similaridades, val_sim_parquet),
                                                                          index=False,)
    
    resultado.pop("similaridades")

    estatisticas_conjuntos.append({"id": id_conjunto, "conjunto": info["nome"], **resultado,})

    del resultado

estatisticas_conjuntos_df = pd.DataFrame(estatisticas_conjuntos)

estatisticas_conjuntos_df.to_csv(est_sim_csv, index=False,)