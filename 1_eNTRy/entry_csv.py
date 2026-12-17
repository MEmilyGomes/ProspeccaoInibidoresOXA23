import os
import sys
import gc

import pandas as pd
import numpy as np

from rdkit import Chem
from rdkit.Chem.SaltRemover import SaltRemover

import time
from datetime import datetime, timedelta

import globularidade as gb


# ============================================================
# CONFIGURAÇÃO
# ============================================================

INPUT_FILE = "Enamine_Hit_Locator_Library_plated_460160cmpds_20260802.csv"

RESULTS_DIR = "results"
CHECKPOINT_DIR = os.path.join(RESULTS_DIR, "checkpoints")

CHECKPOINT_EVERY = 5000

start_time = time.time()


# ============================================================
# IDENTIFICAÇÃO DA TASK
# ============================================================

array_task = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
array_job = os.environ.get("SLURM_ARRAY_JOB_ID", "local")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ============================================================
# CRIAÇÃO DE LOG ESCAPANDO DO LOG DE CONFORMAÇÕES DO OPENBABEL
# ============================================================

LOG_DIR = "logs"

os.makedirs(LOG_DIR, exist_ok=True)

log_file = os.path.join(
    LOG_DIR,
    f"entry_{array_job}_{array_task}.log"
)

def log(message, file):
    with open(log_file, "a", encoding="utf-8") as f:
        print(message, file=f, flush=True)

# ============================================================
# DESCOBRIR NÚMERO TOTAL DE MOLÉCULAS
# ============================================================

# O arquivo possui uma primeira linha que é ignorada pelo
# skiprows=1 original.
#
# Contamos as linhas de dados sem carregar o arquivo inteiro.

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    total_lines = sum(1 for _ in f)

# primeira linha = linha descartada
# segunda linha = cabeçalho
total_molecules = total_lines - 2

n_tasks = 5

if total_molecules < n_tasks:
    n_tasks = total_molecules


# ============================================================
# DIVISÃO DAS MOLÉCULAS ENTRE AS TASKS
# ============================================================

base_size = total_molecules // n_tasks
remainder = total_molecules % n_tasks

if array_task < remainder:
    start = array_task * (base_size + 1)
    end = start + base_size + 1
else:
    start = (
        remainder * (base_size + 1)
        + (array_task - remainder) * base_size
    )
    end = start + base_size

task_size = end - start


log(
    f"Array task {array_task}: "
    f"moléculas {start} até {end - 1} "
    f"({task_size} moléculas)",
    file=log_file
)


# ============================================================
# CAMINHO DO CHECKPOINT
# ============================================================

checkpoint_file = os.path.join(
    CHECKPOINT_DIR,
    f"checkpoint_{array_job}_{array_task}.pkl"
)

final_file = os.path.join(
    RESULTS_DIR,
    f"df-hit_entry-rules_{array_task}.csv"
)


# ============================================================
# CARREGAR CHECKPOINT OU LER BLOCO ORIGINAL
# ============================================================

def linhas_para_pular(line_number):
    """
    Define quais linhas do arquivo CSV devem ser ignoradas pelo pandas.

    Estrutura do arquivo:
        linha 0 → "sep=,"
        linha 1 → cabeçalho
        linha 2 → molécula 0
        linha 3 → molécula 1
        ...

    O objetivo é:
        - sempre ignorar a linha 0 ("sep=,");
        - manter a linha 1 (cabeçalho);
        - ignorar as moléculas que pertencem às tasks anteriores;
        - começar a leitura exatamente na molécula 'start'.
    """

    # A primeira linha contém apenas "sep=,".
    # Ela não faz parte dos dados nem do cabeçalho.
    if line_number == 0:
        return True

    # A segunda linha é o cabeçalho.
    # Precisamos mantê-la para o pandas identificar as colunas.
    if line_number == 1:
        return False

    # As moléculas começam na linha 2.
    #
    # Se start = 0:
    #   nenhuma molécula deve ser ignorada.
    #
    # Se start = 92032:
    #   devemos ignorar as moléculas 0 até 92031.
    #
    # A molécula de índice 'start' está na linha física:
    #   start + 2
    #
    # Portanto, ignoramos as linhas de 2 até start + 1.
    if line_number < start + 2:
        return True

    # A partir daqui está a primeira molécula
    # pertencente a esta task.
    return False

if os.path.exists(checkpoint_file):

    log(
        f"Checkpoint encontrado: {checkpoint_file}",
        file=log_file
    )

    df_hit = pd.read_pickle(checkpoint_file)

    log(
        f"Checkpoint carregado: {len(df_hit)} moléculas",
        file=log_file
    )

else:

    log(
        f"Lendo bloco da task {array_task}...",
        file=log_file
    )

    df_hit = pd.read_csv(
        INPUT_FILE,
        skiprows=linhas_para_pular,
        nrows=task_size
    )

    # Índice global original das moléculas
    df_hit.insert(
        0,
        "Original_Index",
        np.arange(start, end)
    )

    log(
        f"Bloco carregado: {len(df_hit)} moléculas",
        file=log_file
    )


# ============================================================
# CRIAÇÃO DA COLUNA DE MOLÉCULAS DESSALINIZADAS
# ============================================================

def clean_molecules(dataset):
    # Inicializa o removedor de sais padrão do RDKit
    remover = SaltRemover()

    smiles_clean = []
    
    for mol_smiles in dataset["SMILES"]:
        # 1. Cria o objeto inicial
        mol = Chem.MolFromSmiles(mol_smiles)

        # 2. Remove o sal diretamente do objeto RDKit (Mais rápido!)
        mol_stripped = remover.StripMol(mol)
            
        # 3. Gera o SMILES limpo para a nova coluna
        smiles_clean.append(Chem.MolToSmiles(mol_stripped))

    # Insere as duas novas colunas no DataFrame
    dataset.insert(2, "SMILES_Without_Salt", smiles_clean)


# Só cria as colunas se elas ainda não existirem.
if "SMILES_Without_Salt" not in df_hit.columns:

    log(
        "Criando SMILES sem sais...",
        file=log_file
    )

    clean_molecules(df_hit)


# ============================================================
# FLEXIBILIDADE
# ============================================================

if "Low_Flexibility" not in df_hit.columns:

    df_hit.insert(
        len(df_hit.columns),
        "Low_Flexibility",
        (df_hit["RotBonds"] <= 5).astype(int)
    )


# ============================================================
# COLUNAS DE RESULTADO DE GLOBULARIDADE - CÁLCULO MAIS CARO
# ============================================================

if "Globularity" not in df_hit.columns:
    df_hit["Globularity"] = np.nan

if "PBF" not in df_hit.columns:
    df_hit["PBF"] = np.nan

if "Low_Globularity" not in df_hit.columns:
    df_hit["Low_Globularity"] = np.nan

if "Processed" not in df_hit.columns:
    df_hit["Processed"] = False

if "Globularity_Without_Stereo" not in df_hit.columns:
    df_hit["Globularity_Without_Stereo"] = False


# ============================================================
# PROCESSAMENTO
# ============================================================

total = len(df_hit)

processed_before = int(df_hit["Processed"].sum())

log(
    f"Moléculas já processadas: "
    f"{processed_before}/{total}",
    file=log_file
)

# Carrega colunas importantes uma só vez antes do loop
# promovendo eficiência ao acessar esse dado
globularity_col = df_hit.columns.get_loc("Globularity")
pbf_col = df_hit.columns.get_loc("PBF")
low_globularity_col = df_hit.columns.get_loc("Low_Globularity")
processed_col = df_hit.columns.get_loc("Processed")
stereo_fallback_col = df_hit.columns.get_loc("Globularity_Without_Stereo")


for local_i in range(total):

    # Permite retomar de um checkpoint.
    if bool(df_hit.iloc[local_i]["Processed"]):
        continue

    global_i = int(df_hit.iloc[local_i]["Original_Index"])

    mol = df_hit.iloc[local_i]["SMILES"]
    main_mol = df_hit.iloc[local_i]["SMILES_Without_Salt"]

    # --------------------------------------------------------
    # Informação sobre sais
    # --------------------------------------------------------

    if (
        isinstance(mol, str)
        and isinstance(main_mol, str)
        and "." in mol
    ):

        log(
            f"\n{global_i + 1}ª molécula"
            f" ({local_i + 1}ª na subtabela do job array)\n"
            f"com elemento separado, "
            f"calculando para o principal.\n"
            f"MOLÉCULA COMPLEXA: {mol}\n"
            f"MOLÉCULA PRINCIPAL: {main_mol}\n",
            file=log_file
        )

    # --------------------------------------------------------
    # Globularidade
    # --------------------------------------------------------

    try:

        obmol, used_stereo_fallback = gb.smiles_to_ob(main_mol)

        glob, pbf = gb.average_properties(obmol)

        del obmol

        gc.collect()

        df_hit.iat[local_i, globularity_col] = glob
        df_hit.iat[local_i, pbf_col] = pbf

        df_hit.iat[
            local_i,
            low_globularity_col
        ] = int(glob <= 0.25)

        df_hit.iat[
            local_i,
            stereo_fallback_col
        ] = used_stereo_fallback

        df_hit.iat[
            local_i,
            processed_col
        ] = True

        if used_stereo_fallback:

            log(
                f"\nFALLBACK DE ESTEREOQUÍMICA NA "
                f"{global_i + 1}ª MOLÉCULA"
                f" ({local_i + 1}ª na subtabela do job array)\n"
                f"SMILES ORIGINAL: {mol}\n"
                f"SMILES SEM SAL: "
                f"{main_mol}\n"
                f"A estereoquímica foi removida apenas para "
                f"a geração da geometria 3D.\n",
                file=log_file
            )
    
    except Exception:
        print(
            f"\nERRO NA {global_i + 1}ª MOLÉCULA"
            f" ({local_i + 1}ª na subtabela do job array)\n"
            f"SMILES ORIGINAL: {mol}\n"
            f"SMILES SEM SAL: {main_mol}\n",
            flush=True,
            file=sys.stderr
        )

        raise        

    # --------------------------------------------------------
    # Progresso
    # --------------------------------------------------------

    processed_now = local_i + 1

    if (
        processed_now % 1000 == 0
        or processed_now == total
    ):

        elapsed = time.time() - start_time

        rate = processed_now / elapsed
        remaining = total - processed_now
        eta = remaining / rate

        eta_h, rem = divmod(int(eta), 3600)
        eta_m, eta_s = divmod(rem, 60)

        finish_time = datetime.now() + timedelta(seconds=eta)

        log(
            f"\nTask {array_task}: "
            f"{processed_now}/{total} "
            f"({100 * processed_now / total:.2f}%)\n"
            f"Velocidade média: {rate:.2f} moléculas/s\n"
            f"Tempo decorrido: "
            f"{int(elapsed)//3600:02d}:"
            f"{int(elapsed)%3600//60:02d}:"
            f"{int(elapsed)%60:02d}\n"
            f"Tempo restante estimado: "
            f"{eta_h:02d}:{eta_m:02d}:{eta_s:02d}\n"
            f"Data de término estimada: "
            f"{finish_time:%d/%m/%Y %H:%M:%S}\n",
            file=log_file
        )

    # --------------------------------------------------------
    # CHECKPOINT
    # --------------------------------------------------------

    if (
        processed_now % CHECKPOINT_EVERY == 0
        or processed_now == total
    ):

        log(
            f"Salvando checkpoint em "
            f"{processed_now}/{total}...",
            file=log_file
        )

        df_hit.to_pickle(checkpoint_file)

        log(
            f"Checkpoint salvo: {checkpoint_file}",
            file=log_file
        )

        gc.collect()


# ============================================================
# RESULTADO FINAL
# ============================================================

log(
    f"Task {array_task} terminou o processamento.",
    file=log_file
)

df_hit.to_csv(
    final_file,
    index=False
)

log(
    f"Resultado final salvo em: {final_file}",
    file=log_file
)
