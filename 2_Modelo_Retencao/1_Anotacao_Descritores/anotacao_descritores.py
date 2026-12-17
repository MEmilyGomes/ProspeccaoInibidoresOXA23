# IMPORTAÇÕES
# Básicas
import os
import sys
import math
import time
import numpy as np
import pandas as pd

# Scikit-learn
from sklearn.model_selection import train_test_split

# RDKit
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, GraphDescriptors, rdMolDescriptors, Crippen, MolSurf, AllChem, Fragments #FunctionalGroups
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.SaltRemover import SaltRemover

# FUNÇÕES
def carregar_dataframe(caminho_arquivo, linha_cabecalho=0):
    """Carrega um arquivo CSV ou XLSX removendo linhas nulas.

    Args:
        caminho_arquivo: caminho do arquivo a ser carregado (CSV ou XLSX).
        linha_cabecalho: número da linha do cabeçalho (0-indexed). Padrão é 0.

    Returns:
        DataFrame com os dados carregados sem valores ausentes.

    """
    ext = os.path.splitext(caminho_arquivo)[-1].lower()
    
    if ext in ['.xlsx', '.xls']:
        df = pd.read_excel(caminho_arquivo, header=linha_cabecalho)
        df = df.dropna()
    elif ext == '.csv':
        df = pd.read_csv(caminho_arquivo, header=linha_cabecalho)
        df = df.dropna()
    else:
        raise ValueError("Formato de arquivo não suportado. Use .csv ou .xlsx")
    
    return df

def anotar_descritores(mol):
    """Calcula um conjunto abrangente de descritores físico-químicos de uma molécula.

    Args:
      mol: Objeto molécula do RDKit (rdchem.Mol).

    Returns:
      descriptors_dict: Dicionário mapeando os nomes dos descritores (str) aos seus 
          respectivos valores numéricos.
          
    """
    
    # Pré-cálculo e análise de estrutura
    atoms = mol.GetAtoms()
    num_atoms = len(atoms)
    bonds = mol.GetBonds()
    ring_info = mol.GetRingInfo()
    rings = ring_info.AtomRings()

    # Loop de átomos
    num_H = num_C = num_N = num_O = num_F = num_P = num_S = num_Cl = num_Br = num_I = 0
    total_degree = 0
    degree_1 = degree_2 = degree_3 = degree_4 = 0
    max_degree = 0
    atoms_with_hydrogen = 0
    num_sp = num_sp2 = num_sp3 = num_sp2d = num_sp3d = num_sp3d2 = 0 
    aromatic_atoms = 0
    carbon_sp3_atoms = 0
    formal_charge = 0
    positive_atoms = 0
    negative_atoms = 0
    absolute_formal_charge = 0
    total_valence = 0
    max_valence = 0
    atom_ring_counts = []

    for a in atoms:
        atomic_num = a.GetAtomicNum()
        degree = a.GetDegree()
        is_aromatic = a.GetIsAromatic()
        hybridization = a.GetHybridization()
        charge = a.GetFormalCharge()
        valence = a.GetTotalValence()

        # Contagem por elemento
        num_H += a.GetTotalNumHs()
        if atomic_num == 6:
            num_C += 1
        elif atomic_num == 7:
            num_N += 1
        elif atomic_num == 8:
            num_O += 1
        elif atomic_num == 9:
            num_F += 1
        elif atomic_num == 15:
            num_P += 1
        elif atomic_num == 16:
            num_S += 1
        elif atomic_num == 17:
            num_Cl += 1
        elif atomic_num == 35:
            num_Br += 1
        elif atomic_num == 53:
            num_I += 1

        # Grau de conectividade
        if degree == 1:
            degree_1 += 1
        elif degree == 2:
            degree_2 += 1
        elif degree == 3:
            degree_3 += 1
        elif degree == 4:
            degree_4 += 1
        if degree > max_degree:
            max_degree = degree

        if a.GetTotalNumHs() > 0:
            atoms_with_hydrogen += 1

        # Hibridização
        if hybridization == Chem.HybridizationType.SP:
            num_sp += 1
        elif hybridization == Chem.HybridizationType.SP2:
            num_sp2 += 1
        elif hybridization == Chem.HybridizationType.SP3:
            num_sp3 += 1
            if atomic_num == 6:
                carbon_sp3_atoms += 1
        elif hybridization == Chem.HybridizationType.SP2D:
            num_sp2d += 1 
        elif hybridization == Chem.HybridizationType.SP3D:
            num_sp3d += 1 
        elif hybridization == Chem.HybridizationType.SP3D2:
            num_sp3d2 += 1

        if is_aromatic:
            aromatic_atoms += 1

        # Cargas e valências
        formal_charge += charge
        if charge > 0:
            positive_atoms += 1
        elif charge < 0:
            negative_atoms += 1
        absolute_formal_charge += abs(charge)

        total_degree += degree
        
        total_valence += valence
        if valence > max_valence:
            max_valence = valence
            
        atom_ring_counts.append(ring_info.NumAtomRings(a.GetIdx()))

    mean_degree = total_degree / num_atoms
    mean_valence = total_valence / num_atoms
    fraction_csp3 = Lipinski.FractionCSP3(mol)

    # Loop de ligações
    single_bonds = double_bonds = triple_bonds = aromatic_bonds = 0
    ring_bonds = 0

    for bond in bonds: 
        bond_type = bond.GetBondType()
        if bond_type == Chem.BondType.SINGLE:
            single_bonds += 1
        elif bond_type == Chem.BondType.DOUBLE:
            double_bonds += 1
        elif bond_type == Chem.BondType.TRIPLE:
            triple_bonds += 1
        elif bond_type == Chem.BondType.AROMATIC:
            aromatic_bonds += 1
            
        if bond.IsInRing():
            ring_bonds += 1

    non_ring_bonds = len(bonds) - ring_bonds

    # Anéis e topologia
    small_rings = 0
    normal_rings = 0
    medium_rings = 0
    macrocycles = 0

    fused_rings = 0
    fused_ring_atoms = sum(1 for count in atom_ring_counts if count >= 2)
    max_atom_ring_membership = max(atom_ring_counts, default=0)

    for ring_idx, ring in enumerate(rings):
        ring_size = len(ring)

        if ring_size <= 4:
            small_rings += 1
        elif 5 <= ring_size <= 7:
            normal_rings += 1
        elif 8 <= ring_size <= 11:
            medium_rings += 1
        else:
            macrocycles += 1

        fused_bonds_ring = ring_info.NumFusedBonds(ring_idx)
        if fused_bonds_ring > 0:
            fused_rings += 1
        
    ring_families = ring_info.NumRingFamilies()
    relevant_cycles = ring_info.NumRelevantCycles()
    ring_closures = len(bonds) - num_atoms + 1
        
    # Simetria, índices e físico-química
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    symmetric_atoms = len(ranks) - len(set(ranks))
    non_h_atoms = mol.GetNumHeavyAtoms()

    clogp = Crippen.MolLogP(mol)
    tpsa = MolSurf.TPSA(mol)
    mol_weight = Descriptors.ExactMolWt(mol)
    labute_asa = MolSurf.LabuteASA(mol)
    mol_complexity = GraphDescriptors.BertzCT(mol)
    rotatable_bonds = Lipinski.NumRotatableBonds(mol)
    mol_flexibility = rotatable_bonds / non_h_atoms

    # índices brutos de Kier
    k1 = rdMolDescriptors.CalcKappa1(mol)
    k2 = rdMolDescriptors.CalcKappa2(mol)
    # índice de flexibilidade e forma combinado de Hall-Kier (Phi)
    hall_kier_phi = (k1 * k2) / non_h_atoms

    # Vetores VSA mapeados e legíveis
    smr = rdMolDescriptors.SMR_VSA_(mol)
    slogp = rdMolDescriptors.SlogP_VSA_(mol)

    smr_labels = [
        "SMR VSA MR less than 1.29",
        "SMR VSA MR 1.29 to 1.82",
        "SMR VSA MR 1.82 to 2.24",
        "SMR VSA MR 2.24 to 2.45",
        "SMR VSA MR 2.45 to 2.75",
        "SMR VSA MR 2.75 to 3.05",
        "SMR VSA MR 3.05 to 3.63",
        "SMR VSA MR 3.63 to 3.80",
        "SMR VSA MR 3.80 to 4.00",
        "SMR VSA MR greater than 4.00",
    ]

    slogp_labels = [
        "SlogP VSA LogP less than -0.40",
        "SlogP VSA LogP -0.40 to -0.20",
        "SlogP VSA LogP -0.20 to 0.00",
        "SlogP VSA LogP 0.00 to 0.10",
        "SlogP VSA LogP 0.10 to 0.15",
        "SlogP VSA LogP 0.15 to 0.20",
        "SlogP VSA LogP 0.20 to 0.25",
        "SlogP VSA LogP 0.25 to 0.30",
        "SlogP VSA LogP 0.30 to 0.40",
        "SlogP VSA LogP 0.40 to 0.50",
        "SlogP VSA LogP 0.50 to 0.60",
        "SlogP VSA LogP greater than 0.60",
    ]

    vsa_features = {
        **{label: float(val) for label, val in zip(smr_labels, smr)},
        **{label: float(val) for label, val in zip(slogp_labels, slogp)},
    }
    
    polar_surface_fraction = tpsa / labute_asa

    # Retorno completo legível  
    return {
        # Propriedades físico-químicas
        "cLogP": clogp,
        "Topological Polar Surface Area": tpsa,
        "Labute Solvent-Accesible Surface Area": labute_asa, 
        "Polar Surface Fraction": polar_surface_fraction,
        "Molecular Weight": mol_weight,
        "Molecular Complexity": mol_complexity,
        "Molecular Flexibility": mol_flexibility,
        "Shape Index": hall_kier_phi,
        # Átomos e Elemenatos
        "Aromatic Atoms": aromatic_atoms,
        "Carbon sp3 Atoms": carbon_sp3_atoms,
        "Fraction C sp3": fraction_csp3, 
        "Symmetric atoms": symmetric_atoms,
        "Stereo Centers": len(Chem.FindMolChiralCenters(mol, includeUnassigned=True)),
        "Atoms with Hydrogen": atoms_with_hydrogen,
        # Contagem Individual de Elementos
        "Hydrogen Count": num_H,
        "Carbon Count": num_C,
        "Nitrogen Count": num_N,
        "Oxygen Count": num_O,
        "Fluorine Count": num_F,
        "Phosphorus Count": num_P,
        "Sulfur Count": num_S,
        "Chlorine Count": num_Cl,
        "Bromine Count": num_Br,
        "Iodine Count": num_I,
        # Lipinski e Conectividade
        "H-Donors": Lipinski.NumHDonors(mol),
        "H-Acceptors": Lipinski.NumHAcceptors(mol),
        "Rotatable Bonds": rotatable_bonds,
        # Graus e Valências
        "Degree 1 Atoms": degree_1,
        "Degree 2 Atoms": degree_2,
        "Degree 3 Atoms": degree_3,
        "Degree 4 Atoms": degree_4,
        "Max Degree": max_degree,
        "Mean Degree": mean_degree,
        "Total Valence": total_valence,
        "Max Valence": max_valence,
        "Mean Valence": mean_valence,
        # Hibridizações
        "sp Hybridized Atoms": num_sp,
        "sp2 Hybridized Atoms": num_sp2,
        "sp3 Hybridized Atoms": num_sp3,
        "sp2d Hybridized Atoms": num_sp2d,
        "sp3d Hybridized Atoms": num_sp3d,
        "sp3d2 Hybridized Atoms": num_sp3d2,
        # Cargas
        "Formal Charge": formal_charge,
        "Positive Charge Atoms": positive_atoms,
        "Negative Charge Atoms": negative_atoms,
        "Absolute Formal Charge": absolute_formal_charge,
        # Ligações
        "Single Bonds": single_bonds,
        "Double Bonds": double_bonds,
        "Triple Bonds": triple_bonds,
        "Aromatic Bonds": aromatic_bonds,
        "Non Ring Bonds": non_ring_bonds,
        "Ring Bonds": ring_bonds,
        # Anéis e Topologia
        "Aromatic Rings": Lipinski.NumAromaticRings(mol),
        "Aliphatic Rings": Lipinski.NumAliphaticRings(mol),
        "Saturated Rings": Lipinski.NumSaturatedRings(mol),
        "Aromatic Carbocycles": Lipinski.NumAromaticCarbocycles(mol),
        "Saturated Carbocycles": Lipinski.NumSaturatedCarbocycles(mol),
        "Aliphatic Carbocycles": Lipinski.NumAliphaticCarbocycles(mol),
        "Aromatic Heterocycles": Lipinski.NumAromaticHeterocycles(mol),
        "Saturated Heterocycles": Lipinski.NumSaturatedHeterocycles(mol),
        "Aliphatic Heterocycles": Lipinski.NumAliphaticHeterocycles(mol),
        "Small Rings": small_rings,
        "Normal Rings": normal_rings,
        "Medium Rings": medium_rings,
        "Macrocycles": macrocycles,
        "Fused Ring Atoms": fused_ring_atoms,
        "Fused Rings": fused_rings,
        "Maximum Atom Ring Membership": max_atom_ring_membership,
        "Ring Families": ring_families,
        "Relevant Cycles": relevant_cycles,
        "Rings Closures": ring_closures,
        "Bridgehead Atoms": Lipinski.NumBridgeheadAtoms(mol),
        "Spiro Atoms": rdMolDescriptors.CalcNumSpiroAtoms(mol),
        # Descritores de Grafo Adicionais
        "Balaban J Index": GraphDescriptors.BalabanJ(mol),
        "Average Path Information Content": GraphDescriptors.AvgIpc(mol),
        "Valence Chi Connectivity Order 2": GraphDescriptors.Chi2v(mol),
        "Valence Chi Connectivity Order 3": GraphDescriptors.Chi3v(mol),
        # Contagens de Grupos Funcionais Padronizadas no RDKit
        "Aliphatic Carboxylic Acids": Fragments.fr_Al_COO(mol),
        "Aliphatic Hydroxyl Groups": Fragments.fr_Al_OH(mol),
        "Aliphatic Hydroxyl Groups Non Tertiary": Fragments.fr_Al_OH_noTert(mol),
        "Aromatic Nitrogen Functional Groups": Fragments.fr_ArN(mol),
        "Aromatic Carboxylic Acids": Fragments.fr_Ar_COO(mol),
        "Aromatic Nitrogens Fragment": Fragments.fr_Ar_N(mol),
        "Carbonyl Oxygen Non Carboxylic Acid": Fragments.fr_C_O_noCOO(mol),
        "Thiocarbonyls": Fragments.fr_C_S(mol),
        "Hydroxyl Alkylamine Groups": Fragments.fr_HOCCN(mol),
        "Imines": Fragments.fr_Imine(mol),
        "Tertiary Amines": Fragments.fr_NH0(mol),
        "Secondary Amines": Fragments.fr_NH1(mol),
        "Primary Amines": Fragments.fr_NH2(mol),
        "Hydroxylamine Groups": Fragments.fr_N_O(mol),
        "N-Dealkylation 1 Groups": Fragments.fr_Ndealkylation1(mol),
        "N-Dealkylation 2 Groups": Fragments.fr_Ndealkylation2(mol),
        "H-Pyrrole Nitrogens": Fragments.fr_Nhpyrrole(mol),
        "Thiol Groups": Fragments.fr_SH(mol),
        "Aldehydes": Fragments.fr_aldehyde(mol),
        "Alkyl Carbamates": Fragments.fr_alkyl_carbamate(mol),
        "Alkyl Halides": Fragments.fr_alkyl_halide(mol),
        "Allylic Oxidation Sites": Fragments.fr_allylic_oxid(mol),
        "Amides": Fragments.fr_amide(mol),
        "Amidines": Fragments.fr_amidine(mol),
        "Anilines": Fragments.fr_aniline(mol),
        "Aryl Methyl Hydroxylation Sites": Fragments.fr_aryl_methyl(mol),
        "Azides": Fragments.fr_azide(mol),
        "Azo Groups": Fragments.fr_azo(mol),
        "Barbiturate Groups": Fragments.fr_barbitur(mol),
        "Benzene Rings": Fragments.fr_benzene(mol),
        "Benzodiazepines": Fragments.fr_benzodiazepine(mol),
        "Bicyclics": Fragments.fr_bicyclic(mol),
        "Diazo Groups": Fragments.fr_diazo(mol),
        "Dihydropyridines": Fragments.fr_dihydropyridine(mol),
        "Epoxide Rings": Fragments.fr_epoxide(mol),
        "Esters": Fragments.fr_ester(mol),
        "Ether Oxygens": Fragments.fr_ether(mol),
        "Furan Rings": Fragments.fr_furan(mol),
        "Guanidine Groups": Fragments.fr_guanido(mol),
        "Halogens": Fragments.fr_halogen(mol),
        "Hydrazine Groups": Fragments.fr_hdrzine(mol),
        "Hydrazone Groups": Fragments.fr_hdrzone(mol),
        "Imidazole Rings": Fragments.fr_imidazole(mol),
        "Imide Groups": Fragments.fr_imide(mol),
        "Isocyanates": Fragments.fr_isocyan(mol),
        "Isothiocyanates": Fragments.fr_isothiocyan(mol),
        "Ketones": Fragments.fr_ketone(mol),
        "Ketones Topliss": Fragments.fr_ketone_Topliss(mol),
        "Beta Lactams": Fragments.fr_lactam(mol),
        "Lactones": Fragments.fr_lactone(mol),
        "Methoxy Groups": Fragments.fr_methoxy(mol),
        "Morpholine Rings": Fragments.fr_morpholine(mol),
        "Nitriles": Fragments.fr_nitrile(mol),
        "Nitro Groups": Fragments.fr_nitro(mol),
        "Nitrobenzene Substituents": Fragments.fr_nitro_arom(mol),
        "Non Ortho Nitrobenzene Substituents": Fragments.fr_nitro_arom_nonortho(mol),
        "Nitroso Groups": Fragments.fr_nitroso(mol),
        "Oxazole Rings": Fragments.fr_oxazole(mol),
        "Oxime Groups": Fragments.fr_oxime(mol),
        "Para Hydroxylation Sites": Fragments.fr_para_hydroxylation(mol),
        "Phenols": Fragments.fr_phenol(mol),
        "Phenols Non Ortho HBond": Fragments.fr_phenol_noOrthoHbond(mol),
        "Phosphoric Acid Groups": Fragments.fr_phos_acid(mol),
        "Phosphoric Ester Groups": Fragments.fr_phos_ester(mol),
        "Piperidine Rings": Fragments.fr_piperdine(mol),
        "Piperazine Rings": Fragments.fr_piperzine(mol),
        "Primary Amides": Fragments.fr_priamide(mol),
        "Primary Sulfonamides": Fragments.fr_prisulfonamd(mol),
        "Pyridine Rings": Fragments.fr_pyridine(mol),
        "Quaternary Nitrogens": Fragments.fr_quatN(mol),
        "Thioethers": Fragments.fr_sulfide(mol),
        "Sulfonamides": Fragments.fr_sulfonamd(mol),
        "Sulfones": Fragments.fr_sulfone(mol),
        "Terminal Acetylenes": Fragments.fr_term_acetylene(mol),
        "Tetrazole Rings": Fragments.fr_tetrazole(mol),
        "Thiazole Rings": Fragments.fr_thiazole(mol),
        "Thiocyanates": Fragments.fr_thiocyan(mol),
        "Thiophene Rings": Fragments.fr_thiophene(mol),
        "Unbranched Alkanes": Fragments.fr_unbrch_alkane(mol),
        "Urea Groups": Fragments.fr_urea(mol),
        # Vetores VSA
        **vsa_features
    }

# Tributo ao prof. dr. Daniel Cassar pelo ensino do método no curso de Aprendizado de Máquina da Ilum
# Aqui foi aplicado na função com um truque de otimização de álgebra linear pelo qual se obtém 
# os valores de VIF pela inversão da matriz de correlação de Pearson
def selecao_vif(df_atributos, limiar_vif=5):
    """Realiza a seleção de atributos por VIF de forma otimizada via inversão matricial.

    Args:
        df_atributos: DataFrame contendo apenas os atributos numéricos.
        limiar_vif: valor do limiar do VIF (geralmente 5 ou 10).

    Returns:
        DataFrame com os atributos selecionados.
    """
    df = df_atributos.copy()

    while True:
        # Gera a matriz de correlação P x P lendo as linhas uma única vez por iteração
        corr = df.corr().values

        try:
            # A diagonal principal da matriz invertida (R^-1) contém os VIFs de todas as colunas
            inv_corr = np.linalg.inv(corr)
            VIFs = np.diag(inv_corr)
        except np.linalg.LinAlgError:
            # Trata colinearidade perfeita (r = 1.0 ou -1.0) removendo a coluna mais correlacionada
            soma_corr = np.sum(np.abs(corr), axis=0)
            indice_remocao = np.argmax(soma_corr)
            df = df.drop(df.columns[indice_remocao], axis=1)
            continue

        VIF_maximo = np.max(VIFs)

        # Critério de parada: remove a coluna de maior VIF se ultrapassar o limiar
        if VIF_maximo > limiar_vif:
            indice = np.argmax(VIFs)
            coluna_remocao = df.columns[indice]
            df = df.drop(coluna_remocao, axis=1)
        else:
            break

    return df

def processar_arquivo_smiles(caminho_entrada, col_smiles="SMILES", col_retencao=None, linha_cabecalho=0):
    """Processa um arquivo contendo SMILES, realiza a limpeza estrutural e calcula descritores moleculares.

    Args:
      caminho_entrada: Caminho do arquivo de dados a ser carregado.
      col_smiles: Nome da coluna contendo as estruturas SMILES originais.
      col_retencao: Nome da coluna de tempo/valor de retenção (opcional).
      linha_cabecalho: Índice da linha do arquivo a ser utilizada como cabeçalho.

    Returns:
      DataFrame contendo colunas de identificação (SMILES originais, SMILES limpos, retenção binária se aplicável) 
      e descritores moleculares variáveis já convertidos para formato numérico. 

    """
    
    print(f"Processando o arquivo de SMILES: {caminho_entrada}", flush=True)
    
    df_bruto = carregar_dataframe(caminho_entrada, linha_cabecalho=linha_cabecalho)
    df_bruto.columns = df_bruto.columns.astype(str).str.strip()

    tem_retencao = col_retencao and col_retencao in df_bruto.columns

    registros_processados = []
    lista_metadados = []
    
    remover = SaltRemover()

    dic_bruto = df_bruto.to_dict(orient="records")
    total_mols = len(dic_bruto)
    
    tempo_inicio = time.time()

    for idx, amostra in enumerate(dic_bruto, 1):
        smiles_orig = amostra[col_smiles]

        mol_inicial = Chem.MolFromSmiles(str(smiles_orig))

        # Limpeza de fragmentos de sais
        mol_limpo = remover.StripMol(mol_inicial)

        smiles_limpo = Chem.MolToSmiles(mol_limpo)

        # Anotação de descritores
        dicio_descritores = anotar_descritores(mol_limpo)

        registro = {col_smiles: smiles_orig, "Clean SMILES": smiles_limpo}

        if tem_retencao:
            val_ret = amostra[col_retencao]
            registro["Retention"] = 1 if val_ret > 0 else 0

        registro.update(dicio_descritores)
        registros_processados.append(registro)
        
        # Visualização de tempo restante previsto a cada 100 moléculas
        if idx % 100 == 0 or idx == total_mols:
            tempo_decorrido = time.time() - tempo_inicio
            velocidade = idx / tempo_decorrido  # mols/s
            mols_restantes = total_mols - idx
            tempo_restante_sec = mols_restantes / velocidade if velocidade > 0 else 0

            # Formatação do tempo restante em HH:MM:SS
            horas = int(tempo_restante_sec // 3600)
            minutos = int((tempo_restante_sec % 3600) // 60)
            segundos = int(tempo_restante_sec % 60)
            eta_str = f"{horas:02d}h {minutos:02d}m {segundos:02d}s"

            print(
                f"[{idx}/{total_mols}] ({idx/total_mols*100:.1f}%) | "
                f"Velocidade: {velocidade:.2f} mol/s | "
                f"ETA: {eta_str}",
                flush=True
            )

    if not registros_processados:
        raise ValueError(f"Nenhuma molécula foi processada com sucesso no arquivo '{caminho_entrada}'.")
        
    # Montagem do dataframe final 
    df_anotado = pd.DataFrame(registros_processados)

    cols_id = [col_smiles, "Clean SMILES"]
    if tem_retencao and "Retention" in df_anotado.columns:
        cols_id.append("Retention")

    cols_descritores = [str(c) for c in df_anotado.columns if str(c) not in cols_id]

    # Conversão numérica e limpeza de valores infinitos
    df_desc_num = df_anotado[cols_descritores].apply(pd.to_numeric, errors="coerce")
    df_desc_num = df_desc_num.replace([np.inf, -np.inf], np.nan)

    # Concatena com as colunas de identificação
    df_intermediario = pd.concat(
        [df_anotado[cols_id].reset_index(drop=True), df_desc_num.reset_index(drop=True)], 
        axis=1
    )

    return df_intermediario

def salvar_dataframe(df, caminho_arquivo, index=False):
    """Salva um DataFrame pandas nos formatos CSV ou Excel com base na extensão do arquivo.

    Args:
      df: DataFrame a ser salvo.
      caminho_arquivo: Caminho completo ou nome do arquivo de destino com extensão (.csv ou .xlsx/.xls).
      index: Define se o índice do DataFrame deve ser escrito no arquivo.

    Returns:
      Nenhum retorno explícito (None). Salva um csv do DataFrame e imprime uma mensagem de confirmação no console.

    """
    ext = os.path.splitext(caminho_arquivo)[-1].lower()

    if ext in [".xlsx", ".xls"]:
        df.to_excel(caminho_arquivo, index=index)
    elif ext == ".csv":
        df.to_csv(caminho_arquivo, index=index)
    else:
        raise ValueError("Formato de arquivo não suportado. Use .csv ou .xlsx")

    print(f"DataFrame salvo com sucesso em: {caminho_arquivo}", flush=True)
    
    
# VARIÁVEIS GERAIS
# Dataset anotado com retenção em gram-negativa
ARQUIVO_MODELO_ENTRADA = "41598_2025_10208_MOESM4_ESM.xlsx"
ARQUIVO_MODELO_SAIDA = "df_model_descriptors.csv"

# Arquivos para a triagem
ARQUIVO_HIT_ENTRADA = "df-hit_entry-rules_final_filtered.csv"
ARQUIVO_HIT_SAIDA = "df_hit_descriptors.csv"

# Colunas e linhas importantes
COLUNA_SMILES = "SMILES"

COLUNA_RETENCAO_MODELO = "% Ret 2122"
LINHA_CABECALHO_MODELO = 5

# Tamanho do teste e semente aleatória para particionar o dataset
TAMANHO_TESTE = 0.1
SEMENTE_ALEATORIA = 200404

# EXECUÇÃO
if __name__ == "__main__":
    # Criação do dataset do modelo com atributos válidos
    df_model_inter = processar_arquivo_smiles(
        caminho_entrada=ARQUIVO_MODELO_ENTRADA,
        col_smiles=COLUNA_SMILES,
        linha_cabecalho=LINHA_CABECALHO_MODELO,
        col_retencao=COLUNA_RETENCAO_MODELO
    )
    
    print("Concluída a anotação de atributos no dataframe do modelo", flush=True)
    
    df_hit_inter = processar_arquivo_smiles(caminho_entrada=ARQUIVO_HIT_ENTRADA, col_smiles=COLUNA_SMILES)
    
    print("Concluída a anotação de atributos no dataframe dos hits", flush=True)

    # Divisão de dados em treino e teste
    df_model_inter["Split"] = "Train"
    indices_treino, indices_teste = train_test_split(
        df_model_inter.index, 
        test_size=TAMANHO_TESTE, 
        random_state=SEMENTE_ALEATORIA
    )
    df_model_inter.loc[indices_teste, "Split"] = "Test"

    cols_id = [COLUNA_SMILES, "Clean SMILES"]

    # Divisão entre descritores numéricos e não atributos (identificadores e alvo)
    cols_nao_atributos = cols_id + ["Retention"] + ["Split"]
    descritores = [c for c in df_model_inter.columns if c not in cols_nao_atributos]
    
    df_model_atributos = df_model_inter[descritores]

    # Salvar dataframe completo até mesmo com descritores irrelevantes
    df_model = df_model_inter[cols_nao_atributos + descritores]
    salvar_dataframe(df_model, f"all_{ARQUIVO_MODELO_SAIDA}", index=False)
    
    df_hit = df_hit_inter[cols_id + descritores]
    salvar_dataframe(df_hit, f"all_{ARQUIVO_HIT_SAIDA}", index=False)

    # Retirada de colunas sem variância ou somente com valores inválidos
    df_treino_descritores = df_model_inter.loc[indices_treino, descritores]

    cols_variaveis_treino = [
                             col for col in df_treino_descritores.columns 
                             if df_treino_descritores[col].nunique(dropna=True) > 1 
                             and df_treino_descritores[col].std(skipna=True) > 0
                            ]

    # Redução de multicolinearidade por VIF
    print("Começando a seleção de atributos por VIF nos dados de treino de modelo", flush=True)
    
    inicio_vif = time.time()

    df_vif_input = df_model_inter.loc[indices_treino, cols_variaveis_treino].dropna()

    df_vif_output = selecao_vif(df_vif_input, limiar_vif=5)
    descritores_selecionados_vif = list(df_vif_output.columns)

    colunas_finais_model = cols_nao_atributos + descritores_selecionados_vif
    colunas_finais_hit = cols_id + descritores_selecionados_vif
    
    # Registro do tempo da seleção via VIF
    tempo_vif = time.time() - inicio_vif
    
    minutos = int(tempo_vif // 60)
    segundos = tempo_vif % 60
    str_tempo_vif = f"{minutos}m {segundos:.2f}s"

    print(f"Seleção concluída em {str_tempo_vif}", flush=True)
    print(f"Atributos reduzidos de {df_vif_input.shape[1]} para {len(descritores_selecionados_vif)}", flush=True)

    # Filtragem e salvamento do dataset final para o modelo de predição de retenção
    df_model_final = df_model_inter[colunas_finais_model]
    salvar_dataframe(df_model_final, ARQUIVO_MODELO_SAIDA, index=False)
    
    # Filtragem e salvamento do dataset final para os hits com descritores para predição de retenção
    df_hit_final = df_hit_inter[colunas_finais_hit]
    salvar_dataframe(df_hit_final, ARQUIVO_HIT_SAIDA, index=False)
