# Script PY para PyMOL para ver ligantes sobrepostos 
# com resíduos interagindo por ligações de hidrogênio

from pymol import cmd, util
import numpy as np
import re


# ============================================================
# 1. PARÂMETROS
# ============================================================

# Ligante de referência
REFERENCE_CATALOG = "Z850669564"

all_objects = cmd.get_object_list("all")

matches = [obj for obj in all_objects if obj.split("_")[0] == REFERENCE_CATALOG]

if not matches:
    raise ValueError(f"Referência não encontrada para o catálogo {REFERENCE_CATALOG}")

reference_object = matches[0]
print(f"Catalog ID: {REFERENCE_CATALOG}")
print(f"Objeto utilizado: {reference_object}")

# Sobreposição volumétrica mínima (Tanimoto)
OVERLAP_THRESHOLD = 0.30

# Resolução do grid 3D, em Å
GRID_SPACING = 0.50

# Distância para identificar resíduos próximos
POCKET_CUTOFF = 4.0

# Distância máxima entre átomos pesados para contatos polares
# Valor padrão do h_bond_cutoff_center do PyMOL (Å)
HBOND_CUTOFF_CENTER = 3.6
# Tolerância angular para H-bonds do PyMOL (graus)
HBOND_MAX_ANGLE_DEVIATION = 55

# Offset para correção da numeração dos resíduos
RESIDUE_OFFSET = 34


# Raios de van der Waals aproximados (Å)
# Aplicados igualmente a todos os ligantes.

VDW_RADII = {
    "C": 1.70,
    "N": 1.60,
    "O": 1.55,
    "S": 1.80,
    "P": 1.95,
    "F": 1.50,
    "CL": 1.80,
    "BR": 1.90,
    "I": 2.10,
    "B": 1.80,
    "SI": 2.10,
    "SE": 1.90,
}


# ============================================================
# 2. IDENTIFICAÇÃO DO CLUSTER DA REFERÊNCIA
# ============================================================

all_objects = cmd.get_object_list("all")

# Extrai o identificador do cluster a partir do nome
match = re.search(r"_(C\d+)_", reference_object)

if match is None:
    raise ValueError("Não foi possível identificar o cluster no nome da referência.")

reference_cluster = match.group(1)

print(f"Referência: {reference_object}")
print(f"Cluster: {reference_cluster}")


# ============================================================
# 3. IDENTIFICAÇÃO DOS LIGANTES DO MESMO CLUSTER
# ============================================================

cluster_candidates = []

for obj in all_objects:

    # Extrai o cluster do objeto candidato
    match = re.search(r"_(C\d+)_", obj)

    if match is None:
        continue

    # Exclui objetos de outros clusters
    if match.group(1) != reference_cluster:
        continue

    # Mantém somente objetos com átomos orgânicos
    selection = f"model {obj} and organic"

    if cmd.count_atoms(selection) == 0:
        continue

    cluster_candidates.append(obj)


if reference_object not in cluster_candidates:
    raise ValueError("A referência não foi incluída na seleção do cluster.")

print(f"\nLigantes encontrados no cluster {reference_cluster}: {len(cluster_candidates)}")


# ============================================================
# 4. EXTRAÇÃO DOS ÁTOMOS PESADOS
# ============================================================

def get_heavy_atoms(obj):

    """
    Obtém as coordenadas e os raios de van der Waals dos átomos pesados de um ligante.
    
    Args:
      obj: Nome do objeto PyMOL contendo a molécula do ligante.
    
    Returns:
      Tupla (coordinates, radii), onde:
        - coordinates é um array NumPy de dimensão (N, 3) contendo as coordenadas
          cartesianas dos N átomos pesados identificados.
        - radii é um array NumPy de dimensão (N,) contendo os respectivos raios de
          van der Waals (Å) associados a cada átomo.
    
    Raises:
      ValueError: Se a seleção não contiver nenhum átomo pesado (não hidrogênio).
    """

    selection = (f"model {obj} and organic and not hydro")

    model = cmd.get_model(selection, 1)

    coordinates = []
    radii = []

    for atom in model.atom:

        # Identifica o elemento químico
        element = getattr(atom, "symbol", getattr(atom, "elem", "")).upper()

        if element in ("H", "D"):
            continue

        # Usa raio aproximado ou valor padrão
        radius = VDW_RADII.get(element, 1.70)

        coordinates.append(np.asarray(atom.coord, dtype=float))

        radii.append(radius)

    if len(coordinates) == 0:
        raise ValueError(f"Nenhum átomo pesado encontrado em {obj}")

    return (np.asarray(coordinates), np.asarray(radii))


# ============================================================
# 5. CONSTRUÇÃO DO GRID DE OCUPAÇÃO 3D
# ============================================================

def build_occupancy_grid(coords, radii, origin, shape):

    """
    Constrói uma matriz tridimensional binária representando o volume molecular
    ocupado pelos átomos de uma molécula.
    
    Args:
      coords: Array NumPy de dimensão (N, 3) contendo as coordenadas cartesianas
        dos N átomos.
      radii: Array NumPy de dimensão (N,) contendo os respectivos raios de
        van der Waals (Å) de cada átomo.
      origin: Coordenadas da origem (x, y, z) do grid tridimensional.
      shape: Tupla (nx, ny, nz) definindo as dimensões da matriz 3D.
    
    Returns:
      Matriz NumPy booleana de dimensão shape, em que:
        - True indica um voxel ocupado por pelo menos um átomo.
        - False indica um voxel não ocupado.
    """

    grid = np.zeros(shape, dtype=bool)

    spacing = GRID_SPACING

    for coord, radius in zip(coords, radii):

        # Limites da esfera no grid
        lower = np.floor((coord - radius - origin) / spacing).astype(int)

        upper = np.ceil((coord + radius - origin) / spacing).astype(int) + 1

        # Garante que os índices estejam dentro do grid
        lower = np.maximum(lower, 0)
        upper = np.minimum(upper, shape)

        i0, j0, k0 = lower
        i1, j1, k1 = upper

        # Coordenadas dos voxels da região local
        x = (origin[0] + np.arange(i0, i1)[:, None, None] * spacing)

        y = (origin[1] + np.arange(j0, j1)[None, :, None] * spacing)

        z = (origin[2] + np.arange(k0, k1)[None, None, :] * spacing)

        # Distância quadrática ao centro do átomo
        distance_squared = ((x - coord[0]) ** 2 
                            + (y - coord[1]) ** 2 
                            + (z - coord[2]) ** 2)

        # Marca os voxels ocupados pela esfera
        grid[i0:i1, j0:j1, k0:k1] |= (distance_squared <= radius ** 2)

    return grid


# ============================================================
# 6. CÁLCULO DO TANIMOTO VOLUMÉTRICO
# ============================================================

def calculate_volume_tanimoto(obj_a, obj_b):

    """
    Calcula o coeficiente de similaridade de Tanimoto volumétrico entre dois
    ligantes representados por seus volumes de van der Waals.
    
    Args:
      obj_a: Nome do primeiro objeto carregado no PyMOL.
      obj_b: Nome do segundo objeto carregado no PyMOL.
    
    Returns:
      Valor do coeficiente de Tanimoto volumétrico, variando entre 0 e 1, onde:
        - 0 indica ausência de sobreposição volumétrica.
        - 1 indica sobreposição volumétrica completa.
      O cálculo é realizado a partir da razão entre o volume de interseção e
      o volume de união dos dois ligantes discretizados em um grid tridimensional.
    """

    coords_a, radii_a = get_heavy_atoms(obj_a)
    coords_b, radii_b = get_heavy_atoms(obj_b)

    # Junta as coordenadas para construir um grid comum
    all_coords = np.vstack([coords_a, coords_b])

    max_radius = max(np.max(radii_a), np.max(radii_b))

    # Limites espaciais comuns
    margin = max_radius + GRID_SPACING

    origin = (np.min(all_coords, axis=0) - margin)

    upper_bound = (np.max(all_coords, axis=0) + margin)

    shape = tuple(np.ceil((upper_bound - origin) / GRID_SPACING).astype(int) + 1)

    # Grid de cada ligante no mesmo referencial
    grid_a = build_occupancy_grid(coords_a, radii_a, origin, shape)

    grid_b = build_occupancy_grid(coords_b, radii_b, origin, shape)

    # Interseção e união dos volumes
    intersection = np.count_nonzero(grid_a & grid_b)

    union = np.count_nonzero(grid_a | grid_b)

    if union == 0:
        return 0.0

    return intersection / union


# ============================================================
# 7. COMPARAÇÃO DOS LIGANTES DO CLUSTER
# ============================================================

print()
print("Análise de sobreposição volumétrica")

overlap_results = []

for obj in cluster_candidates:

    if obj == reference_object:
        score = 1.0

    else:
        try:
            score = calculate_volume_tanimoto(reference_object, obj)

        except Exception as error:
            print(f"Erro ao comparar {obj}: {error}")
            continue

    overlap_results.append((obj, score))

# Ordena em ordem decrescente de sobreposição
overlap_results.sort(key=lambda x: x[1], reverse=True)

# Exibe todos os resultados
for obj, score in overlap_results:

    catalog_id = obj.split("_")[0]
    status = ("SELECIONADO" if score >= OVERLAP_THRESHOLD else "EXCLUÍDO")

    print(f"{catalog_id}: Tanimoto = {score:.3f} | {status}")


# ============================================================
# 8. SELEÇÃO FINAL DOS LIGANTES
# ============================================================

selected = [obj for obj, score in overlap_results
                    if score >= OVERLAP_THRESHOLD]

if reference_object not in selected:
    selected.append(reference_object)

print(f"\nLigantes selecionados: {len(selected)}")
print(f"Ligantes avaliados: {len(overlap_results)}")

# Desabilita todos os objetos inicialmente
cmd.disable("all")

# Remove cartoon explicitamente
cmd.hide("cartoon", "all")

# Limpa qualquer representação pré-existente
cmd.hide("everything", "all")

# Habilita exclusivamente os objetos com ligantes aprovados
for obj in selected:
    cmd.enable(obj)


# ============================================================
# 9. CRIAÇÃO DAS SELEÇÕES
# ============================================================

labeled_residues = set()

for obj in selected:

    catalog_id = obj.split("_")[0]
    
    ligand_name = f"{catalog_id}_lig"
    near_name = f"{catalog_id}_near"
    polar_name = f"{catalog_id}_polar"
    hb_name = f"{catalog_id}_hb"

    # Seleção explícita do ligante selecionado
    cmd.select(ligand_name, f"(model {obj} and organic)")

    # Resíduos proteicos próximos ao ligante do mesmo objeto
    cmd.select(near_name, 
               f"byres ((model {obj} and polymer.protein) within {POCKET_CUTOFF} of {ligand_name})")

    print(f"\n{obj}: resíduos próximos = {cmd.count_atoms(near_name)}")

    
    # ============================================================
    # 10. CONTATOS POLARES
    # ============================================================

    if cmd.count_atoms(near_name) > 0:
        
        # Adiciona hidrogênios aos resíduos próximos e ligantes.
        # Se já existirem, não é necessário adicioná-los novamente.
        cmd.h_add(near_name)
        cmd.h_add(ligand_name)

        # Remove objetos de medidas anteriores
        cmd.delete(polar_name)

        # Calcula contatos polares
        cmd.distance(polar_name, near_name, ligand_name, cutoff=HBOND_CUTOFF_CENTER, mode=2)

        # Aparência dos contatos
        cmd.hide("labels", polar_name)

        cmd.color("yellow", polar_name)

        cmd.set("dash_gap", 0.2, polar_name)

        cmd.set("dash_radius", 0.08, polar_name)

        cmd.set("dash_width", 0.8)

        
        # ========================================================
        # 11. IDENTIFICAÇÃO DOS ÁTOMOS PARTICIPANTES
        # ========================================================

        # Identifica potenciais ligações de hidrogênio entre proteína e ligantes
        # utilizando os critérios geométricos do PyMOL (distância ≤ 3.6 Å e
        # desvio angular máximo de 55° em relação à geometria linear ideal)
        pairs = cmd.find_pairs(near_name, ligand_name, mode=1,
                               cutoff=HBOND_CUTOFF_CENTER, angle=HBOND_MAX_ANGLE_DEVIATION)

        protein_atoms = {(model, index) for (model, index), _ in pairs
                         if model == obj}

        selection = " or ".join(f"(model {model} and index {index})"
                                for model, index in sorted(protein_atoms))

        cmd.select(hb_name, f"byres ({selection})" if selection else "none")

        
        # ========================================================
        # 12. REPRESENTAÇÃO DOS RESÍDUOS ENVOLVIDOS
        # ========================================================

        # Esconde sticks de toda a proteína do objeto
        cmd.hide("sticks", f"model {obj} and polymer.protein")

        # Mostra apenas resíduos envolvidos em contatos polares
        cmd.show("lines", hb_name)

        # Coloração padrão por elemento
        util.cbag(hb_name)

        # Carbonos proteicos em verde floresta
        cmd.color("forest", f"{hb_name} and elem C")

        # Coloração padrão dos ligantes
        util.cbag(ligand_name)

        # Carbonos dos ligantes em cinza
        cmd.color("grey30", f"{ligand_name} and elem C")
        

        # ========================================================
        # 13. ANOTAÇÃO DOS RESÍDUOS
        # ========================================================

        # Limpa labels anteriores dos resíduos selecionados
        cmd.label(hb_name, '""')

        # Recupera os carbonos alfa dos resíduos envolvidos
        model = cmd.get_model(f"{hb_name} and name CA")

        for atom in model.atom:

            # Identificador único do resíduo
            key = (atom.chain, atom.resn, atom.resi)

            if key in labeled_residues:
                continue

            labeled_residues.add(key)

            # Corrige a numeração
            residue_number = int(atom.resi) + RESIDUE_OFFSET

            # Formato final: resíduo + número
            label = f"{atom.resn}{residue_number}"
            label = label.upper()

            # Seleciona o CA pelo objeto e índice atômico
            selection = (f"model {atom.model} and index {atom.index}")

            cmd.label(selection, repr(label))

        # Formatação dos labels
        cmd.set("label_color", "grey10")

        cmd.set("label_size", 15)

        cmd.set("label_font_id", 16)

        cmd.set("label_bg_color", "white")

        cmd.set("label_position", [4, 4, 0])

        # Agrupa os elementos interagentes ao ligante
        cmd.group(catalog_id, f"{ligand_name} {hb_name} {polar_name}")
        
        # Apaga o objeto inicial de resíduos próximos ao ligante
        cmd.delete(near_name)

    else:
        print(f"\nATENÇÃO: Não foram encontrados resíduos proteicos próximos a {obj}.")

print("\nResíduos anotados:", len(labeled_residues))
        
# ============================================================
# 14. FORMATAÇÃO DA CENA
# ============================================================

cmd.bg_color("white")

cmd.set("ray_trace_fog", 0)
cmd.set("ray_shadows", 0)

cmd.unset("depth_cue")

cmd.set("antialias", 2)
cmd.set("hash_max", 300)

cmd.set("ray_trace_mode", 0)

ligand_selection = " or ".join([f"(model {obj} and organic)" for obj in selected])

# Mostra os ligantes em sticks
cmd.show("sticks", ligand_selection)

# Ajusta a visualização ao conjunto de ligantes
cmd.zoom(ligand_selection, 5)

cmd.rebuild()

print(
      "\nExecução do script finalizada."
      "\nVerifique se apenas resíduos participantes de ligações de hidrogênio foram mostrados."
      "\nCaso deseje ocultar os hidrogênios apolares, clique em:"
      "\nall > hide > hydrogens > non-polar"
)