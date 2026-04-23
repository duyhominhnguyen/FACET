#################### Fragmentation method, pick RingsPaths #########
import os.path
import pickle
from collections import Counter
from itertools import permutations
from typing import Any, List, Literal
from torch_geometric.utils import from_smiles as pyg_from_smiles

from abc import ABC
import copy
import logging
import random
from typing import List
from torch_geometric.transforms import Compose
import torch
import torch_geometric
from rdkit import Chem
from rdkit.Chem import Conformer, AllChem, rdMolAlign
from sklearn.cluster import KMeans
from sklearn_extra.cluster import KMedoids
from torch_geometric.data import Batch, Data
from tqdm import tqdm

from conan_fgw.src.data.conformers.generators import MolWithRepeatingConformers

import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform

import json
import logging
import os
import pickle
from argparse import Namespace
from io import StringIO
from typing import List

import pandas as pd
import torch
from rdkit.Chem import Conformer
from torch_geometric.data import Dataset, Batch

from conan_fgw.src.data.conformers.features import (
    MolGraphFeaturizer3D,
    # MolGraphFeaturizer2D,
)
from conan_fgw.src.data.conformers.generators import (
    RDKitConformersGenerator,
    MolWithRepeatingConformers,
)

from rdkit.Chem.Draw import IPythonConsole

IPythonConsole.ipython_3d = True

from rdkit import Chem
from rdkit.Chem import rdDistGeom
from rdkit.Chem import rdDepictor

rdDepictor.SetPreferCoordGen(True)
from rdkit.Chem.Draw import IPythonConsole
import rdkit
import py3Dmol

fragment2type = {"ring": 0, "path": 1, "junction": 2}
ATOM_LIST = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "B", "Cu", "Zn", 'Co', "Mn", 'As', 'Al', 'Ni', 'Se', 'Si', 'H', 'He', 'Li', 'Be', 'Ne', 'Na', 'Mg', 'Ar', 'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Fe', 'Ga', 'Ge', 'Kr', 'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn', 'Sb', 'Te', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr',
             'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg', 'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn', 'Fr', 'Ra', 'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf', 'Es', 'Fm', 'Md', 'No', 'Lr', 'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds', 'Rg', 'Cn', 'Uut', 'Fl', 'Uup', 'Lv', 'Uus', 'Uuo']

def get_neighbors(node_id, graph):
    return (graph.edge_index[1, graph.edge_index[0,:]==node_id]).tolist()

def get_degree(node_id, graph):
    return len(get_neighbors(node_id, graph))

def is_leaf(node_id, graph):
    neighbors = get_neighbors(node_id, graph)
    if len(neighbors) == 1:
        neighbor = neighbors[0]
        if graph.mol.GetAtomWithIdx(neighbor).IsInRing():
            return True
        nns = get_neighbors(neighbor, graph)
        degree_nn = [get_degree(nn, graph) for nn in nns]
        if len([degree for degree in degree_nn if degree >= 2]) >=2:
            return True
        # one neighbor neighbor with degree one is not a leaf
        potential_leafs = [nn for nn in nns if get_degree(nn, graph) == 1]
        atom_types = [(ATOM_LIST.index(graph.mol.GetAtomWithIdx(nn).GetSymbol()),nn) for nn in potential_leafs]
        sorted_idx = np.sort(atom_types)
        if sorted_idx[-1][1] == node_id:
            return False
        else:
            return True
    return False

class Rings(BaseTransform):
    def __init__(self, vocab_size=15) -> None:
        """Initialize ring based fragmentation that finds a set of short Rings 
        covering all rings of the molecule.

        Parameters
        ----------
        max_vocab_size, optional
            Maximum vocab size, i.e. size of the longest ring - 2, by default 15
        """
        self.max_vocab_size = vocab_size
        self.max_ring_size = vocab_size + 2

    def __call__(self, graph):
        mol = graph.mol
        rings = Chem.GetSymmSSSR(mol)
        node_substructures = [[] for _ in range(graph.num_nodes)]
        fragment_types = []
        fragment_id = 0
        for i in range(len(rings)):
            ring = list(rings[i])
            fragment_types.append([fragment2type["ring"], len(ring)])
            if len(ring) <= self.max_ring_size:
                for atom in ring:
                    fragment_type = len(ring) - 3
                    node_substructures[atom].append(
                        (fragment_id, fragment_type))
                fragment_id += 1
            else:
                for atom in ring:
                    fragment_type = self.max_vocab_size - 1  # max fragment_type number
                    node_substructures[atom].append(
                        (fragment_id, fragment_type))
                fragment_id += 1
        graph.substructures = node_substructures
        if fragment_types:
            graph.fragment_types = torch.tensor(
                fragment_types, dtype=torch.long)
        else:
            graph.fragment_types = torch.empty((0, 2), dtype=torch.long)
        return graph

class RingsEdges(BaseTransform):
    def __init__(self, vocab_size, cut_leafs=False):
        self.max_ring = vocab_size - 1  # one fragment for edges
        self.rings = Rings(self.max_ring)
        self.cut_leafs = cut_leafs

    def __call__(self, graph):
        self.rings(graph)

        # now find edges not in rings
        max_frag_id = max([frag_id for frag_infos in graph.substructures for (
            frag_id, _) in frag_infos], default=-1)
        fragment_id = max_frag_id + 1

        fragment_types = []

        for bond in graph.mol.GetBonds():
            if not bond.IsInRing():
                # add bond as new fragment
                atom1 = bond.GetBeginAtomIdx()
                atom2 = bond.GetEndAtomIdx()
                if self.cut_leafs and (is_leaf(atom1, graph) or is_leaf(atom2, graph)):
                    continue
                fragment_types.append([fragment2type["path"], 2])
                bond_info = (fragment_id, self.max_ring)
                fragment_id += 1
                graph.substructures[atom1].append(bond_info)
                graph.substructures[atom2].append(bond_info)

        graph.fragment_types = torch.concat(
            [graph.fragment_types, torch.tensor(fragment_types, dtype=torch.long)], dim=0)
        return graph

class RingsPaths(BaseTransform):
    def __init__(self, vocab_size=30, max_ring=15, cut_leafs=False):
        self.max_ring = max_ring
        assert (vocab_size > max_ring)
        self.max_path = vocab_size - max_ring
        self.rings = Rings(max_ring)
        self.cut_leafs = cut_leafs

    def get_frag_type(self, type: Literal["ring", "path"], size):
        if type == "ring":
            return size - 3 if size - 3 < self.max_ring else self.max_ring - 1
        else:  # type == "path"
            offset = self.max_ring
            return offset + size - 2 if size - 2 < self.max_path else offset + self.max_path - 1

    def __call__(self, graph):
        # first find rings
        self.rings(graph)

        # now find paths
        max_frag_id = max([frag_id for frag_infos in graph.substructures for (
            frag_id, _) in frag_infos], default=-1)
        fragment_id = max_frag_id + 1

        fragment_types = []

        # find paths
        visited = set()
        for bond in graph.mol.GetBonds():

            if not bond.IsInRing() and bond.GetIdx() not in visited:
                if self.cut_leafs and is_leaf(bond.GetBeginAtomIdx(), graph) and is_leaf(bond.GetEndAtomIdx(), graph):
                    continue
                visited.add(bond.GetIdx())
                in_path = []
                to_do = set([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])
                while to_do:
                    next_node = to_do.pop()
                    in_path.append(next_node)
                    neighbors = [neighbor for neighbor in get_neighbors(
                        next_node, graph) if not is_leaf(neighbor, graph) or not self.cut_leafs]
                    if not graph.mol.GetAtomWithIdx(next_node).IsInRing() and not len(neighbors) > 2:
                        # not in ring and not a junction
                        new_neighbors = [
                            neighbor for neighbor in neighbors if neighbor not in in_path]
                        visited.update([graph.mol.GetBondBetweenAtoms(
                            next_node, neighbor).GetIdx() for neighbor in new_neighbors])
                        to_do.update(new_neighbors)

                path_info = (fragment_id, self.get_frag_type(
                    "path", len(in_path)))
                fragment_types.append([fragment2type["path"], len(in_path)])
                fragment_id += 1
                for node_id in in_path:
                    graph.substructures[node_id].append(path_info)

        graph.fragment_types = torch.concat(
            [graph.fragment_types, torch.tensor(fragment_types, dtype=torch.long)], dim=0)
        
        return graph

class NodeFeature(BaseTransform):
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size

    def __call__(self, graph):
        node_features = torch.zeros(graph.num_nodes, self.vocab_size)
        for atom_id, fragments in enumerate(graph.substructures):
            for (_, fragment_type) in fragments:
                node_features[atom_id, fragment_type] += 1
        graph.x = torch.cat([graph.x, node_features], dim=1)
        return graph

class GraphLevelFeature(BaseTransform):
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size

    def __call__(self, graph):
        graph_features = torch.zeros(self.vocab_size)
        frag_id_to_type = dict(
            [frag_info for frag_infos in graph.substructures for frag_info in frag_infos if frag_info])
        max_frag_id = max([frag_id for frag_infos in graph.substructures for (
            frag_id, _) in frag_infos], default=-1)
        for id in range(max_frag_id + 1):
            graph_features[frag_id_to_type[id]] += 1
        node_counts = torch.sum(graph.x, dim=0)
        graph.motif_counts = torch.unsqueeze(torch.concat(
            [graph_features, node_counts], dim=0), dim=0)
        return graph

class FragmentData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == 'fragments_edge_index':
            return torch.tensor([[self.x.size(0)], [self.fragments.size(0)]])
        elif key == "higher_edge_index":
            return self.fragments.size(0)
        elif key == "low_high_edge_index":
            return torch.tensor([[self.edge_index.size(1)], [self.fragments.size(0)]])
        elif key == "join_node_index":
            return torch.tensor([[self.higher_edge_index.size(1)], [self.x.size(0)]])
        elif key == "join_edge_index":
            return torch.tensor([[self.higher_edge_index.size(1)], [self.edge_index.size(1)]])
        elif key == "fragments_batch":  # New: Increment for fragment batch index
            return self.batch.max().item() + 1 if hasattr(self, 'batch') else 0
        return super().__inc__(key, value, *args, **kwargs)

class FragmentRepresentation(BaseTransform):
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size

    def __call__(self, graph):
        frag_id_to_type = dict(
            [frag_info for frag_infos in graph.substructures for frag_info in frag_infos if frag_info])
        max_frag_id = max([frag_id for frag_infos in graph.substructures for (
            frag_id, _) in frag_infos], default=-1)
        frag_representation = torch.zeros(max_frag_id + 1, self.vocab_size)
        frag_representation[list(range(max_frag_id + 1)), [frag_id_to_type[frag_id]
                                                           for frag_id in range(max_frag_id + 1)]] = 1
        graph.fragments = frag_representation
        edges = [[node_id, frag_id] for node_id, frag_infos in enumerate(
            graph.substructures) for (frag_id, _) in frag_infos]
        if not edges:
            graph.fragments_edge_index = torch.empty((2, 0), dtype=torch.long)
        else:
            graph.fragments_edge_index = torch.tensor(
                edges, dtype=torch.long).T.contiguous()

        # get (low level) edges that are part of a fragment
        low_high_edges = []
        for edge_id, (node_a, node_b) in enumerate(graph.edge_index.T):
            overlapping_fragments = set(graph.substructures[node_a]).intersection(
                set(graph.substructures[node_b]))
            for (frag_id, _) in overlapping_fragments:
                low_high_edges.append([edge_id, frag_id])
        if not low_high_edges:
            graph.low_high_edge_index = torch.empty((2, 0), dtype=torch.long)
        else:
            graph.low_high_edge_index = torch.tensor(
                low_high_edges, dtype=torch.long).T.contiguous()

        return FragmentData(**{k: v for k, v in graph})

class HigherLevelGraph(BaseTransform):
    def __init__(self, vocab_size, neighbor: Literal["node", "tree"], higher_edge_features=False):
        self.vocab_size = vocab_size
        self.neighbor = neighbor
        self.frag_rep = FragmentRepresentation(
            vocab_size) if neighbor != "tree" else FragmentRepresentation(vocab_size + 1)
        self.higher_edge_features = higher_edge_features

    def __call__(self, graph):
        higher_edges = []
        if self.neighbor == "node":
            for frag_infos in graph.substructures:
                frag_ids = [frag_id for frag_id, _ in frag_infos]
                if len(frag_ids) >= 2:
                    # node in at least two substructures
                    for frag1, frag2 in permutations(frag_ids, 2):
                        # add substructure edge
                        if [frag1, frag2] not in higher_edges:
                            higher_edges.append([frag1, frag2])
        elif self.neighbor == "tree":
            fragment_types = []
            max_frag_id = max([frag_id for frag_infos in graph.substructures for (
                frag_id, _) in frag_infos], default=-1)
            fragment_id = max_frag_id + 1

            for node_id, frag_infos in enumerate(graph.substructures):
                frag_ids = [frag_id for frag_id, _ in frag_infos]
                if len(frag_ids) == 2:
                    # node in exactly two substructures
                    for frag1, frag2 in permutations(frag_ids, 2):
                        # add substructure edge
                        if [frag1, frag2] not in higher_edges:
                            higher_edges.append([frag1, frag2])
                elif len(frag_ids) > 2:
                    # node in more than two substructures, introduce junction
                    junction_id = fragment_id
                    graph.substructures[node_id].append(
                        (junction_id, self.vocab_size))
                    fragment_types.append(
                        [fragment2type["junction"], len(frag_ids)])
                    fragment_id += 1
                    for frag_id in frag_ids:
                        # add substructure edge
                        higher_edges.append([frag_id, junction_id])
                        higher_edges.append([junction_id, frag_id])
            if hasattr(graph, "fragment_types"):
                graph.fragment_types = torch.concat(
                    [graph.fragment_types, torch.tensor(fragment_types, dtype=torch.long)], dim=0)
        else:
            raise RuntimeError("Unsupported neighborhood option")

        graph = self.frag_rep(graph)

        if not higher_edges:
            graph.higher_edge_index = torch.empty((2, 0), dtype=torch.long)
        else:
            graph.higher_edge_index = torch.tensor(
                higher_edges, dtype=torch.long).T.contiguous()

        if self.higher_edge_features:
            # compute join nodes/edges for higher level graph
            join_nodes_list = []
            join_edges_list = []
            edge_types_list = []
            for higher_edge_id, higher_edge in enumerate(graph.higher_edge_index.T):
                nodes1 = graph.fragments_edge_index[0,
                                                    graph.fragments_edge_index[1, :] == higher_edge[0]]
                nodes2 = graph.fragments_edge_index[0,
                                                    graph.fragments_edge_index[1, :] == higher_edge[1]]
                join_nodes = [node1 for node1 in nodes1 if node1 in nodes2]
                join_edges = [edge_id for edge_id, (node_a, node_b) in enumerate(
                    graph.edge_index.T) if node_a in join_nodes and node_b in join_nodes]
                join_nodes_list += [[higher_edge_id, join_node]
                                    for join_node in join_nodes]
                join_edges_list += [[higher_edge_id, join_edge]
                                    for join_edge in join_edges]
                if join_edges:
                    edge_types_list.append(1)
                else:
                    edge_types_list.append(0)

            if not join_nodes_list:
                graph.join_node_index = torch.empty((2, 0), dtype=torch.long)
            else:
                graph.join_node_index = torch.tensor(
                    join_nodes_list, dtype=torch.long).T.contiguous()
            if not join_edges_list:
                graph.join_edge_index = torch.empty((2, 0), dtype=torch.long)
            else:
                graph.join_edge_index = torch.tensor(
                    join_edges_list, dtype=torch.long).T.contiguous()
            if not edge_types_list:
                graph.higher_edge_types = torch.empty((0), dtype=torch.long)
            else:
                graph.higher_edge_types = torch.tensor(
                    edge_types_list, dtype=torch.long)

        return graph

class MolGraphFeaturizer(ABC):
    pass

class MolGraphFeaturizer2D(MolGraphFeaturizer):
    fragment_pipeline = Compose([
        RingsPaths(vocab_size=30),
        FragmentRepresentation(vocab_size=30),
    ])

    @staticmethod
    def featurize(smiles_list: List[str], y_list: List[float]) -> List:
        return [
            MolGraphFeaturizer2D._create_data_record(smiles_list[i], y_list[i])
            for i in range(len(smiles_list))
        ]

    @staticmethod
    def _create_data_record(mol_smiles: str, y: float) -> Data:
        mol = Chem.MolFromSmiles(mol_smiles)
        if mol is None:
            raise ValueError(f"Failed to parse SMILES: {mol_smiles}")
        mol = Chem.AddHs(mol)  # Optional: include Hs for consistent atom indices

        data = pyg_from_smiles(mol_smiles)  # Generate atom graph
        data.mol = mol                      # Attach RDKit mol object (required by RingsPaths)
        data.y = torch.tensor(y, dtype=torch.float)
        data.num_nodes = mol.GetNumAtoms()
        # Apply fragment-based transforms
        data = MolGraphFeaturizer2D.fragment_pipeline(data)
        
        return data

##############################################################


def drawit(
    m,
    cids=[-1],
    p=None,
    colors=(
        "cyanCarbon",
        "redCarbon",
        "blueCarbon",
        "magentaCarbon",
        "whiteCarbon",
        "purpleCarbon",
    ),
):
    if p is None:
        p = py3Dmol.view(width=400, height=400)
    p.removeAllModels()
    for i, cid in enumerate(cids):
        IPythonConsole.addMolToView(m, p, confId=cid)
    for i, cid in enumerate(cids):
        p.setStyle(
            {
                "model": i,
            },
            {"stick": {"colorscheme": colors[i % len(colors)]}},
        )
    p.zoomTo()
    # return p.show()
    return p

class SmilesBasedDataset(Dataset):

    def __init__(self, mode: str, data_dir: str, config: Namespace, dataset_idx: int):
        super().__init__(None, None, None)
        self.data_dir = data_dir
        self.dataset_name = config.dataset_name[dataset_idx]
        self.featurizer = MolGraphFeaturizer2D()
        df = pd.read_csv(f"{data_dir}/{config.dataset_name[dataset_idx]}/{mode}.csv")
        smiles_list = df["smiles"].to_numpy()
        y_list = df[config.target[dataset_idx]].to_numpy()
        self.data_list = self.featurizer.featurize(smiles_list, y_list)

    def len(self):
        return len(self.data_list)

    def get(self, idx):
        return self.data_list[idx]


def calculate_len(path_to_file):
    num_lines = -1  # the first row is a header
    with open(path_to_file, "r") as file:
        for line in file:
            if line.strip() != "":
                num_lines += 1
    return num_lines


def load_conformer(conformers_dir, mol_id) -> List[MolWithRepeatingConformers]:
    mol_id = RDKitConformersGenerator.conformers_filename_prefix(mol_id.strip())
    file_name = f"{mol_id}.pkl"
    files = os.listdir(conformers_dir)
    if file_name not in files:
        raise ValueError(f"Conformers for molecule {mol_id} not found")
    file_path = os.path.join(conformers_dir, file_name)
    with open(file_path, "rb") as f:
        mol = pickle.load(f)
    mol.mol_id = mol_id
    return [mol]


class LargeConformerBasedDataset(Dataset):
    def __init__(self, mode: str, data_dir: str, config: Namespace, dataset_idx: int, return_spd = False, fold=None):
        super().__init__()
        self.return_spd = return_spd
        self.mode = mode
        self.dataset_fields = ["smiles", config.target[dataset_idx], "mol_id"]
        self.conformers_generator = RDKitConformersGenerator()
        self.featurizer = MolGraphFeaturizer3D()
        self.dataset_name = config.dataset_name[dataset_idx]
        if fold:
            self.data_dir = data_dir
            self.conformers_dir = f"{self.data_dir}/{self.dataset_name}/{fold}/conformers_{mode}"
            self.data_file_path = f"{self.data_dir}/{self.dataset_name}/{fold}/{mode}.csv"
        else:
            self.data_dir = data_dir
            self.conformers_dir = f"{self.data_dir}/{self.dataset_name}/conformers_{mode}"
            self.data_file_path = f"{self.data_dir}/{self.dataset_name}/{mode}.csv"

        df_dset = pd.read_csv(self.data_file_path)
        self.groundtruth = df_dset[config.target[dataset_idx]].tolist()
        self.num_conformers = config.num_conformers

        self.n_samples = calculate_len(self.data_file_path)

    def len(self):
        return self.n_samples

    def get(self, idx):
        sample = self._get_element(idx)
        mol_id = sample[:, 2].astype(str)[0].strip()
        y_list = [sample[:, 1].astype(float)]
        smiles = sample[:, 0][0].strip()

        mols = load_conformer(self.conformers_dir, mol_id)

        # 3D featurization
        data_list, conformers_list = self.featurizer.featurize(
            mols, y_list, self.num_conformers, self.return_spd, f"{self.data_dir}/{self.dataset_name}/spd/{self.mode}"
        )

        # 2D fragment featurization (used only for x_covalent)
        mol2d_featurizer = MolGraphFeaturizer2D()
        graph2d = mol2d_featurizer.featurize([smiles], [y_list[0]])[0]

        fragment_pipeline = Compose([
            RingsPaths(vocab_size=30),
            FragmentRepresentation(vocab_size=30),
        ])
        graph2d = fragment_pipeline(graph2d)

        # Attach 2D graph to 3D data
        data_3d = data_list[0]
        data_3d.graph2d = graph2d

        num_atoms_index = LargeConformerBasedDataset.create_num_atoms_index(conformers_list)

        return data_3d, num_atoms_index[0], mol_id

    def _get_element(self, idx):
        with open(self.data_file_path, "r") as file:
            header = file.readline()
            for line_idx, line in enumerate(file):
                if idx == line_idx:
                    csv_string = f"{header}{line.strip()}"
                    df = pd.read_csv(StringIO(csv_string))[self.dataset_fields]
                    return df.to_numpy()

    @staticmethod
    def create_num_atoms_index(conformers: List[List[Conformer]]) -> List[List[int]]:
        node_index = []  # Batch indices assigning each atom to a separate molecule
        for mol_conformers in conformers:
            mol_nodes = []
            for mol_conformer in mol_conformers:
                m_nodes = mol_conformer.GetOwningMol().GetNumAtoms()
                mol_nodes.append(m_nodes)
            node_index.append(mol_nodes)
        return node_index

    @staticmethod
    def collate_fn(batch, return_mol_name = False):
        """
        batch: (B, (return from get method))
        """
        mol_id = -1
        mol_batch_index = []
        conf_node_batch = []
        node_count = 0
        mol_name_list = []

        graph2d_list = []
        all_data = []
        max_num_node = max(batch[i][1][0] for i in range(len(batch)))
        spd_batch = []
        for i in range(len(batch)):
            data_3d_list = batch[i][0].to_data_list()  
            mol_encodings = batch[i][1]               
            graph2d = batch[i][0].graph2d             

            num_confs = len(data_3d_list)
            num_nodes = mol_encodings[0]

            spd = getattr(batch[i][0], 'spd', None) # [num_conformers, Ni, Ni]
            if spd is not None: 
                spd = spd.long() +1 # pad 0 so must increase all values by 1
                if num_nodes < max_num_node: 
                    new_spd = spd.new_zeros([num_confs, max_num_node, max_num_node], dtype = spd.dtype)
                    new_spd[:, :num_nodes, :num_nodes] = spd 
                    spd = new_spd #  [num_confs, max_num_node, max_num_node]
                spd_batch.append(spd)

            for j in range(num_confs):
                mol_id += 1
                mol_batch_index.append(torch.full((mol_encodings[j],), mol_id))

            conf_node_batch.extend((torch.arange(num_nodes) + node_count).repeat(num_confs))
            node_count += num_nodes
            mol_name_list.append(batch[i][2])

            graph2d_list.extend([graph2d] * num_confs)

            all_data.extend(data_3d_list)

        data_batch = Batch.from_data_list(all_data)
        data_batch.conf_node_batch = torch.LongTensor(conf_node_batch)
        data_batch.graph2d = graph2d_list  
        data_batch.spd = None if not spd_batch else torch.cat(spd_batch) # [num_confs*batch_size, max_num_node, max_num_node]
        batch_node_index = torch.cat(mol_batch_index).long()

        if not return_mol_name: 
            return data_batch, batch_node_index
        else: 
            return data_batch, batch_node_index, mol_name_list

    @staticmethod
    def collate_fn_visual(batch):
        """
        batch: (B, (return from get method))
        """
        mol_id = -1
        mol_batch_index = []
        ## keep conformers
        conformers = []
        for i in range(len(batch)):
            mol_encodings = batch[i][1]
            conformers.append(batch[i][2])
            for j in range(len(mol_encodings)):
                mol_id += 1
                mol_batch_index.append(torch.Tensor([mol_id for _ in range(mol_encodings[j])]))
        data_batch = Batch.from_data_list(
            [item for sublist in [t[0].to_data_list() for t in batch] for item in sublist]
        )
        batch_node_index = torch.cat(tuple(mol_batch_index)).long()
        return data_batch, batch_node_index, conformers


class BDEDataset(LargeConformerBasedDataset):
    def __init__(self, mode: str, data_dir: str, config: Namespace, dataset_idx: int, fold=None):
        super().__init__(mode, data_dir, config, dataset_idx, fold)
        self.featurizer = MolGraphFeaturizerBDE()
        self.data_dir = data_dir
        self.dataset_fields = ["smiles", config.target[dataset_idx], "mol_id"]

    def _load_conformer(self, smiles, conformers_dir, mol_id) -> List[MolWithRepeatingConformers]:
        file_name = f"{mol_id}.pkl"
        files = os.listdir(conformers_dir)
        if file_name not in files:
            raise ValueError(f"Conformers for molecule {mol_id} not found")
        file_path = os.path.join(conformers_dir, file_name)
        with open(file_path, "rb") as f:
            mol = pickle.load(f)

        smiles = Chem.MolToSmiles(mol)

        return [MolWithRepeatingConformers(smiles, mol, mol_id, self.num_conformers)]

    def get(self, idx):
        df_ = pd.read_csv(self.data_file_path)
        df_idx = df_.iloc[idx]
        mol_id = df_idx["mol_id"]
        y_list = [df_idx[self.dataset_fields[1]]]
        smiles = df_idx["smiles"]
        assert os.path.exists(self.conformers_dir), "Conformers directory does not exist"
        mols = self._load_conformer(smiles, self.conformers_dir, mol_id)
        # logging.info('Featurizing conformer')
        data_list, conformers_list = self.featurizer.featurize(
            mols, y_list, self.num_conformers
        )  ## num_conformers is set in the config file
        # logging.info(f'Featurized {len(conformers)} conformer')

        # logging.info('Creating num_atoms_index')
        num_atoms_index = LargeConformerBasedDataset.create_num_atoms_index(conformers_list)
        # logging.info('Created num_atoms_index')
        return data_list[0], num_atoms_index[0]


class LargeConformerBasedDatasetNTrials(LargeConformerBasedDataset):
    def get(self, idx):
        sample = self._get_element(idx)
        mol_id = sample[:, 2].astype(str)[0].strip()
        y_list = [sample[:, 1].astype(float)]
        assert os.path.exists(self.conformers_dir), "Conformers directory does not exist"
        mols = load_conformer(self.conformers_dir, mol_id)

        # logging.info('Featurizing conformer')
        data_list, conformers_list = self.featurizer.featurize_n_times(
            mols, y_list, self.num_conformers, 10
        )
        # logging.info(f'Featurized {len(conformers)} conformer')

        # logging.info('Creating num_atoms_index')
        num_atoms_index = []
        for i in range(len(data_list[0])):
            num_atoms_index.append(
                LargeConformerBasedDataset.create_num_atoms_index([conformers_list[0][i]])
            )
        # logging.info('Created num_atoms_index')

        return data_list[0], num_atoms_index[0]


class GEOMDataset(Dataset):
    def __init__(self, mode: str, data_dir: str, config: Namespace, dataset_idx: int):
        super().__init__()

        self.target = config.target[dataset_idx]
        self.dataset_fields = ["smiles", self.target, "mol_id"]
        self.featurizer = MolGraphFeaturizer3D()
        # self.data_dir = f'{data_dir}/molecule_net'
        self.data_dir = data_dir
        self.dataset_name = config.dataset_name[dataset_idx]
        self.data_file_path = f"{self.data_dir}/{self.dataset_name}/{mode}.csv"
        self.num_conformers = config.num_conformers

        with open(os.path.join(self.data_dir, self.dataset_name, "summary.json"), "r") as f:
            molnet_summary = json.load(f)

        self.dataset_dict = molnet_summary

        self.n_samples = calculate_len(self.data_file_path)

    def len(self):
        return self.n_samples

    def get(self, idx):
        sample = self._get_element(idx)
        mol_id = sample["mol_id"][0].astype(str).strip()
        y_list = [sample[self.target][0].astype(float)]
        smiles = sample["smiles"][0].strip()
        mols = self._load_conformer(mol_id, smiles)

        # logging.info('Featurizing conformer')
        data_list, conformers_list = self.featurizer.featurize(mols, y_list, self.num_conformers)
        # logging.info(f'Featurized {len(conformers)} conformer')

        # logging.info('Creating num_atoms_index')
        num_atoms_index = LargeConformerBasedDataset.create_num_atoms_index(conformers_list)
        # logging.info('Created num_atoms_index')
        return data_list[0], num_atoms_index[0]

    def _get_element(self, idx):
        with open(self.data_file_path, "r") as file:
            header = file.readline()
            for line_idx, line in enumerate(file):
                if idx == line_idx:
                    csv_string = f"{header}{line.strip()}"
                    return pd.read_csv(StringIO(csv_string))[self.dataset_fields]

    def _load_conformer(self, mol_id, smiles) -> List[MolWithRepeatingConformers]:
        # logging.info(f'Loading conformer {mol_id} from {self.conformers_dir}')

        file_name = self.dataset_dict[smiles]["pickle_path"]
        pickle_path = os.path.join(self.data_dir, file_name)
        with open(pickle_path, "rb") as f:
            conf_dic = pickle.load(f)

        mol = Chem.MolFromSmiles(smiles)
        mol = Chem.AddHs(mol)

        conformers = [conf["rd_mol"].GetConformers()[0] for conf in conf_dic["conformers"]]
        for conformer in conformers:
            mol.AddConformer(conformer, assignId=True)
        return [MolWithRepeatingConformers(smiles, mol, mol_id, self.num_conformers)]
        