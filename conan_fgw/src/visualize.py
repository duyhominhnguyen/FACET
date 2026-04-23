import networkx as nx
import matplotlib.pyplot as plt
from rdkit import Chem
from torch_geometric.utils import to_networkx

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

# from conan_fgw.src.data.conformers.generators import MolWithRepeatingConformers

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


# from conan_fgw.src.data.conformers.generators import (
#     RDKitConformersGenerator,
#     MolWithRepeatingConformers,
# )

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
        # mol = Chem.AddHs(mol)  # Optional: include Hs for consistent atom indices

        data = pyg_from_smiles(mol_smiles)  # Generate atom graph
        data.mol = mol                      # Attach RDKit mol object (required by RingsPaths)
        data.y = torch.tensor(y, dtype=torch.float)
        data.num_nodes = mol.GetNumAtoms()
        # Apply fragment-based transforms
        data = MolGraphFeaturizer2D.fragment_pipeline(data)
        
        return data
import networkx as nx
import matplotlib.pyplot as plt

def visualize_hetero_fragment_graph_clean(data, save_path="hetero_graph_clean.png"):
    mol = data.mol
    G = nx.Graph()
    num_atoms = mol.GetNumAtoms()
    num_fragments = data.fragments.size(0)

    # === Nodes ===
    for atom_idx in range(num_atoms):
        G.add_node(atom_idx, type='atom', label=f"A{atom_idx}")
    for frag_id in range(num_fragments):
        frag_node = num_atoms + frag_id
        G.add_node(frag_node, type='fragment')

    # === Atom–Atom edges ===
    for bond in mol.GetBonds():
        a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        G.add_edge(a1, a2, type='atom-atom')

    # === Atom–Fragment edges ===
    for i in range(data.fragments_edge_index.size(1)):
        atom_id, frag_id = data.fragments_edge_index[:, i]
        G.add_edge(atom_id.item(), num_atoms + frag_id.item(), type='atom-fragment')

    # === Fragment–Fragment edges (if shared atoms) ===
    frag_atoms = {i: set() for i in range(num_fragments)}
    for atom_id, frag_infos in enumerate(data.substructures):
        for frag_id, _ in frag_infos:
            frag_atoms[frag_id].add(atom_id)
    for i in range(num_fragments):
        for j in range(i + 1, num_fragments):
            if frag_atoms[i] & frag_atoms[j]:
                G.add_edge(num_atoms + i, num_atoms + j, type='fragment-fragment')

    # === Layout ===
    atom_pos = nx.spring_layout(G.subgraph(range(num_atoms)), seed=42)

    # Fragment positions: average of connected atom positions (barycenter)
    frag_pos = {}
    for frag_id in range(num_fragments):
        frag_node = num_atoms + frag_id
        connected_atoms = [
            data.fragments_edge_index[0, i].item()
            for i in range(data.fragments_edge_index.size(1))
            if data.fragments_edge_index[1, i].item() == frag_id
        ]
        if connected_atoms:
            xs = [atom_pos[a][0] for a in connected_atoms]
            ys = [atom_pos[a][1] for a in connected_atoms]
            frag_pos[frag_node] = (sum(xs) / len(xs), sum(ys) / len(ys))
        else:
            frag_pos[frag_node] = (0, 0)

    pos = {**atom_pos, **frag_pos}

    # === Draw edges ===
    edge_styles = {
        'atom-atom': {'color': 'black', 'style': 'solid', 'width': 1.5, 'alpha': 1.0},
        'atom-fragment': {'color': 'purple', 'style': 'solid', 'width': 1.0, 'alpha': 0.8},
        'fragment-fragment': {'color': 'gray', 'style': 'dashed', 'width': 1.0, 'alpha': 0.6},
    }
    for etype in edge_styles:
        edges = [(u, v) for u, v, d in G.edges(data=True) if d['type'] == etype]
        nx.draw_networkx_edges(
            G, pos, edgelist=edges,
            edge_color=edge_styles[etype]['color'],
            style=edge_styles[etype]['style'],
            width=edge_styles[etype]['width'],
            alpha=edge_styles[etype]['alpha']
        )

    # === Draw nodes ===
    atom_nodes = [n for n, d in G.nodes(data=True) if d['type'] == 'atom']
    frag_nodes = [n for n, d in G.nodes(data=True) if d['type'] == 'fragment']

    nx.draw_networkx_nodes(G, pos, nodelist=atom_nodes,
                           node_color='black', node_size=50, label='Atoms')
    nx.draw_networkx_nodes(G, pos, nodelist=frag_nodes,
                           node_color='purple', node_size=50, node_shape='o', label='Fragments')

    # === Labels for fragments (optional) ===
    # for n in frag_nodes:
    #     x, y = pos[n]
    #     plt.text(x, y + 0.05, G.nodes[n]['label'], fontsize=6, ha='center', va='bottom')

    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)

    plt.show()

# Example usage
data = MolGraphFeaturizer2D._create_data_record("Cc1cccc(C)c1", 0.0)
visualize_hetero_fragment_graph_clean(data)
