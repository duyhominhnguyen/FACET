# USAGE
# cd into /media/caduser/MyBook_2/DATA/ConAN-pp/conan_fgw/src
# run python save_shortest_path.py --data-folder <folder containing conformers_train/val/test>

import sys

from os import listdir
from os.path import isfile, join
from argparse import ArgumentParser
import pickle
import pathlib
import numpy as np
import torch
from torch_geometric.nn.models.schnet import RadiusInteractionGraph
from torch_geometric.utils import to_dense_adj
#from model.graph_embeddings.floyd_warshall import floyd_warshall

import pyximport
pyximport.install(setup_args={"include_dirs": np.get_include()})
from model.graph_embeddings import algos

modulepath = pathlib.Path(__file__).parent.resolve() # $WORKDIR/conan-fgw/src
sys.path.append(modulepath)
def main(): 
    cmd_args = ArgumentParser()
    cmd_args.add_argument("--data-folder", type=str, default = '', help="Path to data folder containing conformers. for e.g /media/caduser/MyBook_2/DATA/ConAN-pp/data/esol")
    cmd_args = cmd_args.parse_args()
    data_folder = cmd_args.data_folder

    interaction_graph = RadiusInteractionGraph(cutoff=10, max_num_neighbors=32)

    splits = ['train', 'val', 'test']
    for split in splits: 
        print(f"====================== Processing {split} folder ======================")
        data_file_path = f"{data_folder}/conformers_{split}"
        save_file_path = f"{data_folder}/spd/{split}"
        pathlib.Path(save_file_path).mkdir(parents=True, exist_ok=True)

        files = [f for f in listdir(data_file_path) if isfile(join(data_file_path, f))]
        for file in files:
            print(f"Processing {file}")
            with open(join(data_file_path, file), 'rb') as f:
                mols = pickle.load(f) # MolWithRepeatingConformers object 
            conformers = mols.get_conformers() # list of all conformers type rdkit.Chem.rdchem.Conformer 
            spd_list = []
            for conformer in conformers: 
                pos = torch.tensor(conformer.GetPositions(), dtype=torch.float) # [num_node, 3]
                num_confs = pos.size(0)
                batch = torch.zeros(num_confs, dtype = torch.int64)
                edge_index, _ = interaction_graph(pos, batch) # [2, num_edge]
                adj_dense = to_dense_adj(edge_index, batch) # [1, num_node, num_node]
                #shortest_path_result, _ = floyd_warshall(adj_dense.squeeze()) 
                shortest_path_result, _ = algos.floyd_warshall(adj_dense.squeeze().bool().numpy()) # [num_node, num_node]
                spd_list.append(torch.from_numpy(shortest_path_result))
            with open(join(save_file_path, file), 'wb') as f:
                pickle.dump(spd_list, f, protocol=pickle.HIGHEST_PROTOCOL)

if __name__ == "__main__":
    main()