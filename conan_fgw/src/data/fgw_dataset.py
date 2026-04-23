import os
import os.path as osp
import pickle

import torch
from torch.utils.data import Dataset


class FGW_RegressionDataset(Dataset):
    def __init__(self, data_root, split='train', num_conformers=5, normalize=False, return_spd=False):
        self.data_path = osp.join(data_root, split)
        self.filelist = sorted([
            file for file in os.listdir(self.data_path)
            if (osp.isfile(osp.join(self.data_path, file)) and file != 'pos.pkl')
        ])
        self.num_conformers = num_conformers
        self.normalize = normalize
        self.return_spd = return_spd

        total_point_cloud = []
        scale_weights = []
        for file in self.filelist:
            molecule_weight = []
            with open(osp.join(self.data_path, file), 'rb') as f:
                data = pickle.load(f)
            for i in range(self.num_conformers):
                total_point_cloud.append(data['G{}_features'.format(i + 1)])
                molecule_weight.append(data['G{}_prob_measure'.format(i + 1)])
            molecule_weight = torch.stack(molecule_weight)
            molecule_weight = torch.exp(-torch.xlogy(molecule_weight, molecule_weight).sum(dim=1)).mean()
            scale_weights.append(molecule_weight)

        total_point_cloud = torch.cat(total_point_cloud, dim=0)
        max_feature, _ = total_point_cloud.max(dim=0)
        min_feature, _ = total_point_cloud.min(dim=0)

        self.scale_weights = torch.tensor(scale_weights).mean().item()
        self.avg_seq_len = int(self.scale_weights)
        self.max_feature = max_feature
        self.min_feature = min_feature
        with open(osp.join(self.data_path, 'pos.pkl'), 'rb') as f:
            position = pickle.load(f)
        self.pos_max = torch.tensor(position['pos_max']).unsqueeze(0)
        self.pos_min = torch.tensor(position['pos_min']).unsqueeze(0)

    def __len__(self):
        return len(self.filelist)

    def __getitem__(self, index):
        data_file = self.filelist[index]
        with open(osp.join(self.data_path, data_file), 'rb') as f:
            data = pickle.load(f)
        node_features = []
        edge_index = []
        prob_measure = []
        fgw_distances = []
        spatial_pos = []
        for i in range(self.num_conformers):
            node_features.append(data['G{}_features'.format(i + 1)])
            edge_index.append(data['G{}_edges'.format(i + 1)])
            prob_measure.append(data['G{}_prob_measure'.format(i + 1)])
            spatial_pos.append(data['G{}_spd'.format(i + 1)])
            for j in range(i + 1, self.num_conformers):
                fgw_distances.append(data['fgw_distances']['{},{}'.format(i, j)])
        node_features = torch.stack(node_features)
        edge_index = torch.stack(edge_index)
        prob_measure = torch.stack(prob_measure)
        spatial_pos = torch.stack(spatial_pos)
        fgw_distances = torch.tensor(fgw_distances)
        x_covalent_nodes = data['x_covalent']

        if self.normalize:
            max_feature = self.max_feature[None, None, :]
            min_feature = self.min_feature[None, None, :]
            node_features = 2 * (node_features - min_feature) / (max_feature - min_feature) - 1

        if self.return_spd:
            return node_features, edge_index, x_covalent_nodes, spatial_pos, fgw_distances
        else:
            return node_features, edge_index, prob_measure, x_covalent_nodes, fgw_distances
