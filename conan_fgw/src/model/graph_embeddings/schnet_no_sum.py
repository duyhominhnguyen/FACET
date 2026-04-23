from typing import Optional, Callable
from functools import partial
import time
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import ModuleList
from torch_geometric.nn import SchNet, aggr
from torch_geometric.nn.models.schnet import InteractionBlock
from torch_geometric.typing import OptTensor
from torch_geometric.utils import to_dense_adj, to_dense_batch

from conan_fgw.src.model.fgw.barycenter import fgw_barycenters, normalize_tensor
from conan_fgw.src.model.fgw.utils import dist
from conan_fgw.src.model.fgw.bregman import fgw
from ..wasserstein_wormhole import Wormhole3d
import time

from .floyd_warshall import floyd_warshall
from .modules import GraphormerGraphEncoder
COVALENT_BONDS_ATTRS_DIM = 3


def get_list_node_features(out, mask):
    """
    Convert outputs of to_dense_batch to a list of different feature node matrices
    :param out:
    :param mask:
    :return:
    """
    our_filter = []
    for index, sample in enumerate(out):
        mask_index = mask[index]
        pos_true = (mask_index == True).nonzero().squeeze()
        our_filter.append(sample[pos_true])
    return our_filter


def get_list_node_features_batch(batch_size, num_conformers, out_ft_dense, mask_ft_dense):
    """
    - Given node features and masks output after calling out_ft_dense, mask_ft_dense = to_dense_batch(x, batch),
    return 'out_total' which is a list of node features for each batch size.
    len(out_total) is a batch size, len(out_total[i]) is the number of conformer graphs of each molecular;
    out_total[i][j] is the node feature matrices of the j-th conformer.
    Args:
        batch_size:
        num_conformers:
        out_ft_batch:
        mask_ft_batch:

    Returns: out_total

    """
    out_total = []
    start_index = 0
    for index in range(int(batch_size)):
        out_ft_batch = out_ft_dense[start_index : start_index + num_conformers, :, :] + 0.5
        mask_ft_batch = mask_ft_dense[start_index : start_index + num_conformers, :]
        start_index = start_index + num_conformers

        # remove redundancy
        # out_ft_filter = get_list_node_features(out_ft_batch, mask_ft_batch)
        # out_total.append(out_ft_filter)
        out_total.append([normalize_tensor(item, 0.1, 2.0) for item in out_ft_batch])
    return out_total

def get_list_node_features_batch2(batch_size, num_conformers, out_ft_dense, mask_ft_dense, norm_type = 'min-max'):
    out_total = []
    start_index = 0
    if norm_type == 'min-max': 
        bias = 0.5
        norm_func = partial(normalize_tensor, a=0.1, b=2.0)
    elif norm_type == 'node-wise': 
        bias = 0
        norm_func = lambda x: x/(torch.linalg.vector_norm(x, ord=2, dim=1, keepdim=True) + 1e-8)
    for index in range(int(batch_size)):
        out_ft_batch = out_ft_dense[start_index : start_index + num_conformers, :, :] + bias
        start_index = start_index + num_conformers
        out_total.append([norm_func(item) for item in out_ft_batch])
    return out_total

def get_adj_dense_batch(batch_size, num_conformers, adj_dense):
    """
    Given adj = to_dense_adj(edge_index=edge_index, batch=batch), return
    a list of adjacency matrices for each sample in batch size.
    Args:
        batch_size:
        num_conformers:
        adj_dense:

    Returns:

    """
    start_index = 0
    adj_dense_batch = []
    for index in range(int(batch_size)):
        adj_dense_batch.append(adj_dense[start_index : start_index + num_conformers, :, :])
        start_index = start_index + num_conformers
    return adj_dense_batch

def check_adapter_gradients(model):
    if hasattr(model, 'wasserstein_wormhole_adapter'):
        print("=== Wormhole Adapter Gradient Check ===")
        for name, param in model.wasserstein_wormhole_adapter.named_parameters():
            if param.requires_grad:
                grad_norm = param.grad.norm() if param.grad is not None else "No grad yet"
                print(f"{name}: {grad_norm}")

class WormholeAdapter(nn.Module):
    def __init__(self, hidden_dim=64):
        super(WormholeAdapter, self).__init__()
        self.fc = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x):
        out = self.fc(x)
        return F.relu(x + out)  # skip connection

class SchNetNoSum(SchNet):
    def __init__(
        self,
        device,
        hidden_channels: int = 128,
        num_filters: int = 128,
        num_interactions: int = 6,
        num_gaussians: int = 50,
        cutoff: float = 10.0,
        interaction_graph: Optional[Callable] = None,
        max_num_neighbors: int = 32,
        readout: str = "add",
        dipole: bool = False,
        mean: Optional[float] = None,
        std: Optional[float] = None,
        atomref: OptTensor = None,
        use_covalent: bool = False,
        use_readout: bool = True,
        cmd_args = None
    ):
        super().__init__(
            hidden_channels,
            num_filters,
            num_interactions,
            num_gaussians,
            cutoff,
            interaction_graph,
            max_num_neighbors,
            readout,
            dipole,
            mean,
            std,
            atomref,
        )
        self.device = device
        self.use_readout = use_readout
        self.use_covalent = use_covalent
        self.fgw_calculation = cmd_args.fgw_calculation
        self.use_wormhole_adapter = cmd_args.use_wormhole_adapter
        self.supervise_wormhole_every_n_step = cmd_args.supervise_wormhole_every_n_step
        self.num_pairs_to_supervise = cmd_args.num_pairs_to_supervise
        self.wormhole_type = cmd_args.wormhole_type
        self.data_norm_type_before_fgw = cmd_args.data_norm_type_before_fgw
        self.drop_2d_feat_wormhole = cmd_args.drop_2d_feat_wormhole
        self.lin1_bary = torch.nn.Linear(
            hidden_channels, hidden_channels // 2
        )  # MLP for barycenter
        self.lin2_bary = torch.nn.Linear(hidden_channels // 2, hidden_channels // 2)
        self.lin2 = torch.nn.Linear(hidden_channels // 2, hidden_channels // 2)

        if self.use_covalent:
            self.interactions_cov = ModuleList()
            for _ in range(num_interactions):
                block = InteractionBlock(
                    hidden_channels, COVALENT_BONDS_ATTRS_DIM, num_filters, cutoff
                )
                self.interactions_cov.append(block)
            self.lin1 = torch.nn.Linear(hidden_channels * 2, hidden_channels // 2)
            self.lin1_bary = torch.nn.Linear(
                hidden_channels * 2, hidden_channels // 2
            )  # MLP for barycenter
        if self.fgw_calculation == 'wormhole': 
            print('Computing Fused Gromov-Wasserstein distance by using WassersteinWormhole')
            if self.wormhole_type == 'transformer': 
                print('Using regular Transformer for Wormhole')
                self.wasserstein_wormhole = Wormhole3d(out_seq_len=cmd_args.out_seq_len, 
                                                    inp_dim=64, 
                                                    scale_weights=cmd_args.scale_weights, 
                                                    scale_out=True,
                                                    min_val=-1.0, 
                                                    max_val=1.0, 
                                                    use_decoder=False, 
                                                    predict_pos=False)
            elif self.wormhole_type == 'graph_transformer': 
                print('Using GraphTransformer for Wormhole')
                self.wasserstein_wormhole = GraphormerGraphEncoder(num_atoms=512*9, num_in_degree=512, num_out_degree=512, 
                                                                   num_edges=1536, num_spatial=512, num_edge_dis=128, 
                                                                   edge_type='multi_hop', multi_hop_max_dist=5, num_encoder_layers=12, 
                                                                   embedding_dim=64, ffn_embedding_dim=64, num_attention_heads=8, 
                                                                   dropout=0.0, attention_dropout=0.1, activation_dropout=0.1, 
                                                                   layerdrop=0.0, encoder_normalize_before=True, pre_layernorm=False, 
                                                                   apply_graphormer_init=True, activation_fn='gelu', embed_scale=None,
                                                                   freeze_embeddings=False, n_trans_layers_to_freeze=0, export=False, 
                                                                   traceable=False, q_noise=0, qn_block_size=8)
            else: 
                raise ValueError('Unknown architecture for Wormhole.')
            print('Number of parameters of Wormhole using {} is {}'.format(self.wormhole_type, count_parameters(self.wasserstein_wormhole)))
            if cmd_args.wormhole_ckpt: 
                print('Loading checkpoint for WassersteinWormhoel from {}'.format(cmd_args.wormhole_ckpt))
                self.wasserstein_wormhole.load_state_dict(torch.load(cmd_args.wormhole_ckpt, weights_only=True))
            else: 
                assert cmd_args.train_wormhole, "There is no checkpoint loaded for Wormhole, so it should not be frozen."
                print('Training Wormhole from scratch.')
            
            if cmd_args.train_wormhole: 
                print('Make parameters of Wormhole trainable...')
                for param in self.wasserstein_wormhole.parameters(): 
                    param.requires_grad = True
                if cmd_args.supervise_wormhole_every_n_step==-1: 
                    print('Wormhole is not supervised separately but trained end-to-end together with the entire network.')
                else: 
                    print('Wormhole is supervised with FGW distance every {} steps.'.format(cmd_args.supervise_wormhole_every_n_step))
                
            else: 
                print('Freeze parameters of Wormhole...')
                for param in self.wasserstein_wormhole.parameters(): 
                    param.requires_grad = False 
                assert cmd_args.supervise_wormhole_every_n_step==-1, "Wormhole is not trained, so it should not be supervised."

            # if self.use_wormhole_adapter != "none":
            #     assert cmd_args.wormhole_ckpt and not cmd_args.train_wormhole, "Wormhole checkpoint is not loaded or Wormhole model is being trained, which makes adding MLP unecessary."
            #     print('Adding MLP {} Wormhole'.format(self.use_wormhole_adapter))
            #     self.wasserstein_wormhole_adapter = nn.Sequential(nn.Linear(64, 512), 
            #                                                       nn.ReLU(), 
            #                                                       nn.Linear(512, 64))
            if self.use_wormhole_adapter != "none":
                assert cmd_args.wormhole_ckpt and not cmd_args.train_wormhole, \
                    "Wormhole checkpoint is not loaded or Wormhole model is being trained, which makes adding MLP unnecessary."
                print(f'Adding WormholeAdapter (64 -> 64 -> 64 with skip) [{self.use_wormhole_adapter}]')
                self.wasserstein_wormhole_adapter = WormholeAdapter(hidden_dim=64)
            print(f'Type of data normalization before fgw calculation: {self.data_norm_type_before_fgw}')

        elif self.fgw_calculation == 'manually': 
            print('Computing Fused Gromov-Wasserstein distance manually')
            print(f'Type of data normalization before fgw calculation: {self.data_norm_type_before_fgw}')
        else: 
            print('This is pretraining stage, so Fused Gromov-Wasserstein distance is not computed.')
        

    def forward(self, z: Tensor, pos: Tensor, batch: OptTensor = None, data_batch=None) -> Tensor:
        r"""
        Args:
            z (LongTensor): Atomic number of each atom with shape
                :obj:`[num_atoms]`.
            pos (Tensor): Coordinates of each atom with shape
                :obj:`[num_atoms, 3]`.
            batch (LongTensor, optional): Batch indices assigning each atom to
                a separate molecule with shape :obj:`[num_atoms]`.
                (default: :obj:`None`)
            data_batch (Batch, optional): Batch object with additional data, such as covalent bonds attributes
        """

        batch = torch.zeros_like(z) if batch is None else batch

        h = self.embedding(z)
        edge_index, edge_weight = self.interaction_graph(pos, batch)
        edge_attr = self.distance_expansion(edge_weight)

        for interaction in self.interactions:
            h = h + interaction(h, edge_index, edge_weight, edge_attr)

        if self.use_covalent:
            h_cov = self.embedding(z)
            edge_index_cov = data_batch.edge_index
            edge_weight_cov = torch.ones(edge_index_cov.shape[1], dtype=torch.float32).to(
                self.device
            )
            edge_attr_cov = data_batch.edge_attr.float()
            for interaction in self.interactions_cov:
                h_cov = h_cov + interaction(h_cov, edge_index_cov, edge_weight_cov, edge_attr_cov)
            h = torch.cat([h, h_cov], dim=1)

        h = self.lin1(h)
        h = self.lin2(h)
        h = self.act(h)
        # We don't need this layer because we want to aggregate embeddings not scalar values
        # h = self.lin2(h)

        if self.use_readout:
            out = self.readout(h, batch, dim=0)
        else:
            out = h

        return out

    def forward_3d_bary(
        self, z: Tensor, pos: Tensor, batch: OptTensor = None, data_batch=None
    ) -> Tensor:
        """
        Create two embeddings, one for standard 3D aggregation, second for barycenter
            Args:
        z (LongTensor): Atomic number of each atom with shape
            :obj:`[num_atoms]`.
        pos (Tensor): Coordinates of each atom with shape
            :obj:`[num_atoms, 3]`.
        batch (LongTensor, optional): Batch indices assigning each atom to
            a separate molecule with shape :obj:`[num_atoms]`.
            (default: :obj:`None`)
        data_batch (Batch, optional): Batch object with additional data, such as covalent bonds attributes
        """
        batch = torch.zeros_like(z) if batch is None else batch

        h_shared = self.embedding(z)
        edge_index, edge_weight = self.interaction_graph(pos, batch)
        edge_attr = self.distance_expansion(edge_weight)

        for interaction in self.interactions:
            h_shared = h_shared + interaction(h_shared, edge_index, edge_weight, edge_attr)

        if self.use_covalent:
            h_cov = self.embedding(z)
            edge_index_cov = data_batch.edge_index
            edge_weight_cov = torch.ones(edge_index_cov.shape[1], dtype=torch.float32).to(
                self.device
            )
            edge_attr_cov = data_batch.edge_attr.float()
            for interaction in self.interactions_cov:
                h_cov = h_cov + interaction(h_cov, edge_index_cov, edge_weight_cov, edge_attr_cov)
            h_shared = torch.cat([h_shared, h_cov], dim=1)

        h = self.lin1(h_shared)
        h = self.lin2(h)
        h = self.act(h)

        h_bary = self.lin1_bary(h_shared)
        h_bary = self.lin2_bary(h_bary)
        h_bary = self.act(h_bary)
        return h, h_bary

    def _compute_barycenter(
        self,
        node_feature: torch.Tensor,  ##  Node feature matrix [h, pos] if else outter
        edge_index: torch.Tensor,
        x_covalent_nodes: torch.Tensor, 
        spd_batch: OptTensor, 
        batch: torch.Tensor,
        batch_size: int,
        num_conformers: int,
        batch_idx: int
    ):
        out_ft_dense, mask_ft_dense = to_dense_batch(
            x=node_feature, batch=batch  ## [Nc*B*nodes] -> sum(nodes)
        )
        out_ft_batch = get_list_node_features_batch2(
            batch_size, num_conformers, out_ft_dense, mask_ft_dense, norm_type = self.data_norm_type_before_fgw
        )

        #prepare x_covalent_nodes 
        out_ft2d_dense, mask_ft2d_dense = to_dense_batch(x=x_covalent_nodes, batch=batch) # [B, Nmax, num_feature]
        out_ft2d_batch = get_list_node_features_batch2(batch_size, num_conformers, out_ft2d_dense, mask_ft2d_dense, norm_type = self.data_norm_type_before_fgw)

        adj_dense = to_dense_adj(
            edge_index=edge_index,
            batch=batch,
        )
        adj_dense_batch = get_adj_dense_batch(batch_size, num_conformers, adj_dense)
        F_bary_batch = torch.zeros(
            (batch_size * num_conformers, node_feature.shape[1]), device=self.device
        )
        index_bary = 0
        batch_time = []

        if self.supervise_wormhole_every_n_step!=-1 and (batch_idx+1)%(self.supervise_wormhole_every_n_step+1)==0:
            idx =torch.randperm(int(num_conformers*(num_conformers-1)/2))[:self.num_pairs_to_supervise]
            pair_indices = torch.triu_indices(num_conformers, num_conformers, 1).T[idx]
            wormhole_loss =  []
        else: 
            wormhole_loss = None
        
        for index in range(batch_size):

            out_ft_sample = out_ft_batch[index]
            out_ft2d_sample = out_ft2d_batch[index][0] # tensor size [Nmax, num_feature] (e.g 32,64)
            adj_dense_sample = adj_dense_batch[index]
            list_adjs = [item for item in adj_dense_sample]
            if adj_dense_sample[0].get_device() >= 0:
                w_tmp = [
                    torch.ones(t.shape[0], dtype=torch.float32).to(
                        adj_dense_sample[0].get_device()
                    )
                    / t.shape[0]
                    for t in list_adjs
                ]
                lambdas = torch.ones(len(list_adjs), dtype=torch.float32).to(
                    adj_dense_sample[0].get_device()
                ) / len(list_adjs)
            else:
                w_tmp = [
                    torch.ones(t.shape[0], dtype=torch.float32) / t.shape[0] for t in list_adjs
                ]
                lambdas = torch.ones(len(list_adjs), dtype=torch.float32) / len(list_adjs)

            if self.fgw_calculation == 'manually':
                start = time.perf_counter()
                F_bary, C_bary, log = fgw_barycenters(
                    N=adj_dense_sample.shape[1],
                    Ys=out_ft_sample,
                    Cs=list_adjs,
                    ps=w_tmp,
                    lambdas=lambdas,
                    warmstartT=True,
                    symmetric=True,
                    method="sinkhorn_log",
                    alpha=0.1,
                    solver="PGD",
                    fixed_structure=False,
                    fixed_features=False,
                    epsilon=0.1,
                    p=None,
                    loss_fun="square_loss",
                    max_iter=5,
                    tol=1e-2,
                    numItermax=5,
                    stopThr=1e-2,
                    verbose=False,
                    log=True,
                    init_C=list_adjs[0],
                    init_X=None,
                    random_state=None,
                    )
                h_out_bary = self.readout(F_bary, dim=0)
                batch_time.append(time.perf_counter() - start)
            elif self.fgw_calculation == 'wormhole':
                start = time.perf_counter()
                wormhole_feats = torch.stack(out_ft_sample) # [num_conformers, N, num_feature] = [5, N, 64]

                if self.wormhole_type == 'graph_transformer': 
                    cur_num_node = count_values_sorted_tensor(batch, index*num_conformers) # calculate number of node within a graph in this molecule 

                    # prepare node_features 
                    wormhole_feats[:, cur_num_node:, :] = 0 # [num_conformers, Nmax, 64]

                    # prepare spatial_pos
                    spatial_pos = spd_batch[index*num_conformers:(index+1)*num_conformers] # [num_conformers, Nmax, Nmax]

                    # prepare in_degree 
                    in_degree = adj_dense_sample.long().sum(dim=-1) +1 # [num_conformers, Nmax]
                    in_degree[:, cur_num_node:] = 0

                    # prepare attn_bias
                    attn_bias = torch.zeros([num_conformers, adj_dense_sample.size(1) + 1, adj_dense_sample.size(1) + 1], dtype= torch.float, device = adj_dense_sample.device).fill_(float("-inf"))
                    attn_bias[:, :, :cur_num_node+1] = 0 # [num_conformers, Nmax + 1, Nmax + 1]
                    if not self.drop_2d_feat_wormhole: 
                        out_ft2d = out_ft2d_sample[:cur_num_node, :] # [cur_num_node, 64]
                        out_ft2d_norm = out_ft2d/out_ft2d.norm(dim=1)[:, None] # normalizing out_ft2d
                        attn_bias_2d = torch.mm(out_ft2d_norm, out_ft2d_norm.T) # [num_node, num_node]
                        attn_bias[:, 1:cur_num_node+1, 1:cur_num_node+1] = attn_bias[:, 1:cur_num_node+1, 1:cur_num_node+1] + attn_bias_2d.unsqueeze(0)
                    
                    wormhole_input = {'batched_data':{'x': wormhole_feats, 'spatial_pos': spatial_pos, 'in_degree': in_degree, 'attn_bias':attn_bias, 'out_degree': in_degree}}

                else: #'transformer': 
                    wormhole_edges = adj_dense_sample # [num_conformers, N, N] = [5, N, N]
                    wormhole_prob_measure = torch.stack(w_tmp) # [num_conformers, N]
                    if self.drop_2d_feat_wormhole: 
                        out_ft2d_sample = None

                    wormhole_input = {'batched_data':{'x': wormhole_feats, 'prob_measure': wormhole_prob_measure, 'edge_index': wormhole_edges, 'x_covalent_nodes': out_ft2d_sample}, 'deterministic': False}

                # enc: tensor size [5,64]
                # dec: tensor size [5,out_seq_len, 67] ?
                if self.use_wormhole_adapter == "before": 
                    wormhole_feats = self.wasserstein_wormhole_adapter(wormhole_feats)
                    wormhole_input['batched_data']['x'] = wormhole_feats

                enc, _ = self.wasserstein_wormhole(**wormhole_input)

                if self.use_wormhole_adapter == "after":
                    enc = self.wasserstein_wormhole_adapter(enc)

                h_out_bary = enc.mean(dim = 0) # [64]

                ####################### Supervise Wormhole occasionally #######################

                if self.supervise_wormhole_every_n_step!=-1 and (batch_idx+1)%(self.supervise_wormhole_every_n_step+1)==0:
                    out_ft_sample2 = [item.detach() for item in out_ft_sample]
                    adj_dense_sample2 = adj_dense_sample.detach()
                    w_tmp2 = [item.detach() for item in w_tmp]
                    list_adjs2 = [item for item in adj_dense_sample2]


                    wormhole_feats2 = torch.stack(out_ft_sample2) # [num_conformers, N, num_feature] = [5, N, 64]
                    wormhole_edges2 = adj_dense_sample2 # [num_conformers, N, N] = [5, N, N]
                    wormhole_prob_measure2 = torch.stack(w_tmp2) # [num_conformers, N]

                    if self.drop_2d_feat_wormhole: 
                        out_ft2d_sample2 = None
                    else: 
                        out_ft2d_sample2 = out_ft2d_sample.detach()
                    # enc2: tensor size [5,64]
                    # dec2: tensor size [5,out_seq_len, 67] ?
                    wormhole_input2 = {'batched_data':{'x': wormhole_feats2, 'prob_measure': wormhole_prob_measure2, 'edge_index': wormhole_edges2, 'x_covalent_nodes': out_ft2d_sample2}, 'deterministic': False}
                    enc2, _ = self.wasserstein_wormhole(**wormhole_input2)
                    
                    fgw_distances = []
                    for j in range(self.num_pairs_to_supervise): 
                        M = dist(out_ft_sample2[pair_indices[j, 0]], out_ft_sample2[pair_indices[j, 1]])
                        _, log = fgw(
                            M,
                            list_adjs2[pair_indices[j, 0]],
                            list_adjs2[pair_indices[j, 1]],
                            w_tmp2[pair_indices[j, 0]],
                            w_tmp2[pair_indices[j, 1]],
                            loss_fun="square_loss",
                            epsilon=0.1,
                            symmetric=True,
                            alpha=0.1,
                            G0=None,
                            max_iter=200,
                            tol=1e-4,
                            solver="PGD",
                            verbose=False,
                            log=True,
                            method='sinkhorn_log', 
                            numItermax=10, 
                            stopThr=0.01,
                            init_x=None, 
                            random_state=None
                            )
                        fgw_distances.append(log['fgw_dist'])
                    fgw_distances = torch.stack(fgw_distances).squeeze() # tensor size self.num_pairs_to_supervise
                    enc_pairwise_dist = torch.mean(torch.square(enc2[pair_indices[:,0]] - enc2[pair_indices[:,1]]), dim=1)# tensor size self.num_pairs_to_supervise
                    enc_loss = torch.mean(torch.square(fgw_distances - enc_pairwise_dist))
                    wormhole_loss.append(enc_loss)

                ####################### End of Wormhole supervision ###########################
                batch_time.append(time.perf_counter() - start)
            F_bary_batch[index_bary : index_bary + num_conformers, :] = h_out_bary.repeat(
                num_conformers, 1
            )
            index_bary = index_bary + num_conformers
        if self.supervise_wormhole_every_n_step!=-1 and (batch_idx+1)%(self.supervise_wormhole_every_n_step+1)==0:
            wormhole_loss = torch.stack(wormhole_loss).squeeze().mean()
        batch_time = sum(batch_time)/len(batch_time)
        node_feature = self.readout(node_feature, batch, dim=0)
        return (node_feature, F_bary_batch, batch_time, wormhole_loss)

    def forward_w_barycenter(
        self,
        z: Tensor,
        pos: Tensor,
        x_covalent_nodes: Tensor, 
        spd: OptTensor,
        num_conformers: int,
        batch: OptTensor = None,
        data_batch=None,
        max_iter: int = 100,
        epsilon: float = 0.1,
        batch_idx: int = 0
    ) -> Tensor:
        r"""
        Args:
            z (LongTensor): Atomic number of each atom with shape
                :obj:`[num_atoms]`.
            pos (Tensor): Coordinates of each atom with shape
                :obj:`[num_atoms, 3]`.
            batch (LongTensor, optional): Batch indices assigning each atom to
                a separate molecule with shape :obj:`[num_atoms]`.
                (default: :obj:`None`)
            data_batch (Batch, optional): Batch object with additional data, such as covalent bonds attributes
        """
        batch = torch.zeros_like(z) if batch is None else batch

        # h = self.embedding(z)
        h_3d, h_bary = self.forward_3d_bary(z, pos, batch)
        edge_index, edge_weight = self.interaction_graph(pos, batch)
        # edge_attr = self.distance_expansion(edge_weight)

        batch_size = int(len(batch.unique()) / num_conformers)
        h_3d_non, h_bary, batch_time, wormhole_loss = self._compute_barycenter(
            node_feature=h_bary,
            edge_index=edge_index,
            x_covalent_nodes=x_covalent_nodes, 
            spd_batch = spd, 
            batch=batch,
            batch_size=batch_size,
            num_conformers=num_conformers,
            batch_idx=batch_idx
        )
        h_3d = self.readout(h_3d, batch, dim=0)
        return h_3d, h_bary, batch_time, wormhole_loss


class SchNetWithMultipleReturns(SchNet):
    def __init__(
        self,
        hidden_channels: int = 128,
        num_filters: int = 128,
        num_interactions: int = 6,
        num_gaussians: int = 50,
        cutoff: float = 10.0,
        interaction_graph: Optional[Callable] = None,
        max_num_neighbors: int = 32,
        readout: str = "add",
        dipole: bool = False,
        mean: Optional[float] = None,
        std: Optional[float] = None,
        atomref: OptTensor = None,
        use_covalent: bool = False,
        use_readout: bool = True,
    ):
        super().__init__(
            hidden_channels,
            num_filters,
            num_interactions,
            num_gaussians,
            cutoff,
            interaction_graph,
            max_num_neighbors,
            readout,
            dipole,
            mean,
            std,
            atomref,
        )
        self.use_readout = use_readout
        self.use_covalent = use_covalent
        if self.use_covalent:
            self.interactions_cov = ModuleList()
            for _ in range(num_interactions):
                block = InteractionBlock(
                    hidden_channels, COVALENT_BONDS_ATTRS_DIM, num_filters, cutoff
                )
                self.interactions_cov.append(block)
            self.lin1 = torch.nn.Linear(hidden_channels * 2, hidden_channels // 2)

            # self.covalent_linear = torch.nn.Linear(COVALENT_BONDS_ATTRS_DIM, hidden_channels)
            # self.assembled_linear = torch.nn.Linear(hidden_channels, hidden_channels)
        self.mean_aggregation = aggr.MeanAggregation()
        self.sum_aggregation = aggr.SumAggregation()

    def forward(
        self,
        z: Tensor,
        pos: Tensor,
        batch: OptTensor = None,
        data_batch=None,
        conformers_index=None,
    ):
        r"""
        Args:
            z (LongTensor): Atomic number of each atom with shape
                :obj:`[num_atoms]`.
            pos (Tensor): Coordinates of each atom with shape
                :obj:`[num_atoms, 3]`.
            batch (LongTensor, optional): Batch indices assigning each atom to
                a separate molecule with shape :obj:`[num_atoms]`.
                (default: :obj:`None`)
            data_batch (Batch, optional): Batch object with additional data, such as covalent bonds attributes
        """
        batch = torch.zeros_like(z) if batch is None else batch

        h = self.embedding(z)
        edge_index, edge_weight = self.interaction_graph(pos, batch)

        edge_attr = self.distance_expansion(edge_weight)

        for interaction in self.interactions:
            h = h + interaction(h, edge_index, edge_weight, edge_attr)

        if self.use_covalent:
            h_cov = self.embedding(z)
            edge_index_cov = data_batch.edge_index
            edge_weight_cov = torch.ones(edge_index_cov.shape[1], dtype=torch.float32).to(
                self.device
            )
            edge_attr_cov = data_batch.edge_attr.float()
            for interaction in self.interactions_cov:
                h_cov = h_cov + interaction(h_cov, edge_index_cov, edge_weight_cov, edge_attr_cov)
            h = torch.cat([h, h_cov], dim=1)

        h = self.lin1(h)
        h = self.act(h)
        # We don't need this layer because we want to aggregate embeddings not scalar values
        # h = self.lin2(h)

        return h, edge_index, edge_attr

def count_values_sorted_tensor(x, value):
    """
    Count how many times `value` appears in the sorted tensor `x`.
    """
    left = torch.searchsorted(x, value, right=False)
    right = torch.searchsorted(x, value, right=True)
    return (right - left).item()
def count_parameters(model):
    return sum(p.numel() for p in model.parameters())