from argparse import ArgumentParser

import scipy
import torch
from torch.utils.data import DataLoader

from conan_fgw.src.data.fgw_dataset import FGW_RegressionDataset
from conan_fgw.src.model.graph_embeddings.modules import GraphormerGraphEncoder
from conan_fgw.src.model.utils import seed_everything


def count_parameters(model, only_trainable=False):
    if only_trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


cmd_args_parser = ArgumentParser()
cmd_args_parser.add_argument("--dataset", type=str, choices=["esol", "freesolv", "lipo", "bace"], help="Dataset type.")
cmd_args_parser.add_argument("--data_root", type=str, help="Root directory for the data.")
cmd_args_parser.add_argument("--checkpoint_path", type=str, help="Link to checkpoint.")
cmd_args_parser.add_argument("--num_conformers", type=int, help="Number of conformers in a molecule.")
cmd_args_parser.add_argument("--normalize", action='store_true', help="whether to scale point cloud to range [-1,1]")
cmd_args_parser.add_argument("--use_decoder", action='store_true', help="whether to use both encoder and decoder of Wormhole")

args = cmd_args_parser.parse_args()


def main(args):
    test_data = FGW_RegressionDataset(args.data_root, 'test', args.num_conformers, normalize=args.normalize, return_spd=True)
    test_loader = DataLoader(test_data, 1, False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using {device} device")

    model = GraphormerGraphEncoder(num_atoms=512 * 9, num_in_degree=512, num_out_degree=512,
                                   num_edges=1536, num_spatial=512, num_edge_dis=128,
                                   edge_type='multi_hop', multi_hop_max_dist=5, num_encoder_layers=12,
                                   embedding_dim=64, ffn_embedding_dim=64, num_attention_heads=8,
                                   dropout=0.0, attention_dropout=0.1, activation_dropout=0.1,
                                   layerdrop=0.0, encoder_normalize_before=True, pre_layernorm=False,
                                   apply_graphormer_init=True, activation_fn='gelu', embed_scale=None,
                                   freeze_embeddings=False, n_trans_layers_to_freeze=0, export=False,
                                   traceable=False, q_noise=0, qn_block_size=8)
    model.load_state_dict(torch.load(args.checkpoint_path, weights_only=True))
    model.to(device)
    print(model)
    print('Total parameters: {}'.format(count_parameters(model, only_trainable=False)))
    print('Trainable parameters: {}'.format(count_parameters(model, only_trainable=True)))

    tri_u_ind = torch.triu_indices(args.num_conformers, args.num_conformers, 1).T

    print('============================ Evaluate on test set ============================')

    model.eval()
    epoch_loss = 0.0
    true_w2 = []
    enc_L2 = []

    with torch.inference_mode():
        for step, (node_features, edge_index, x_covalent_nodes, spatial_pos, fgw_distances) in enumerate(test_loader):
            true_w2.append(fgw_distances[0])
            loss, _, _ = shared_step(args, node_features, edge_index, x_covalent_nodes, spatial_pos, fgw_distances, model, device, enc_L2, tri_u_ind=tri_u_ind)
            epoch_loss += loss.item()
        true_w2 = torch.cat(true_w2).numpy()
        enc_L2 = torch.cat(enc_L2).detach().cpu().numpy()
        correlation, _ = scipy.stats.pearsonr(true_w2, enc_L2)
    epoch_loss = epoch_loss / len(test_loader)
    print('Test loss: {}, test correlation: {}'.format(epoch_loss, correlation))


def shared_step(args, node_features, edge_index, x_covalent_nodes, spatial_pos, fgw_distances, model, device, enc_L2, **kwargs):
    tri_u_ind = kwargs['tri_u_ind']

    node_features = node_features[0].to(device)

    edge_index = edge_index[0].to(device)
    in_degree = edge_index.long().sum(dim=-1) + 1

    attn_bias = torch.zeros(
        [edge_index.size(0), edge_index.size(1) + 1, edge_index.size(1) + 1],
        dtype=torch.float, device=edge_index.device,
    )
    x_covalent_nodes = x_covalent_nodes[0].to(device)
    attn_bias_2d = torch.matmul(x_covalent_nodes, x_covalent_nodes.T)
    attn_bias[:, 1:, 1:] = attn_bias[:, 1:, 1:] + attn_bias_2d.unsqueeze(0)

    spatial_pos = spatial_pos[0].to(device)

    fgw_distances = fgw_distances[0].to(device)

    wormhole_input = {'batched_data': {
        'x': node_features, 'spatial_pos': spatial_pos,
        'in_degree': in_degree, 'attn_bias': attn_bias, 'out_degree': in_degree,
    }}
    enc, _ = model(**wormhole_input)

    enc_pairwise_dist = torch.mean(torch.square(enc[tri_u_ind[:, 0]] - enc[tri_u_ind[:, 1]]), dim=1)
    enc_loss = torch.mean(torch.square(fgw_distances - enc_pairwise_dist))
    enc_L2.append(enc_pairwise_dist)

    dec_loss = 0.0
    loss = enc_loss
    return (loss, enc_loss, dec_loss)


if __name__ == '__main__':
    seed_everything(282)
    main(args)
