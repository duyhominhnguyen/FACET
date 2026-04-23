import math
import os
import os.path as osp
from argparse import ArgumentParser

import scipy
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.nn.models.schnet import RadiusInteractionGraph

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
cmd_args_parser.add_argument("--log_dir", type=str, help="Directory for logging.")
cmd_args_parser.add_argument("--run_name", type=str, help="Name for logging and checkpoint save.")
cmd_args_parser.add_argument("--log_step", type=int, default=10, help="Log after every log_step steps.")
cmd_args_parser.add_argument("--save_dir", type=str, help="Directory for saving model weights.")
cmd_args_parser.add_argument("--num_conformers", type=int, help="Number of conformers in a molecule.")
cmd_args_parser.add_argument("--normalize", action='store_true', help="whether to scale point cloud to range [-1,1]")
cmd_args_parser.add_argument("--use_decoder", action='store_true', help="whether to use both encoder and decoder of Wormhole")
cmd_args_parser.add_argument("--evaluate_on_test", action='store_true', help="whether to evaluate on test set after training")
cmd_args_parser.add_argument("--num_epochs", type=int, help="Number of epochs.")
cmd_args_parser.add_argument("--lr", type=float, help="Learning rate.")
cmd_args_parser.add_argument("--drop_2d_feat_wormhole", action='store_true', help="Do not use 2D feature within Transformer")

cmd_args_parser.add_argument("--num_encoder_layers", type=int, default=12, help="number of encoder layers for GraphTransformer")
cmd_args_parser.add_argument("--num_attention_heads", type=int, default=8, help="number of attention heads for GraphTransformer")
cmd_args_parser.add_argument("--attention_dropout", type=float, default=0.1, help="attention dropout for GraphTransformer")
cmd_args_parser.add_argument("--activation_dropout", type=float, default=0.1, help="activation dropout for GraphTransformer")

args = cmd_args_parser.parse_args()


def main(args):
    training_data = FGW_RegressionDataset(args.data_root, 'train', args.num_conformers, normalize=args.normalize, return_spd=True)
    val_data = FGW_RegressionDataset(args.data_root, 'val', args.num_conformers, normalize=args.normalize, return_spd=True)
    test_data = FGW_RegressionDataset(args.data_root, 'test', args.num_conformers, normalize=args.normalize, return_spd=True)

    train_loader = DataLoader(training_data, 1, True)
    val_loader = DataLoader(val_data, 1, False)
    test_loader = DataLoader(test_data, 1, False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using {device} device")
    model = GraphormerGraphEncoder(num_atoms=512 * 9, num_in_degree=512, num_out_degree=512,
                                   num_edges=1536, num_spatial=512, num_edge_dis=128,
                                   edge_type='multi_hop', multi_hop_max_dist=5, num_encoder_layers=args.num_encoder_layers,
                                   embedding_dim=64, ffn_embedding_dim=64, num_attention_heads=args.num_attention_heads,
                                   dropout=0.0, attention_dropout=args.attention_dropout, activation_dropout=args.activation_dropout,
                                   layerdrop=0.0, encoder_normalize_before=True, pre_layernorm=False,
                                   apply_graphormer_init=True, activation_fn='gelu', embed_scale=None,
                                   freeze_embeddings=False, n_trans_layers_to_freeze=0, export=False,
                                   traceable=False, q_noise=0, qn_block_size=8).to(device)
    print(model)
    print('Total parameters: {}'.format(count_parameters(model, only_trainable=False)))
    print('Trainable parameters: {}'.format(count_parameters(model, only_trainable=True)))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    writer = SummaryWriter(osp.join(args.log_dir, args.run_name))
    tri_u_ind = torch.triu_indices(args.num_conformers, args.num_conformers, 1).T
    interaction_graph = RadiusInteractionGraph(cutoff=10, max_num_neighbors=32)

    checkpoint_path = osp.join(args.save_dir, args.run_name)
    if not os.path.exists(checkpoint_path):
        os.makedirs(checkpoint_path)

    val_correlation = -math.inf
    best_epoch = None

    for epoch in range(args.num_epochs):
        print(f"Epoch {epoch}\n--------------------------------------------------------------------")
        train(args, epoch, writer, train_loader, model, optimizer, device, tri_u_ind=tri_u_ind)
        current_correlation = test(args, 'val', epoch, writer, val_loader, model, device, tri_u_ind=tri_u_ind)
        if current_correlation > val_correlation:
            val_correlation = current_correlation
            best_epoch = epoch
            print('Saving best model at epoch {}'.format(epoch))
            torch.save(model.state_dict(), osp.join(checkpoint_path, 'checkpoint_best.pth'))
    if args.evaluate_on_test:
        print('Evaluate on test set after training...')
        print('Loading model checkpoint from epoch {}'.format(best_epoch))
        model.load_state_dict(torch.load(osp.join(checkpoint_path, 'checkpoint_best.pth'), weights_only=True))
        _ = test(args, 'test', 0, writer, test_loader, model, device, tri_u_ind=tri_u_ind)

    print('Finish training.')


def shared_step(args, node_features, edge_index, x_covalent_nodes, spatial_pos, fgw_distances, model, device, enc_L2, **kwargs):
    tri_u_ind = kwargs['tri_u_ind']

    node_features = node_features[0].to(device)

    edge_index = edge_index[0].to(device)
    in_degree = edge_index.long().sum(dim=-1) + 1

    attn_bias = torch.zeros(
        [edge_index.size(0), edge_index.size(1) + 1, edge_index.size(1) + 1],
        dtype=torch.float, device=edge_index.device,
    )

    if not args.drop_2d_feat_wormhole:
        x_covalent_nodes = x_covalent_nodes[0].to(device)
        x_covalent_norm = x_covalent_nodes / x_covalent_nodes.norm(dim=1)[:, None]
        attn_bias_2d = torch.matmul(x_covalent_norm, x_covalent_norm.T)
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


def test(args, split, epoch, writer, dataloader, model, device, **kwargs):
    model.eval()
    epoch_loss = 0.0
    true_w2 = []
    enc_L2 = []
    with torch.inference_mode():
        for step, (node_features, edge_index, x_covalent_nodes, spatial_pos, fgw_distances) in enumerate(dataloader):
            true_w2.append(fgw_distances[0])
            loss, _, _ = shared_step(args, node_features, edge_index, x_covalent_nodes, spatial_pos, fgw_distances, model, device, enc_L2, **kwargs)
            epoch_loss += loss.item()
        true_w2 = torch.cat(true_w2).numpy()
        enc_L2 = torch.cat(enc_L2).detach().cpu().numpy()
        correlation, _ = scipy.stats.pearsonr(true_w2, enc_L2)
    epoch_loss = epoch_loss / len(dataloader)
    writer.add_scalar('epoch_loss/' + split, epoch_loss, epoch)
    writer.add_scalar('epoch_correlation/' + split, correlation, epoch)
    print('Epoch: {}, {} loss: {}, {} correlation: {}'.format(epoch, split, epoch_loss, split, correlation))

    return correlation


def train(args, epoch, writer, dataloader, model, optimizer, device, **kwargs):
    running_loss = 0.0
    running_enc_loss = 0.0
    running_dec_loss = 0.0
    epoch_loss = 0.0
    true_w2 = []
    enc_L2 = []
    model.train()
    for step, (node_features, edge_index, x_covalent_nodes, spatial_pos, fgw_distances) in enumerate(dataloader):
        true_w2.append(fgw_distances[0])
        loss, enc_loss, dec_loss = shared_step(args, node_features, edge_index, x_covalent_nodes, spatial_pos, fgw_distances, model, device, enc_L2, **kwargs)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        running_loss += loss.item()
        running_enc_loss += enc_loss.item()
        if args.use_decoder:
            running_dec_loss += dec_loss.item()
        epoch_loss += loss.item()
        if step % args.log_step == args.log_step - 1:
            running_loss /= args.log_step
            running_enc_loss /= args.log_step

            if args.use_decoder:
                running_dec_loss /= args.log_step
                print('Epoch: {}, Step: {}, total loss: {}, enc_loss: {}, dec_loss: {}'.format(
                    epoch, epoch * len(dataloader) + step, running_loss, running_enc_loss, running_dec_loss))
                writer.add_scalar('training_loss/dec_loss', running_dec_loss, epoch * len(dataloader) + step)
                running_dec_loss = 0.0
            else:
                print('Epoch: {}, Step: {}, total loss: {}, enc_loss: {}'.format(
                    epoch, epoch * len(dataloader) + step, running_loss, running_enc_loss))

            writer.add_scalar('training_loss/loss', running_loss, epoch * len(dataloader) + step)
            writer.add_scalar('training_loss/enc_loss', running_enc_loss, epoch * len(dataloader) + step)
            running_loss = 0.0
            running_enc_loss = 0.0
    true_w2 = torch.cat(true_w2).numpy()
    enc_L2 = torch.cat(enc_L2).detach().cpu().numpy()
    correlation, _ = scipy.stats.pearsonr(true_w2, enc_L2)

    print('Epoch: {}, train loss: {}, train correlation: {}'.format(epoch, epoch_loss / len(dataloader), correlation))
    writer.add_scalar('epoch_loss/train', epoch_loss / len(dataloader), epoch)
    writer.add_scalar('epoch_correlation/train', correlation, epoch)


if __name__ == '__main__':
    seed_everything(282)
    main(args)
