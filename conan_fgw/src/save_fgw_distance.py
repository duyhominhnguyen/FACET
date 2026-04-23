import os
import pickle
from functools import partial
import torch
from torch.utils.data import DataLoader
from torch_geometric.utils import to_dense_adj, to_dense_batch
from conan_fgw.src.config_parser import config_yaml_parser, cmd_args_parser
from conan_fgw.src.data.datasets import LargeConformerBasedDataset
from conan_fgw.src.train_val import create_model
from conan_fgw.src.model.graph_embeddings.schnet_no_sum import get_list_node_features_batch2, get_adj_dense_batch
from conan_fgw.src.utils import get_device, get_conan_fgw_pre_ckpt
from conan_fgw.src.model.utils import seed_everything
from conan_fgw.src.model.fgw.utils import dist
from conan_fgw.src.model.fgw.bregman import fgw
from conan_fgw.src.data.conformers.generators import RDKitConformersGenerator

def main():
    cmd_args = cmd_args_parser()
    cmd_args.add_argument("--fgw_save_folder", type=str, help="Path to saved FGW distance folder.")
    cmd_args.add_argument("--conan_ckpt", type=str, help="Path to saved ConAN checkpoint")
    cmd_args = cmd_args.parse_args()
    config_path = cmd_args.config_path
    data_dir = f"{cmd_args.data_root}/data"
    cuda_device = cmd_args.cuda_device
    number_of_runs = cmd_args.number_of_runs
    stage = cmd_args.stage
    model_name = cmd_args.model_name

    config_parser = config_yaml_parser()
    config = config_parser.instantiate_classes(config_parser.parse_path(f"{config_path}"))

    base_seed = 5
    for run_idx in range(number_of_runs):
        run_idx += 1
        seed_everything(base_seed + run_idx)

        dataset_class, _ = (
            config.experiment.dataset_class,
            config.experiment.datamodule_class,
            )

        dataset_idx = 0
        device, is_distributed = get_device(config, cuda_device)

        train_dataset=dataset_class("train", data_dir, config, dataset_idx, return_spd = True)
        val_dataset=dataset_class("val", data_dir, config, dataset_idx, return_spd = True)
        test_dataset=dataset_class("test", data_dir, config, dataset_idx, return_spd = True)

        collate_fn_w_mol_name = partial(LargeConformerBasedDataset.collate_fn, return_mol_name = True)
        train_loader = DataLoader(dataset=train_dataset,batch_size=config.batch_size,collate_fn=collate_fn_w_mol_name,num_workers=8)
        val_loader = DataLoader(dataset=val_dataset,batch_size=config.batch_size,collate_fn=collate_fn_w_mol_name,num_workers=8)
        test_loader = DataLoader(dataset=test_dataset,batch_size=config.batch_size,collate_fn=collate_fn_w_mol_name,num_workers=8)
        loaders = {'train': train_loader, 'val': val_loader, 'test': test_loader}

        model = create_model(
                dataset_class=dataset_class,  # Class representing the dataset.
                config=config,  # Configuration object containing experiment parameters.
                data_dir=data_dir,  # Directory path where the data is stored.
                dataset_idx=dataset_idx,  # Index of the dataset to be used.
                is_distributed=False,  # Flag indicating if model training is distributed.
                cmd_args=cmd_args,
                model_name=model_name,  # Name of the model to be created. Options: ["schnet", "visnet"]
                stage=stage,  # Stage of the experiment. Options: ["conan_fgw_pre", "conan_fgw"]
            )
        print(config.dataset_name[dataset_idx])
        conan_ckpt = get_conan_fgw_pre_ckpt(conan_fgw_pre_ckpt_dir=cmd_args.conan_ckpt, run_idx=run_idx)
        print(conan_ckpt)
        assert config.dataset_name[dataset_idx] in conan_ckpt, "This checkpoint may not be intended for this dataset, please check again carefully" 
        checkpoint = torch.load(conan_ckpt)
        #model.load_state_dict(checkpoint["state_dict"])
        missing_keys, unexpected_keys = model.load_state_dict(checkpoint["state_dict"], strict = False) # check again if we need to include  fragment_adaptor in extraction stage
        assert all('fragment_adaptor' in s for s in missing_keys), "Some keys that are present in model are missing from state_dict"
        model.to(device)
        model.eval()
        
        if hasattr(model, 'fragment_projection'):
            print(f"fragment_projection device: {next(model.fragment_projection.parameters()).device}")
        else:
            print("Warning: Model does not have fragment_projection")
        print(f'Type of data normalization before fgw calculation: {cmd_args.data_norm_type_before_fgw}')
        
        for split, loader in loaders.items(): 
            pos_max = []
            pos_min = []
            os.makedirs(os.path.join(cmd_args.fgw_save_folder, f"run:{run_idx}",split), exist_ok=True)
            print('----------------------------------------- Run:{}   processing {} split -----------------------------------------'.format(run_idx, split))
            for _batch in loader: 
                _batch, node_index, mol_name_list = _batch

                z = _batch.z.to(device)
                pos = _batch.pos.to(device)
                num_conformers = config.num_conformers
                batch = node_index.to(device)
                mol_id = RDKitConformersGenerator.conformers_filename_prefix(mol_name_list[0].strip())
                pos_max.append(pos.max(dim=0)[0])
                pos_min.append(pos.min(dim=0)[0])
                with torch.inference_mode():
                    _, node_feature = model.node_embeddings_model.forward_3d_bary(z, pos, batch)
                    edge_index, _ = model.node_embeddings_model.interaction_graph(pos, batch)
                batch_size = config.batch_size


                out_ft_dense, mask_ft_dense = to_dense_batch(x=node_feature, batch=batch)
                out_ft_batch = get_list_node_features_batch2(batch_size, num_conformers, out_ft_dense, mask_ft_dense, cmd_args.data_norm_type_before_fgw)

                adj_dense = to_dense_adj(edge_index=edge_index,batch=batch)
                adj_dense_batch = get_adj_dense_batch(batch_size, num_conformers, adj_dense)

                x_covalent_batch = []
                if hasattr(model, 'gat_embeddings_model'):
                    node_level_features = None
                    def hook(module, input, output):
                        nonlocal node_level_features
                        node_level_features = output 
                    hook_handle = model.gat_embeddings_model.gat_conv2.register_forward_hook(hook)
                    try:
                        _batch.x = _batch.x.to(device)
                        _batch.edge_index = _batch.edge_index.to(device)
                        _batch.edge_attr = _batch.edge_attr.to(device)
                        _batch.batch = _batch.batch.to(device)
                        num_nodes_list = [_batch.graph2d[0].num_nodes for data in _batch.to_data_list()]
                        fragment_features = model.extract_fragment_features(_batch.graph2d, num_nodes_list, _batch)
                        x_augmented = torch.cat([_batch.x, fragment_features], dim=1).to(device)
                        with torch.inference_mode():
                            _ = model.gat_embeddings_model(
                                x_augmented, _batch.edge_index, _batch.edge_attr, _batch.batch
                            )
                            if node_level_features is not None:
                                x_covalent = model.transformation_matrix_cov(node_level_features)
                                x_covalent_dense, mask_covalent = to_dense_batch(x=x_covalent, batch=batch)
                                x_covalent_batch = get_list_node_features_batch2(batch_size, num_conformers, x_covalent_dense, mask_covalent, cmd_args.data_norm_type_before_fgw)
                    except AttributeError as e:
                        print(f"Warning: Failed to extract fragment features or compute x_covalent: {e}")
                        x_covalent_batch = [None] * batch_size
                else:
                    print("Warning: Model does not have gat_embeddings_model, skipping x_covalent extraction")
                    x_covalent_batch = [None] * batch_size

                #We assume that batch_size = 1 here 

                Ys = out_ft_batch[0] #list of 5 tensor size [Nmax, num_feature] (e.g 5,32,64) --> each is feature matrix H of a conformer
                adj_dense_sample = adj_dense_batch[0]
                Cs = [item for item in adj_dense_sample] # lists of 5 tensor size [Nmax, Nmax] --> each is structure matrix A of a conformer

                ps = [torch.ones(t.shape[0], dtype=torch.float32).to(adj_dense_sample[0].get_device())/ t.shape[0] for t in Cs] # list of 5 tensor size [Nmax] --> each is probability measure of nodes within corresponding conformer 
                num_nodes = Ys[0].shape[0]

                fgw_pair_graph = {}
                for i in range(num_conformers): 
                    fgw_pair_graph['G{}_features'.format(i+1)] = Ys[i].detach().cpu()
                    fgw_pair_graph['G{}_edges'.format(i+1)] = Cs[i].detach().cpu()
                    fgw_pair_graph['G{}_prob_measure'.format(i+1)] = ps[i].detach().cpu()
                    fgw_pair_graph['G{}_smiles'.format(i+1)] = _batch.smiles[i]
                    fgw_pair_graph['G{}_spd'.format(i+1)] = _batch.spd[i]

                fgw_pair_graph['mol_id'] = mol_id
                if x_covalent_batch[0] is not None:
                    fgw_pair_graph['x_covalent'] = x_covalent_batch[0][0].detach().cpu()
                fgw_distances = {}
                
                for i in range(num_conformers): 
                    for j in range(i+1, num_conformers):
                        print('Calculating FGW distance between conformer {}th and conformer {}th of molecule {}'.format(i,j, mol_id))
                        M = dist(Ys[i], Ys[j])
                        T, log = fgw(
                            M,
                            Cs[i],
                            Cs[j],
                            ps[i],
                            ps[j],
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
                        fgw_distances['{},{}'.format(i,j)] = log['fgw_dist'].item()
                fgw_pair_graph['fgw_distances'] = fgw_distances

                with open(os.path.join(cmd_args.fgw_save_folder, f"run:{run_idx}", split, mol_id + '.pkl'), 'wb') as handle:
                    pickle.dump(fgw_pair_graph, handle, protocol=pickle.HIGHEST_PROTOCOL)
            pos_max = torch.stack(pos_max).max(dim=0)[0].tolist()
            pos_min = torch.stack(pos_min).min(dim=0)[0].tolist()
            with open(os.path.join(cmd_args.fgw_save_folder, f"run:{run_idx}", split, 'pos.pkl'), 'wb') as handle:
                pickle.dump({'pos_max':pos_max, 'pos_min':pos_min}, handle, protocol=pickle.HIGHEST_PROTOCOL)

if __name__ == "__main__":
    seed_everything(5)
    main()