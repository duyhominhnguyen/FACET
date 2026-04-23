########## USAGE ##########
#1. cd into $REPO_WORKDIR
#2. run: bash conan_fgw/script/conan_fgw_debug.sh
#Wormhole ckpt for each dataset: 
# esol: /media/caduser/MyBook/trung/3d_molecule/checkpoints/esol/h4_l3_em64_lr5e-5_ep500_nonorm/checkpoint_best.pth
# freesolv: /media/caduser/MyBook/trung/3d_molecule/checkpoints/freesolv/h4_l3_em64_lr1e-5_ep1000_nonorm/checkpoint_best.pth
# bace: /media/caduser/MyBook/trung/3d_molecule/checkpoints/bace/h4_l3_em64_lr1e-5_ep1000_nonorm/checkpoint_best.pth
# lipo: /media/caduser/MyBook/trung/3d_molecule/checkpoints/lipo/h4_l3_em64_lr1e-5_ep1000_nonorm/checkpoint_best.pth

#conan_fgw_pre_ckpt_dir for each dataset: 
#esol/bace/lipo (stage 1 with 5 conformers): $REPO_WORKDIR/models/schnet_<dataset>_5/stage1_2Dfrag
#freesolv (stage 1 with 10 conformers): $REPO_WORKDIR/models/schnet_freesolv_10/stage1_2Dfrag
###########################


# Check if the .env file exists
if [ ! -f .env ]
then
  # If the .env file exists, export the environment variables defined in it
  export $(cat .env | xargs)
fi

# Set the working directory to the current directory
export WORKDIR=$(pwd)
# Add the working directory to the PYTHONPATH
export PYTHONPATH="$WORKDIR:$PYTHONPATH"
# Get the current date and time in the format YYYY-MM-DD-T
DATE=2024-08-21-03:47:54

# Define variables for the model, task, dataset, number of conformers, and number of runs
model=schnet                      
task=property_regression
n_cfm_conan_fgw=5
runs=5

# Set the visible CUDA devices to GPUs 0, 1, 2, and 3 for using Distributed Data Parallel
export CUDA_VISIBLE_DEVICES=2,3,4,5
# Run the FGW (Fused Gromov-Wasserstein) training stage

#################### ESOL ####################
ds=esol
n_cfm_conan_fgw_pre=5
python conan_fgw/src/train_val.py \
        --config_path=${WORKDIR}/conan_fgw/config/$model/$task/$ds/$ds\_$n_cfm_conan_fgw\_bc.yaml \
        --cuda_device=0 \
        --data_root=${WORKDIR} \
        --number_of_runs=$runs \
        --checkpoints_dir=${WORKDIR}/models \
        --logs_dir=${WORKDIR}/outputs \
        --run_name=$model\_$ds\_$n_cfm_conan_fgw \
        --stage=conan_fgw \
        --model_name=${model} \
        --run_id= graphtransformer_w_fragment \
        --conan_fgw_pre_ckpt_dir=${WORKDIR}/models/schnet_$ds\_$n_cfm_conan_fgw_pre/stage1_2Dfrag \
        --fgw_calculation wormhole \
        --verbose \
        --use_wormhole_adapter before \
        --wormhole_type graph_transformer \
        --wormhole_ckpt ${WORKDIR}/models/wormhole_ckpt/$ds/h4_l3_em64_lr5e-5_ep500_nonorm_w_frag/checkpoint_best.pth

#################### FREESOLV ####################
ds=freesolv
n_cfm_conan_fgw_pre=10
python conan_fgw/src/train_val.py \
        --config_path=${WORKDIR}/conan_fgw/config/$model/$task/$ds/$ds\_$n_cfm_conan_fgw\_bc.yaml \
        --cuda_device=0 \
        --data_root=${WORKDIR} \
        --number_of_runs=$runs \
        --checkpoints_dir=${WORKDIR}/models \
        --logs_dir=${WORKDIR}/outputs \
        --run_name=$model\_$ds\_$n_cfm_conan_fgw \
        --stage=conan_fgw \
        --model_name=${model} \
        --run_id= graphtransformer_w_fragment \
        --conan_fgw_pre_ckpt_dir=${WORKDIR}/models/schnet_$ds\_$n_cfm_conan_fgw_pre/stage1_2Dfrag \
        --fgw_calculation wormhole \
        --verbose \
        --use_wormhole_adapter before \
        --wormhole_type graph_transformer \
        --wormhole_ckpt ${WORKDIR}/models/wormhole_ckpt/$ds/h4_l3_em64_lr1e-5_ep1000_nonorm_w_frag/checkpoint_best.pth

#################### BACE ####################
ds=bace
n_cfm_conan_fgw_pre=5
python conan_fgw/src/train_val.py \
        --config_path=${WORKDIR}/conan_fgw/config/$model/$task/$ds/$ds\_$n_cfm_conan_fgw\_bc.yaml \
        --cuda_device=0 \
        --data_root=${WORKDIR} \
        --number_of_runs=$runs \
        --checkpoints_dir=${WORKDIR}/models \
        --logs_dir=${WORKDIR}/outputs \
        --run_name=$model\_$ds\_$n_cfm_conan_fgw \
        --stage=conan_fgw \
        --model_name=${model} \
        --run_id= graphtransformer_w_fragment \
        --conan_fgw_pre_ckpt_dir=${WORKDIR}/models/schnet_$ds\_$n_cfm_conan_fgw_pre/stage1_2Dfrag \
        --fgw_calculation wormhole \
        --verbose \
        --use_wormhole_adapter before \
        --wormhole_type graph_transformer \
        --wormhole_ckpt ${WORKDIR}/models/wormhole_ckpt/$ds/h4_l3_em64_lr1e-5_ep1000_nonorm_w_frag/checkpoint_best.pth

#################### LIPO ####################
ds=lipo
n_cfm_conan_fgw_pre=5
python conan_fgw/src/train_val.py \
        --config_path=${WORKDIR}/conan_fgw/config/$model/$task/$ds/$ds\_$n_cfm_conan_fgw\_bc.yaml \
        --cuda_device=0 \
        --data_root=${WORKDIR} \
        --number_of_runs=$runs \
        --checkpoints_dir=${WORKDIR}/models \
        --logs_dir=${WORKDIR}/outputs \
        --run_name=$model\_$ds\_$n_cfm_conan_fgw \
        --stage=conan_fgw \
        --model_name=${model} \
        --run_id= graphtransformer_w_fragment \
        --conan_fgw_pre_ckpt_dir=${WORKDIR}/models/schnet_$ds\_$n_cfm_conan_fgw_pre/stage1_2Dfrag \
        --fgw_calculation wormhole \
        --verbose \
        --use_wormhole_adapter before \
        --wormhole_type graph_transformer \
        --wormhole_ckpt ${WORKDIR}/models/wormhole_ckpt/$ds/h4_l3_em64_lr1e-5_ep1000_nonorm_w_frag/checkpoint_best.pth
