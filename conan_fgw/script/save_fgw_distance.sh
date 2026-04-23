############ USAGE ############
# 1. cd into /media/caduser/MyBook_2/trung/conan-fgw
# 2. run: CUDA_VISIBLE_DEVICES=<GPU ID> bash conan_fgw/script/save_fgw_distance.sh <name of dataset: esol, lipo, freesolv, bace> <path to folder storing checkpoint>
###############################
# Set the working directory to the current directory
export WORKDIR=$(pwd)
# Add the working directory to the PYTHONPATH
export PYTHONPATH="$WORKDIR:$PYTHONPATH"
# Get the current date and time in the format YYYY-MM-DD-T

# Define variables for the model, task, dataset, number of conformers, and number of runs
model=schnet                      
task=property_regression
ds=$1 ## lipo || esol || freesolv || bace
n_cfm_conan_fgw_pre=5
n_cfm_conan_fgw=5

# Run the FGW (Fused Gromov-Wasserstein) training stage
python conan_fgw/src/save_fgw_distance.py \
        --config_path=${WORKDIR}/conan_fgw/config/$model/$task/$ds/$ds\_$n_cfm_conan_fgw\_bc_save_fgw.yaml \
        --cuda_device=0 \
        --data_root=${WORKDIR} \
        --stage=conan_fgw \
        --model_name=${model} \
        --fgw_save_folder=${WORKDIR}/data/$ds/fgw_pair_graph_w_frag_spd_node-wise_norm \
        --conan_ckpt=$2 \
        --data_norm_type_before_fgw node-wise \
        #--conan_ckpt=/media/caduser/MyBook_2/trung/conan-fgw/models/schnet_esol_5/2025-01-01-21:38:57
        # --verbose