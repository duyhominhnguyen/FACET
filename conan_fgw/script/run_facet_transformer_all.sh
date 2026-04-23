########## USAGE ##########
#1. cd into /media/caduser/MyBook/trung/conan-fgw
#2. run: bash conan_fgw/script/run_facet_transformer_all.sh <dataset: esol || freesolv || bace || lipo> <num conformers> <num_runs> <gpu_device> <exp_name> 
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

# Define variables for the model, task, dataset, number of conformers, and number of runs
model=schnet   
task=property_regression
ds=$1 ## lipo || esol || freesolv || bace
if [[ "$ds" == "freesolv" ]]; then
   n_cfm_conan_fgw_pre=10
else
   n_cfm_conan_fgw_pre=5
fi
n_cfm_conan_fgw=$2
runs=$3
FACET_DIR=/media/caduser/MyBook/trung/conan-fgw
WORMHOLE_DIR=/media/caduser/MyBook/trung/3d_molecule
EXP_NAME=$5
GPU=$4
FGW_FOLDER=fgw_pair_graph_$EXP_NAME



#####################################               RUN FACET STAGE 1                     #####################################
SECONDS=0
# Set the visible CUDA devices to the first GPU for conan_fgw_pre training stage
export CUDA_VISIBLE_DEVICES=$GPU
python conan_fgw/src/train_val.py \
        --config_path=${WORKDIR}/conan_fgw/config/$model/$task/$ds/$ds\_$n_cfm_conan_fgw_pre.yaml \
        --cuda_device=0 \
        --data_root=${WORKDIR} \
        --number_of_runs=$runs \
        --checkpoints_dir=${WORKDIR}/models \
        --logs_dir=${WORKDIR}/outputs \
        --run_name=$model\_$ds\_$n_cfm_conan_fgw_pre \
        --stage=conan_fgw_pre \
        --model_name=${model} \
        --run_id=$EXP_NAME \
        # --verbose
duration=$SECONDS
echo "FACET stage 1: $((duration / 60)) minutes and $((duration % 60)) seconds elapsed." >> $FACET_DIR/facet_$ds\_$EXP_NAME\_time_log.txt



##################################### Extract 3D feat + 2D fragment + SPD + FGW distances #####################################
SECONDS=0
python conan_fgw/src/save_fgw_distance.py \
        --config_path=${WORKDIR}/conan_fgw/config/$model/$task/$ds/$ds\_$n_cfm_conan_fgw\_bc_save_fgw.yaml \
        --cuda_device=0 \
        --data_root=${WORKDIR} \
        --stage=conan_fgw \
        --model_name=${model} \
        --fgw_save_folder=${WORKDIR}/data/$ds/$FGW_FOLDER \
        --conan_ckpt=${WORKDIR}/models/$model\_$ds\_$n_cfm_conan_fgw_pre/$EXP_NAME \
        #--data_norm_type_before_fgw node-wise \
        #--conan_ckpt=/media/caduser/MyBook_2/trung/conan-fgw/models/schnet_esol_5/2025-01-01-21:38:57
        # --verbose

duration=$SECONDS
echo "FACET data extraction: $((duration / 60)) minutes and $((duration % 60)) seconds elapsed." >> $FACET_DIR/facet_$ds\_$EXP_NAME\_time_log.txt


#####################################               RUN FACET STAGE 2                     #####################################
SECONDS=0
cd $WORMHOLE_DIR
python src/train.py \
--dataset $ds \
--data_root $FACET_DIR/data/$ds/$FGW_FOLDER \
--log_dir runs/$ds \
--run_name $EXP_NAME \
--log_step 20 \
--save_dir checkpoints/$ds \
--num_conformers 5 \
--num_epochs 700 \
--lr 1e-4 \
--evaluate_on_test \

duration=$SECONDS
echo "FACET stage 2: $((duration / 60)) minutes and $((duration % 60)) seconds elapsed." >> $FACET_DIR/facet_$ds\_$EXP_NAME\_time_log.txt



#####################################               RUN FACET STAGE 3                     #####################################
SECONDS=0
export CUDA_VISIBLE_DEVICES=1,2,3,4
cd $FACET_DIR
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
        --run_id=$EXP_NAME \
        --conan_fgw_pre_ckpt_dir=${WORKDIR}/models/$model\_$ds\_$n_cfm_conan_fgw_pre/$EXP_NAME \
        --fgw_calculation wormhole \
        --verbose \
        --use_wormhole_adapter before \
        --wormhole_type transformer \
        --data_norm_type_before_fgw min-max \
        --wormhole_ckpt $WORMHOLE_DIR/checkpoints/$ds/$EXP_NAME/checkpoint_best.pth

duration=$SECONDS
echo "FACET stage 3: $((duration / 60)) minutes and $((duration % 60)) seconds elapsed." >> $FACET_DIR/facet_$ds\_$EXP_NAME\_time_log.txt