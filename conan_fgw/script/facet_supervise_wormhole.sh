########## USAGE ##########
#1. cd into $REPO_WORKDIR
#2. run: bash conan_fgw/script/facet_supervise_wormhole.sh <dataset> <num conformers> <learning rate>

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

# Define variables for the model, task, dataset, number of conformers, and number of runs
model=schnet                      
task=property_regression

ds=$1
n_cfm_conan_fgw=$2
lr=$3

if [[ "$ds" == "freesolv" ]]; then
   n_cfm_conan_fgw_pre=10
else
   n_cfm_conan_fgw_pre=5
fi

if [[ "$n_cfm_conan_fgw" == 3 ]]; then
   num_pairs_to_supervise=3
else
   num_pairs_to_supervise=5
fi

runs=5


export CUDA_VISIBLE_DEVICES=2,3,4,5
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
        --run_id=transformer_w_fragment_supervise_wormhole_$n_cfm_conan_fgw\_conf_$lr \
        --conan_fgw_pre_ckpt_dir=${WORKDIR}/models/schnet_$ds\_$n_cfm_conan_fgw_pre/stage1_2Dfrag \
        --fgw_calculation wormhole \
        --verbose \
        --wormhole_type transformer \
        --use_wormhole_adapter none \
        --train_wormhole \
        --supervise_wormhole_every_n_step 5 \
        --num_pairs_to_supervise $num_pairs_to_supervise \
        --learning_rate $lr \
        --lr_for_wormhole $lr 