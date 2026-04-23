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
n_cfm_conan_fgw_pre=5
n_cfm_conan_fgw=5
runs=5

# Set the visible CUDA devices to GPUs 0, 1, 2, and 3 for using Distributed Data Parallel
export CUDA_VISIBLE_DEVICES=5
# Run the FGW (Fused Gromov-Wasserstein) training stage


################## FREESOLV ##################
ds=lipo ## lipo || esol || freesolv || bace
python conan_fgw/src/test.py \
        --config_path=${WORKDIR}/conan_fgw/config/$model/$task/$ds/$ds\_$n_cfm_conan_fgw\_bc.yaml \
        --cuda_device=0 \
        --data_root=${WORKDIR} \
        --number_of_runs=$runs \
        --checkpoints_dir=${WORKDIR}/models \
        --logs_dir=${WORKDIR}/outputs \
        --run_name=$model\_$ds\_$n_cfm_conan_fgw \
        --stage=conan_fgw \
        --model_name=${model} \
        --run_id=reproduced \
        --evaluate_ckpt_dir=${WORKDIR}/models/schnet_$ds\_$n_cfm_conan_fgw/reproduced \
        --fgw_calculation manually \
        --verbose