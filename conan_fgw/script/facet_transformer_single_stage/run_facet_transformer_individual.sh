########## USAGE ##########
#1. cd into /media/caduser/MyBook/trung/conan-fgw
#2. run: bash conan_fgw/script/facet_transformer_single_stage/run_facet_transformer_individual.sh <dataset: esol || freesolv || bace || lipo> <num conformers> <num_runs> <gpu_device> <exp_name> <lr>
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
FACET_DIR=/raid/trungng/server_35/trung/conan-fgw
LR=$6
EXP_NAME=$5
GPU=$4
FGW_FOLDER=fgw_pair_graph_$EXP_NAME

#####################################               RUN FACET STAGE 1                     #####################################
#source conan_fgw/script/facet_transformer_single_stage/run_facet_transformer_stage1.sh

##################################### Extract 3D feat + 2D fragment + SPD + FGW distances #####################################
#source conan_fgw/script/facet_transformer_single_stage/run_facet_transformer_extract_feat.sh

#####################################               RUN FACET STAGE 2                     #####################################
source conan_fgw/script/facet_transformer_single_stage/run_facet_transformer_stage2.sh

#####################################               RUN FACET STAGE 3                     #####################################
#source conan_fgw/script/facet_transformer_single_stage/run_facet_transformer_stage3.sh