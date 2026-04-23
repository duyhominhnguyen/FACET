#####################################               RUN FACET STAGE 1                     #####################################
#SECONDS=0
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
        --learning_rate=$LR \
        --verbose
#duration=$SECONDS
#echo "FACET stage 1: $((duration / 60)) minutes and $((duration % 60)) seconds elapsed." >> $FACET_DIR/facet_$ds\_$EXP_NAME\_time_log.txt