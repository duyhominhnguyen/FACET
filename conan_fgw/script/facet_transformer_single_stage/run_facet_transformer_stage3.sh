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
        --wormhole_ckpt $FACET_DIR/checkpoints/graph_transformer/$ds/$EXP_NAME/checkpoint_best.pth

duration=$SECONDS
echo "FACET stage 3: $((duration / 60)) minutes and $((duration % 60)) seconds elapsed." >> $FACET_DIR/facet_$ds\_$EXP_NAME\_time_log.txt