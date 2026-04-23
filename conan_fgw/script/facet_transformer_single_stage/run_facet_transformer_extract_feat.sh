##################################### Extract 3D feat + 2D fragment + SPD + FGW distances #####################################
SECONDS=0
export CUDA_VISIBLE_DEVICES=$GPU
python conan_fgw/src/save_fgw_distance.py \
        --config_path=${WORKDIR}/conan_fgw/config/$model/$task/$ds/$ds\_$n_cfm_conan_fgw\_bc_save_fgw.yaml \
        --cuda_device=0 \
        --data_root=${WORKDIR} \
        --number_of_runs=$runs \
        --stage=conan_fgw \
        --model_name=${model} \
        --fgw_save_folder=${WORKDIR}/data/$ds/$FGW_FOLDER \
        --conan_ckpt=${WORKDIR}/models/$model\_$ds\_$n_cfm_conan_fgw_pre/$EXP_NAME \
        #--data_norm_type_before_fgw node-wise \
        #--conan_ckpt=/media/caduser/MyBook_2/trung/conan-fgw/models/schnet_esol_5/2025-01-01-21:38:57
        # --verbose

duration=$SECONDS
echo "FACET data extraction: $((duration / 60)) minutes and $((duration % 60)) seconds elapsed." >> $FACET_DIR/facet_$ds\_$EXP_NAME\_time_log.txt