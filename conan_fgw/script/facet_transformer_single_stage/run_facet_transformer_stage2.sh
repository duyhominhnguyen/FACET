#####################################               RUN FACET STAGE 2                     #####################################
SECONDS=0
python conan_fgw/src/train_graph_transformer.py \
--dataset $ds \
--data_root $FACET_DIR/data/$ds/$FGW_FOLDER \
--log_dir $FACET_DIR/runs/graph_transformer/$ds \
--run_name $EXP_NAME \
--log_step 20 \
--save_dir $FACET_DIR/checkpoints/graph_transformer/$ds \
--num_conformers 5 \
--num_epochs 700 \
--lr 1e-4 \
--evaluate_on_test \

duration=$SECONDS
echo "FACET stage 2: $((duration / 60)) minutes and $((duration % 60)) seconds elapsed." >> $FACET_DIR/facet_$ds\_$EXP_NAME\_time_log.txt
