declare -a arr=("esol" "freesolv" "bace" "lipo")
n_cfm=5
for i in "${arr[@]}"
do
   echo "================================ Training ConAN on dataset $i ================================" >> facet_all_time_log.txt
   bash conan_fgw/script/run_facet_transformer_all.sh $i $n_cfm
done