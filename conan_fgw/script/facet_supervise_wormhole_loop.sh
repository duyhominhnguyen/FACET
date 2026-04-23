declare -a datasets=("freesolv" "bace" "lipo")
declare -a lr_set=("1e-4" "5e-4" "5e-5" "2.5e-4")
declare -a conf_set=("3" "10" "15" "20")

for num_conf in "${conf_set[@]}"
do
    for dataset in "${datasets[@]}"
    do
        for lr in "${lr_set[@]}"
        do
            bash conan_fgw/script/facet_supervise_wormhole.sh $dataset $num_conf $lr
        done
    done
done