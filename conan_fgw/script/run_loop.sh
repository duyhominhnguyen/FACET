declare -a arr=("lipo" "freesolv" "bace")

for i in "${arr[@]}"
do
   echo "================================ Training ConAN on dataset $i ================================"
   bash conan_fgw/script/run.sh $i
   # or do whatever with individual element of the array
done