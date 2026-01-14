#!/bin/bash
# $1 GPU Device ID
# $2 Model Type (SiameseXML etc.)
# $3 Dataset
# $4 version
# $5 seed
# eg. ./run_main.sh 0 NGAME LF-AmazonTitles-131K 0 22

export CUDA_VISIBLE_DEVICES=$1
model_type=$2
dataset=$3
version=$4
seed=$5
config=$6

work_dir=$(cd ../../ && pwd)

current_working_dir=$(pwd)
python -W ignore ../runner.py "${model_type}" "${work_dir}" ${version} "../../ngame/configs/NGAME/${config}.json" "${seed}" --mode predict
echo "Predictions saved. Reading predictions"
# python -W ignore ../read_preds.py results/SiameseXML++/STransformer/LF-"${dataset2}"/ "${dataset2}" "${config2}"