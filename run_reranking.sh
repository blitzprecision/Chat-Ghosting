#!/bin/bash

if [ "$#" -ne 8 ]; then
    echo "Usage: $0 <split> <vectorize> <preprocess_suffix> <delta> <is_cached> <do_scale> <model> <em>"
    exit 1
fi

split=$1
vectorize=$2
preprocess_suffix=$3
delta=$4
is_cached=$5
do_scale=$6
model=$7
em=$8

type="qb"
if [ "$model" = "mpc.suffix" ] || [ "$model" = "mpc" ]; then
    type="mpc"
fi

# dataset=$8

# alpha_list=(0.33 1.0 0.0 0.0 0.5 0.3 0.1)
# beta_list=(0.34 0.0 1.0 0.0 0.3 0.5 0.8)
# gamma_list=(0.33 0.0 0.0 1.0 0.2 0.2 0.1)
alpha_list=(0.5)
beta_list=(0.3)
gamma_list=(0.2)

# python code/mpc/mpc_inference.py --input_file data/cDDC_copy/unseen/test_formatted.txt --main_trie ./main.mpc --suffix_trie ./suffix.mpc --output_file ./completions.mpc --completions_file ../mpc_reranking_op/out.unseen.cddc.mpc.suffix.txt --context 1

# Conditionally run the cache_cos_sim.py script based on the is_cached argument
if [ "$is_cached" = "false" ]; then
    CUDA_VISIBLE_DEVICES=0 python code/utils/cache_cos_sim.py \
      --context_suffix_file data/cDDC_copy/${split}/test_formatted.txt \
      --completions_file ../${type}_reranking_op/out.${split}.cddc.${model}.txt \
      --eval_file ../${type}_reranking_op/temp.${split}.cddc.${model}.${em}.txt \
      --doc_file data/cDDC_copy/train.txt \
      --vectorizer_path data/cDDC_copy/vectorizer.pkl \
      --vectorize ${vectorize} \
      --pp_suffix_path data/cDDC_copy/${split}/preprocessed_suffixes_${model}.pkl \
      --preprocess_suffix ${preprocess_suffix} \
      --model ${model} \
      --embedding_method ${em}
fi

if [ "$do_scale" = "true" ]; then
  python code/utils/mpc_freq_scaler.py \
    --input ../${type}_reranking_op/temp.${split}.cddc.${model}.${em}.txt \
    --output ../${type}_reranking_op/temp.${split}.cddc.${model}.${em}.scaled.txt \
    --scale minmax \
    --model ${model}
fi

# python code/utils/reranking_parallel.py \
#   --completions_file ../mpc_reranking_op/temp.${split}.cddc.mpc.suffix.scaled.txt \
#   --eval_file ../mpc_reranking_op/out.${split}.cddc.mpc.suffix.${delta}.v2 \
#   --delta ${delta} \
#   --alpha \
#   --beta \
#   --gamma

for alpha in "${alpha_list[@]}"; do
    for beta in "${beta_list[@]}"; do
        for gamma in "${gamma_list[@]}"; do
            # Ensure that alpha + beta + gamma == 1
            total=$(echo "$alpha + $beta + $gamma" | bc)
            if (( $(echo "$total == 1" | bc -l) )); then
                echo "Running with alpha=$alpha, beta=$beta, gamma=$gamma"
                python code/utils/reranking_parallel.py \
                  --completions_file ../${type}_reranking_op/temp.${split}.cddc.${model}.${em}.scaled.txt \
                  --eval_file ../${type}_reranking_op/out.${split}.cddc.${model}.${delta}.alpha${alpha}.beta${beta}.gamma${gamma}.${em} \
                  --delta ${delta} \
                  --alpha ${alpha} \
                  --beta ${beta} \
                  --gamma ${gamma} \
                  --model ${model}
            # else
                # echo "Skipping combination: alpha=$alpha, beta=$beta, gamma=$gamma (sum != 1)"
            fi
        done
    done
done
