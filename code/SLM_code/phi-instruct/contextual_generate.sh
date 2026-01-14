#!/bin/bash
output_dir=./model_contextual_outputs
log_dir=./gen_contextual_logs
mkdir -p ${output_dir}
mkdir -p ${log_dir}

output_dir_10_words=./model_contextual_outputs_10_words
log_dir_10_words=./gen_contextual_logs_10_words
mkdir -p ${output_dir_10_words}
mkdir -p ${log_dir_10_words}

eval_files=("cDDC_seen.tsv" "cDDC_unseen.tsv" "cDSTC7_seen.tsv" "cDSTC7_unseen.tsv")

echo "working on contextual mistral-7B"
for eval_file in ${eval_files[@]}; do
    echo "working on ${eval_file} dataset (2 words)"
    rm -f ${log_dir}/${eval_file}.log;python contextual_generator.py \
            --input_file ../data/contextual/${eval_file} \
            --batch_size 32 \
            --max_words 2 \
            --max_limit 100 \
            --output_file ${output_dir}/${eval_file}.jsonl \
            --num_workers 8 2>&1 | tee -a ${log_dir}/${eval_file}.log
            
    echo "working on ${eval_file} dataset (10 words)"
    rm -f ${log_dir_10_words}/${eval_file}.log;python contextual_generator.py \
            --input_file ../data/contextual/${eval_file} \
            --batch_size 32 \
            --max_words 10 \
            --max_limit 100 \
            --output_file ${output_dir_10_words}/${eval_file}.jsonl \
            --num_workers 8 2>&1 | tee -a ${log_dir_10_words}/${eval_file}.log
done