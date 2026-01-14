import json
import os
import numpy as np
import pandas as pd
import re
import csv
from collections import defaultdict

def extract_data(line, is_contextual=False):
    """Extract and process data from a JSON line"""
    line = json.loads(line)
    prefix = line['prefix']
    suffix = line['suffix']
    suggestion = line['suggestions'][0]
    
    if is_contextual:
        prefix = prefix.split(' <eou> ')[-1]
        
    # Process suggestion
    last_word = prefix.split()[-1]
    if suggestion.startswith(last_word):
        suggestion = suggestion[len(last_word):]
        
    return prefix, suffix, suggestion

def process_file_pair(contextual_path, non_contextual_path, output_dir, dataset, split):
    """Process a pair of contextual and non-contextual files"""
    # Read both files
    with open(contextual_path, 'r') as f:
        contextual_data = f.readlines()
    with open(non_contextual_path, 'r') as f:
        non_contextual_data = f.readlines()
        
    # Create mapping: (prefix, suffix) -> [non_contextual_suggestion, contextual_suggestion]
    suggestion_map = {}
    
    # First pass: add non-contextual suggestions
    for line in non_contextual_data:
        prefix, suffix, suggestion = extract_data(line, is_contextual=False)
        key = (prefix, suffix)
        suggestion_map[key] = [suggestion, None]
    
    # Second pass: add contextual suggestions
    for line in contextual_data:
        prefix, suffix, suggestion = extract_data(line, is_contextual=True)
        key = (prefix, suffix)
        if key in suggestion_map:
            suggestion_map[key][1] = suggestion
        else:
            # print(f"Warning: Found contextual entry with no non-contextual match: {prefix} | {suffix}")
            suggestion_map[key] = [None, suggestion]
            
    # remove keys with only 1 suggestion (non-contextual or contextual)
    for key in list(suggestion_map.keys()):
        for suggestion in suggestion_map[key]:
            if suggestion is None:
                del suggestion_map[key]
                break

    # Create output lines from the map
    non_ctx_lines = []
    ctx_lines = []
    
    print(f"Found {len(suggestion_map)} aligned entries for {dataset}_{split}")
    
    for (prefix, suffix), (non_ctx_sugg, ctx_sugg) in suggestion_map.items():            
        # Use non-contextual suggestion for output
        non_ctx_lines.append(f"{prefix}\t{suffix}\t{non_ctx_sugg}\t1\t1\n")
        ctx_lines.append(f"{prefix}\t{suffix}\t{ctx_sugg}\t1\t1\n")
    
    # Save aligned output
    output_file_name_non_ctx = f"out.{split}.{dataset}.phi.finetune"
    output_file_name_ctx = f"out.{split}.c{dataset}.phi.finetune"
    output_file_path_non_ctx = os.path.join(output_dir, output_file_name_non_ctx)
    output_file_path_ctx = os.path.join(output_dir, output_file_name_ctx)
    
    with open(output_file_path_non_ctx, "w") as f:
        f.writelines(non_ctx_lines)
    
    with open(output_file_path_ctx, "w") as f:
        f.writelines(ctx_lines)
    
    # Save the suggestion map for analysis if needed
    map_file_name = f"suggestion_map.{split}.{dataset}.json"
    map_file_path = os.path.join(output_dir, map_file_name)
    
    # Convert tuples to strings for JSON serialization
    serializable_map = {f"{prefix}|||{suffix}": suggestions 
                       for (prefix, suffix), suggestions in suggestion_map.items()}
    
    with open(map_file_path, 'w') as f:
        json.dump(serializable_map, f, indent=2)
        
    return len(non_ctx_lines), len(ctx_lines)

if __name__ == "__main__":
    input_dir = "./model_output_v2/"
    output_dir = "./"
    os.makedirs(output_dir, exist_ok=True)
    
    # Group files by dataset and split
    file_pairs = defaultdict(dict)
    for file in os.listdir(input_dir):
        if not file.endswith(".jsonl"):
            continue
            
        is_contextual = file.startswith('c')
        # Remove 'c' prefix if present
        base_name = file[1:] if is_contextual else file
        dataset = base_name.split("_")[0].lower()
        split = base_name.split("_")[1].split(".")[0]
        
        if is_contextual:
            file_pairs[f"{dataset}_{split}"]["contextual"] = file
        else:
            file_pairs[f"{dataset}_{split}"]["non_contextual"] = file
    
    # Process each pair of files
    for key, pair in file_pairs.items():
        dataset, split = key.split("_")
        if "contextual" not in pair or "non_contextual" not in pair:
            print(f"Warning: Missing paired file for {key}")
            continue
            
        contextual_path = os.path.join(input_dir, pair["contextual"])
        non_contextual_path = os.path.join(input_dir, pair["non_contextual"])
        
        processed_count_non_ctx, processed_count_ctx = process_file_pair(
            contextual_path,
            non_contextual_path,
            output_dir,
            dataset,
            split
        )
        
        print(f"Processed {processed_count_non_ctx}, {processed_count_ctx} aligned entries for {dataset}_{split}")