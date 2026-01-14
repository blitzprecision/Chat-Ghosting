import os
import random

def extract_model_name(filename):
    parts = filename.split('.')
    # Find the index of the dataset name (ddc or dstc7)
    dataset_index = parts.index('ddc') if 'ddc' in parts else parts.index('dstc7')
    # Return everything after the dataset name
    return '.'.join(parts[dataset_index + 1:])

def process_files(split, dataset):
    output_filename = f"{split}.{dataset}.txt"
    input_files = [f for f in os.listdir('outputs') if f.startswith(f'out.{split}.{dataset}')]

    prefixes = set()
    data = {}

    for file in input_files:
        model_name = extract_model_name(file)
        with open(os.path.join('outputs', file), 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 3:
                    prefix, ground_truth, completion = parts[:3]
                    prefixes.add(prefix)
                    if prefix not in data:
                        data[prefix] = {'ground_truth': ground_truth, 'completions': {}}
                    data[prefix]['completions'][model_name] = completion

    selected_prefixes = random.sample(list(prefixes), min(5, len(prefixes)))

    with open(output_filename, 'w') as out_f:
        for i, prefix in enumerate(selected_prefixes, 1):
            out_f.write(f"{prefix}\t{data[prefix]['ground_truth']}:\n")
            for model, completion in data[prefix]['completions'].items():
                out_f.write(f"{model}:{completion}\n")
            out_f.write("\n")

# Main execution
splits = ['seen', 'unseen']
datasets = ['ddc', 'dstc7']

for split in splits:
    for dataset in datasets:
        process_files(split, dataset)

print("Processing complete. Check the output files.")

