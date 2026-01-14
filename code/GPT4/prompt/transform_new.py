import json
import os
import numpy as np
import pandas as pd
import re
import csv

def read_tsv_with_embedded_tabs(filepath):
    # First, let's peek at the file to determine the actual structure
    with open(filepath, 'r', encoding='utf-8') as f:
        header = f.readline().strip().split('\t')
        expected_columns = len(header)
    
    # Read TSV file using pandas with more flexible error handling
    df = pd.read_csv(filepath, 
                     sep='\t',
                     quoting=csv.QUOTE_MINIMAL,
                     quotechar='"',
                     on_bad_lines='warn',  # This will skip problematic lines
                     engine='python',  # Using python engine for better quote handling
                     names=header,
                     skiprows=1)  # Skip the header since we're providing names
    
    return df

def transform(row):
    """
    Transforms a row of input data into the desired format.
    Expected input row structure:
    RowNumber, Context, Prefix, Language, GPTXResult
    """
    prefix = row['Prefix'] if pd.notna(row['Prefix']) else '-'
    gt = '<UNK>'
    pred = "-"
    cost = "-"
    subword_len = "-"
    
    if pd.notna(row['GPTXResult']):
        try:
            gptx_result = row['GPTXResult']
            st_idx = gptx_result.find('[')
            ed_idx = gptx_result.find(']')
            
            if "Suggestions" in gptx_result:
                best_suggestion = gptx_result[st_idx+1:ed_idx].strip('"')
                pred = best_suggestion[len(prefix):].strip()
                pred = pred.replace('\n', ' ').replace('\t', ' ')
                cost = "1"
                subword_len = "1"
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON in row:\n{row['GPTXResult']}\nException: {e}")
    
    return {
        'row_number': row['RowNumber'],
        'line': f"{prefix}\t{gt}\t{pred}\t{cost}\t{subword_len}\n"
    }

if __name__ == "__main__":
    input_dir = "./"
    output_dir = "../out_new/"
    files = [f for f in os.listdir(input_dir) if f.endswith(".tsv")]
    
    for file in files:
        split = file.split("_")[1].split(".")[0]
        dataset = file.split("_")[0].lower()
        
        output_file_name = f"out.{split}.{dataset}.gpt4"
        output_file_path = os.path.join(output_dir, output_file_name)
        
        file_path = os.path.join(input_dir, file)
        data = read_tsv_with_embedded_tabs(file_path)
        
        transformed_data = []
        count_valid = 0
        
        for _, row in data.iterrows():
            result = transform(row)
            transformed_data.append(result)
            if result['line'].split("\t")[2] != "-":
                count_valid += 1
        
        # Sort the transformed data by row number
        transformed_data.sort(key=lambda x: int(x['row_number']))
        lines = [item['line'] for item in transformed_data]
                
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
                
        # Save the resulted lines in outfile
        with open(output_file_path, "w") as f:
            f.writelines(lines)
        
        print(np.random.choice(lines, min(5, len(lines))))
        print(f"Processed {count_valid}/{len(data)} valid entries in {file}")