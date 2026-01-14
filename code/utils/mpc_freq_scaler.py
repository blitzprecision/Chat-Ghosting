import argparse
import re
import numpy as np

def scale_minmax(score, mt_scores, st_scores, type):
    """Scales the frequency to the range (-1, 1) using min-max scaling."""
    if type==None:
        min_score = mt_scores[0]
        max_score = mt_scores[1]
    elif type=='MT':
        min_score = mt_scores[0]
        max_score = mt_scores[1]
    elif type=='ST':
        min_score = st_scores[0]
        max_score = st_scores[1]
    return (score - min_score) / (max_score - min_score)

def scale_tanh(score):
    """Scales the frequency using the tanh function to the range (-1, 1)."""
    return  np.tanh(score)

def clip_scores(scores, lower_percentile, upper_percentile):
    """Clips scores to limit the impact of outliers."""
    lower_bound = np.percentile(scores, lower_percentile)
    upper_bound = np.percentile(scores, upper_percentile)
    return np.clip(scores, lower_bound, upper_bound)

def process_line_mpc(line, mt_scores, st_scores, scaling_method):
    """Processes a single line, scaling its scores."""
    prefix, ground_truth, completions = line.split('\t')
    
    completions = eval(completions) # convert string to list
    
    scaled_completions = []
    for completion, score_str, cosine_sim in completions:
        score = int(score_str.split(':')[1]) # extract the frequency score and convert it into int
        type = score_str.split(':')[0]
        
        if type=='MT':
            score = max(score, mt_scores[0])
            score = min(score, mt_scores[1])
        elif type=='ST':
            score = max(score, st_scores[0])
            score = min(score, st_scores[1])
        
        if scaling_method == "minmax":
            scaled_score = scale_minmax(score, mt_scores, st_scores, type)
        elif scaling_method == "tanh":
            scaled_score = scale_tanh(score)
        # Replace the original score with the scaled score
        new_completion = [completion, type+':'+f'{scaled_score}', cosine_sim]
        # if (score==432):
        #     print(score, scaled_score, completion, new_completion)
        scaled_completions.append(new_completion)
    
    # Join the scaled completions back into the format
    return f"{prefix}\t{ground_truth}\t{scaled_completions}"

def process_line_qb(line, score_range, scaling_method):
    """Processes a single line, scaling its scores."""
    prefix, ground_truth, completions = line.split('\t')
    
    completions = eval(completions)  # Convert string to list
    
    scaled_completions = []
    for completion, score, cosine_sim in completions:  # Assuming score is now a float
        score = float(score)  # Ensure score is treated as a float
        
        # Clip the score to the specified range
        score = max(score, score_range[0])
        score = min(score, score_range[1])
        
        # Apply scaling based on the scaling method
        if scaling_method == "minmax":
            scaled_score = scale_minmax(score, score_range, score_range, type=None)
        elif scaling_method == "tanh":
            scaled_score = scale_tanh(score)
        
        # Replace the original score with the scaled score
        new_completion = [completion, f'{scaled_score:.6f}', cosine_sim]  # Keep 6 decimal places for precision
        scaled_completions.append(new_completion)
    
    # Join the scaled completions back into the format
    return f"{prefix}\t{ground_truth}\t{scaled_completions}"


def find_min_max_scores_mpc(file_path, lower_percentile=5, upper_percentile=95):
    """Finds the min and max scores for 'MT' and 'ST' in the entire file separately."""
    mt_scores = []
    st_scores = []

    with open(file_path, 'r') as f:
        for line in f:
            mt_scores.extend([int(match.group(1)) for match in re.finditer(r'MT:(\d+)', line)])
            st_scores.extend([int(match.group(1)) for match in re.finditer(r'ST:(\d+)', line)])

    # Optionally clip the scores before determining min/max
    if lower_percentile > 0 or upper_percentile < 100:
        mt_scores = clip_scores(mt_scores, lower_percentile, upper_percentile)
        st_scores = clip_scores(st_scores, lower_percentile, upper_percentile)

    mt_min_score, mt_max_score = min(mt_scores), max(mt_scores)
    st_min_score, st_max_score = min(st_scores), max(st_scores)

    print(f"MT - Min: {mt_min_score}, Max: {mt_max_score}")
    print(f"ST - Min: {st_min_score}, Max: {st_max_score}")
    return (mt_min_score, mt_max_score), (st_min_score, st_max_score)

def find_min_max_scores_qb(file_path, lower_percentile=5, upper_percentile=95):
    """Finds the min and max scores in the entire file."""
    scores = []

    with open(file_path, 'r') as f:
        for line in f:
            completions = eval(line.split('\t')[2])  # Extract the completions part
            
            for completion, score, cosine_sim in completions:
                scores.append(float(score))  # Treat scores as floats
    
    # Optionally clip the scores before determining min/max
    if lower_percentile > 0 or upper_percentile < 100:
        scores = clip_scores(scores, lower_percentile, upper_percentile)

    min_score, max_score = min(scores), max(scores)

    print(f"Min: {min_score}, Max: {max_score}")
    
    return min_score, max_score

def process_file_mpc(input_file, output_file, scaling_method):
    """Processes the entire file, scaling scores and writing to the output file."""
    # Find the min and max scores for scaling
    mt_scores, st_scores = find_min_max_scores_mpc(input_file)
    
    with open(input_file, 'r') as f_in, open(output_file, 'w+') as f_out:
        for line in f_in:
            scaled_line = process_line_mpc(line, mt_scores, st_scores, scaling_method)
            f_out.write(scaled_line + '\n')
            
def process_file_qb(input_file, output_file, scaling_method):
    """Processes the entire file, scaling scores and writing to the output file."""
    # Find the min and max scores for scaling
    scores = find_min_max_scores_qb(input_file, 0, 100)
    
    with open(input_file, 'r') as f_in, open(output_file, 'w+') as f_out:
        for line in f_in:
            scaled_line = process_line_qb(line, scores, scaling_method)
            f_out.write(scaled_line + '\n')
            

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Scale frequencies in a file to the range (-1, 1).")
    parser.add_argument('--input', type=str, help="Path to the input file")
    parser.add_argument('--output', type=str, help="Path to the output file")
    parser.add_argument('--scale', type=str, choices=['minmax', 'tanh'], default='minmax', 
                        help="Scaling method to use: 'minmax' or 'tanh'")
    parser.add_argument("--model", choices=["mpc", "mpc.suffix", "qb"], default="mpc", help="Model type")
    args = parser.parse_args()

    if args.model=="qb":
        process_file_qb(args.input, args.output, args.scale)
    else:
        process_file_mpc(args.input, args.output, args.scale)