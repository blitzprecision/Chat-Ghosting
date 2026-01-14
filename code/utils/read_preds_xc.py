import json
import sys

input_file = sys.argv[1]
output_file = sys.argv[3]
gt_file = sys.argv[2]

def get_pred_suffix(suggestions, prefix):
    prefix=prefix.split('\t')[-1]
    prefix_words = prefix.split(' ')
    last_prefix_word = prefix_words[-1]
    if prefix[-1]==" ":
        last_prefix_word = " ".join(prefix_words[-2:])
    # we can take first matching suggestion as responses are ordered by probability score in non-increasing order.
    for z in suggestions:
        if z.startswith(last_prefix_word):
            return z[len(last_prefix_word):]
    return ""

with open(input_file, 'r') as file:
    data = [json.loads(line) for line in file]

ground_truths = []
with open(gt_file, 'r') as file:
    for lines in file:
        gt = lines.split('\t')[1]
        gt = gt.strip('\n')
        ground_truths.append(gt)
    
print(data[0])
print(ground_truths[:10])
with open(output_file, 'w') as file:
        for gt, dict in zip(ground_truths, data):
            prefix = dict['query'].split('\t')[-1]
            pred = get_pred_suffix(dict['responses'], dict['query'])
            file.write(f"{prefix}\t{gt}\t{pred}\t{1}\t{1}\n")
            
print('done...')
    
