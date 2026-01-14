import random
import string
import json

train_file = "/home/bishals/Chat-AutoSuggest-Project/code/ngame/data/LF-check/train.txt"
test_file = "/home/bishals/Chat-AutoSuggest-Project/code/ngame/data/LF-check/test.txt"

def remove_punctuation(text):
    # print("before: ", text)
    # Remove punctuations using string.punctuation
    translator = str.maketrans('', '', string.punctuation+'’')
    text = text.translate(translator)
    text = ' '.join(text.split())
    # print("after: ", text)
    return text

def sort_map_by_frequency(freq_map):
    sorted_map = {k: v for k, v in sorted(freq_map.items(), key=lambda x: x[1], reverse=True)}
    return sorted_map

def count_keys_with_freq_one(freq_map):
    count = 0
    for value in freq_map.values():
        if value == 1:
            count += 1
    return count

def split_sentences_from_end(input_file, suffix_freq_map, suffix_label_map):
    """
    Split sentences from the end of the input file and generate a list of prefix-suffix pairs.
    
    Args:
        input_file (str): The path to the input file.
        suffix_freq_map (dict): A dictionary mapping suffixes to their frequency.
        suffix_label_map (dict): A dictionary mapping suffixes to their labels.
    
    Returns:
        tuple: A tuple containing the list of prefix-suffix pairs, the updated suffix frequency map, and the updated suffix label map.
    """
    # list of prefix, suffix pairs
    splits = {}
    
    x = len(suffix_label_map)
    
    with open(input_file, "r") as f:
        for line in f:
            line = str.lower(line)
            line = line.strip()
            # line = remove_punctuation(line)
            words = line.split()
            
            if len(words)<=1 :
                continue
                    
            for j in range(len(words)):
                iters = min(len(words)-j, 3) + 1 # ensure taking upto 3 grams
            
                for i in range(2, iters):
                    suffix = ' '.join(words[j+4-i:j+4]) # i=6, [6:] = [f] # {from 2 to 4-1 grams}
                    prefix = ' '.join(words[:j+4-i]) # i=6, [:6] = [a,b,c,d,e]
                    
                    if(suffix=="" or suffix=="." or suffix==","):
                        continue
                    
                    if prefix not in splits:
                        splits[prefix] = set([suffix])
                    else:
                        splits[prefix].add(suffix)
                    suffix_freq_map[suffix] = suffix_freq_map[suffix] + 1 if suffix in suffix_freq_map else 1
                    if suffix_freq_map[suffix]>=1:
                        if suffix not in suffix_label_map:
                            suffix_label_map[suffix] = x
                            x = x+1
                        else:
                            suffix_label_map[suffix] = suffix_label_map[suffix]
                
    return splits, suffix_freq_map, suffix_label_map

suffix_freq_map = {}
suffix_label_map = {}
train_splits = {}
test_splits = {}

print("started_processing...")
train_splits, suffix_freq_map, suffix_label_map = split_sentences_from_end(train_file, suffix_freq_map, suffix_label_map)
test_splits, suffix_freq_map, suffix_label_map = split_sentences_from_end(test_file, suffix_freq_map, suffix_label_map)
suffix_freq_map = sort_map_by_frequency(suffix_freq_map)
print("processing_finished...")

print("Number of labels: ", len(suffix_label_map), len(suffix_freq_map))

print("Number of train_pairs: ", len(train_splits))
print("Number of test_pairs: ", len(test_splits))
print("Total_pairs", len(train_splits) + len(test_splits))

count = 0
for key, value in suffix_freq_map.items():
    print(key, value)
    count += 1
    if count == 5:
        break
    
print("frequency 1 count: ", count_keys_with_freq_one(suffix_freq_map))

def write_labels_raw_txt(suffix_label_map, suffix_freq_map, output_file):
    with open(output_file, 'w') as output_file:
        for key, value in suffix_label_map.items():
            if(suffix_freq_map[key]>=1):
                output_file.write(f"{key}\n")

def write_train_raw_txt(train_splits, output_file):
    with open(output_file, 'w') as output_file:
        for prefix, suffixes in train_splits.items():
            output_file.write(f"{prefix}\n")

def write_test_raw_txt(test_splits, output_file):
    with open(output_file, 'w') as output_file:
        for prefix, suffixes in test_splits.items():
            output_file.write(f"{prefix}\n")

def write_trnXY(train_splits, suffix_label_map, suffix_freq_map, output_file):
    with open(output_file, 'w') as output_file:
        output_file.write(f"{len(train_splits)} {len(suffix_label_map)}\n")
        for prefix, suffixes in train_splits.items():
            lbl_ids = []
            for suffix in suffixes:
                if suffix not in suffix_label_map:
                    continue
                lbl_ids.append((suffix_label_map[suffix], suffix_freq_map[suffix]))
            lbl_ids = sorted(lbl_ids)
            for lbl, suffix in zip(lbl_ids, suffixes):
                if(suffix_freq_map[suffix]>=1):
                    output_file.write(f"{lbl[0]}:{lbl[1]}.0 ")
            output_file.write("\n") 

def write_tstXY(test_splits, suffix_label_map, suffix_freq_map, output_file):
    with open(output_file, 'w') as output_file:
        output_file.write(f"{len(test_splits)} {len(suffix_label_map)}\n")
        for prefix, suffixes in test_splits.items():
            lbl_ids = []
            for suffix in suffixes:
                if suffix not in suffix_label_map:
                    continue
                lbl_ids.append((suffix_label_map[suffix], suffix_freq_map[suffix]))
            lbl_ids = sorted(lbl_ids)
            for lbl, suffix in zip(lbl_ids, suffixes):
                if(suffix_freq_map[suffix]>=1):
                    output_file.write(f"{lbl[0]}:{lbl[1]}.0 ")
            output_file.write("\n") 

print("writing into files...")
write_labels_raw_txt(suffix_label_map, suffix_freq_map, './LF-check/lbl.raw.txt')
write_train_raw_txt(train_splits, './LF-check/trn.raw.txt')
write_test_raw_txt(test_splits, './LF-check/tst.raw.txt') 
write_trnXY(train_splits, suffix_label_map, suffix_freq_map, './LF-check/trn_X_Y.txt')
write_tstXY(test_splits, suffix_label_map, suffix_freq_map, './LF-check/tst_X_Y.txt')

with open ('./LF-check/label_id_map.json', 'w') as f:
    json.dump(suffix_label_map, f)
print("writing_finished...") 

print(suffix_label_map["i can"], suffix_freq_map["i can"])
          
                   