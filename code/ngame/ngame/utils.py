import sys
import json

raw_labels_file = sys.argv[1]
output_file = sys.argv[2]

def create_prefix_map(raw_labels_file, output_file):
    prefix_map = {}
    
    with open(raw_labels_file, "r") as f:
        for label in f:
            label = label.strip()
            
            for i in range(1, len(label) + 1):
                prefix = label[:i]
                if prefix in prefix_map:
                    prefix_map[prefix].append(label)
                else:
                    prefix_map[prefix] = [label]
                    
    with open(output_file, "w") as f:
        json.dump(prefix_map, f, indent=4)
        
create_prefix_map(raw_labels_file, output_file)            