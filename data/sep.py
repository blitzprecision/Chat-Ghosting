# separate context data into seen and unseen as done for the main data

import os
import pandas as pd
import numpy as np
import argparse
from string import punctuation

if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--file', type=str, required=True)
    args.add_argument('--adapt', type=str, required=True)
    args.add_argument('--output', type=str, required=True)
    args.add_argument("--outflag", action='store_true')
    args = args.parse_args()
    adapt_set = set()
    with open(args.adapt, 'r') as f:
        for line in f:
            adapt_set.add(line.split('\t')[-2] + line.split('\t')[-1].strip('\n'))
    my_lines = []
    print(adapt_set)
    with open(args.file, 'r') as f:
        lines = f.readlines()
        for line in lines:
            x = line.split('\t')[0] + line.split('\t')[1]
            if(args.outflag):
                x = line.split('\t')[2]
            x = 'x' + x
            x = x.strip().strip(punctuation).strip()
            x = x[1:]
            print(x)
            if x in adapt_set:
                my_lines.append(line)
    if(len(my_lines) == 0):
        raise Exception("No data found")
    if(not os.path.exists(args.output)):
        os.makedirs(args.output)
    with open(args.output, 'w') as f:
        f.writelines(my_lines)