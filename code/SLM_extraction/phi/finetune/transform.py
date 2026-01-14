import json
import re
import os
import numpy as np


def transform(inp, context = False):
    """
    {"prefix": "i", "suggestions": "{\"Suggestions\":[\"i am\"]}\n<user>{\"Prefix\":\"what is the best way to learn\",\"Language\":\"English\"}\n<assistant>{\"Suggestions\":[\"the best way", "nll": "-16.599", "gen_token_count": "40"}
    output: prefix\tUNK\tsuggestion\tcost\tsubword_len
    """
    if("prefix" not in inp):
        return '\t'.join(['-']*5)+'\n'
    prefix = inp["prefix"]
    # prefix = prefix.replace(" ,", ",")
    # prefix = prefix.replace(" .", ".")
    # prefix = prefix.replace(" ?", "?")
    # prefix = prefix.replace(" !", "!")
    gt = '<UNK>'
    pred = "-"
    cost = "-"
    subword_len = "-"
    if(inp['suggestions']!=[]):
        best_suggestion = inp['suggestions']
        if(prefix[-1]!=' '):
            length_of_partial_word = len(prefix.split(" ")[-1])
            pred = best_suggestion[length_of_partial_word+1:]
        else:
            pred = best_suggestion[1:]
        pred = pred.strip('\n')
        pred = pred.replace('\t', " ")
        pred = pred.replace('\n', ' ')
        cost = str(-float(inp["nll"]))
        subword_len = inp["gen_token_count"]
    return f"{prefix}\t{gt}\t{pred}\t{cost}\t{subword_len}\n"

if __name__ == "__main__":
    files = [i for i in os.listdir("./code/SLM_extraction/phi/prompt/word2/scrapes") if i.endswith(".jsonl")]
    files = ["ddc_unseen.tsv.jsonl"]
    for i in files:
        c = 0
        with open(f"./code/SLM_extraction/phi/prompt/word2/scrapes/{i}", "r") as f:
            data = [json.loads(line) for line in f]
        
        lines = []
        for item in data:
            x = transform(item, context = False)
            lines.append(x)
            if(x.split("\t")[2] != ""):
                c += 1
        #print random 5 lines
        print(np.random.choice(lines, 5))
        print(f"Processed {c/len(data)} of {i}")