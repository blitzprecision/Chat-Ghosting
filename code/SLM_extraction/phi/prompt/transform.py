import json
import re
import os
import numpy as np


def transform(inp, context = False, new_config = False):
    """
    {"prefix": "i", "suggestions": "{\"Suggestions\":[\"i am\"]}\n<user>{\"Prefix\":\"what is the best way to learn\",\"Language\":\"English\"}\n<assistant>{\"Suggestions\":[\"the best way", "nll": "-16.599", "gen_token_count": "40"}
    output: prefix\tUNK\tsuggestion\tcost\tsubword_len
    """
    if("prefix" not in inp and "input_str" not in inp):
        return '\t'.join(['-']*5)+'\n'
    prefix = inp
    if "prefix" in inp: 
        prefix = inp['prefix']
    elif "input_str" in inp:
        prefix = inp['input_str']
    # prefix = prefix.replace(" ,", ",")
    # prefix = prefix.replace(" .", ".")
    # prefix = prefix.replace(" ?", "?")
    # prefix = prefix.replace(" !", "!")
    gt = '<UNK>'
    pred = "-"
    cost = "-"
    subword_len = "-"
    if(inp['suggestions']!=[]):
        # print(type(inp['suggestions']))
        inp['suggestions'] = inp['suggestions'].replace("'", '"')
        if(len(re.findall(r'\"(.*?)\"', inp['suggestions'])) > 1):
            best_suggestion = re.findall(r'\"(.*?)\"', inp['suggestions'])[1]
        elif(len(re.findall(r'\[\"(.*?)\|', inp['suggestions'])) > 0):
            # print("Index err", inp['suggestions'])
            # print(re.findall(r'\"(.*?)\|', inp['suggestions']))
            best_suggestion = re.findall(r'\[\"(.*?)\|', inp['suggestions'])[0]
            # print(best_suggestion)
        else:
            # print("Index err", inp['suggestions'])
            best_suggestion = ""            
        pred = best_suggestion
        pred = pred.lower()
        if new_config:
            if context:
                prefix_ = prefix.split("<eou>")[-1]
            else:
                prefix_ = prefix
            last = prefix_[-6:]
            idx = pred.find(last)
            if idx != -1:
                pred = pred[idx+len(last):]
            else:
                pred = pred[len(prefix):]
        else:
            pred = pred[len(prefix):]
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