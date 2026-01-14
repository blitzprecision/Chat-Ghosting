import json
import re
import os
import numpy as np

def transform(inp, context=False):
    """
    input: {"Prefix": "i", "Language": "English", "Suggestions": "[\n  \"I need help with my homework\"\n]"}
    output: prefix\tUNK\tsuggestion\t1\t1
    """
    if("Prefix" not in inp):
        print("Prefix not extracted for: ", inp)
        return '\t'.join(['-']*5)+'\n'
    prefix = inp['Prefix']
    # prefix = prefix.replace(" ,", ",")
    # prefix = prefix.replace(" .", ".")
    # prefix = prefix.replace(" ?", "?")
    # prefix = prefix.replace(" !", "!")
    gt = '<UNK>'
    pred = "-"
    cost = "-"
    subword_len = "-"
    if("Suggestions" in inp):
        best_suggestion = json.loads(inp["Suggestions"])[0]
        pred = str(best_suggestion)
        pred = pred.lower()
        pred = pred[len(prefix):]
        pred = pred.strip('\n')
        pred = pred.replace('\n', ' ')
        pred = pred.replace("\t", ' ')
        cost = "1"
        subword_len = "1"
    return f"{prefix}\t{gt}\t{pred}\t{cost}\t{subword_len}\n"



if __name__ == "__main__":
    files = [i for i in os.listdir("./code/GPT4/prompt/word2/scrapes") if i.endswith(".jsonl")]
    # files = ["final_cddc_seen.jsonl"]
    for i in files:
        c = 0
        with open(f"./code/GPT4/prompt/word2/scrapes/{i}", "r") as f:
            data = [json.loads(line) for line in f]
        lines = []
        for item in data:
            x = transform(item, context = False)
            lines.append(x)
            if(x.split("\t")[2] != "-"):
                c += 1
        #print random 5 lines
        print(np.random.choice(lines, 5))
        print(f"Processed {c/len(data)} of {i}")