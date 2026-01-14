import json
import re
import numpy as np
import os


def transform(inp, context = False, new_config=False):
    """
    inp: json object
    if suggestions:
        inp: {"prefix": "but lately i can't get anwsers to my command line questions on any ", "suggestions": "\"Suggestions\":[\"but lately I can't get answers to my command line questions on any Linux distribution\"]}", "nll": "-0.945", "gen_token_count": "25"}
    if no suggestions:
        inp: {"prefix": "h", "suggestions": "I'm sorry, the prefix \"h\" is too vague to provide a meaningful suggestion. Could you please provide more context or clarify the prefix?", "nll": "-6.525", "gen_token_count": "31"}
    y: prefix\tgt\tpred\tcost\tsubword_len\n
    """
    if("prefix" not in inp and "suggestions" not in inp):
        print("No prefix or suggestions found")
        return '\t'.join(['-']*5)+'\n'
    # print(inp)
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
    regex = r"Suggestions.:\s*\[\"([^\[\]]*?)\"[\],]"
    if("suggestions" in inp):
        best_suggestion = inp["suggestions"]
        # print(best_suggestion)
        match = re.search(regex, best_suggestion)
        if match is not None:
            best_suggestion = match.group(1)
        else:
            best_suggestion = ""
        pred = best_suggestion
        pred = pred.lower()
        if new_config:
            if context:
                prefix_ = prefix.split("<eou>")[-1]
            else:
                prefix_ = prefix
            last = prefix_[-6:]
            # print(last)
            idx = pred.find(last)
            if idx != -1:
                pred = pred[idx+len(last):]
            else:
                pred = pred[len(prefix):]
        else:
            pred = pred[len(prefix):]
        pred = pred.strip('\n')
        pred = pred.replace('\n', ' ') 
        # print(pred)
        cost = str(-float(inp["nll"]))
        subword_len = inp["gen_token_count"] 
        # print(best_suggestion)
    # print(pred)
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