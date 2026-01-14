import json
import argparse
import glob
import tqdm
import sys
import numpy as np
sys.path.append("code/")
from utils.misc import has_context
from SLM_extraction.mistral.prompt.transform import transform as mistralPromptTransform
from SLM_extraction.phi.prompt.transform import transform as phiPromptTransform
from SLM_extraction.phi.finetune.transform import transform as phiFinetuneTransform
# from phi_finetune.transform import phi_finetune_Transform
# from phi_prompting.transform import phi_prompting_Transform
from GPT4.prompt.transform import transform as gpt4PromptTransform

def transforming_mapping_fn(x):
    x = x.lower()
    if("phi" in x):
        if("prompt" in x):
            return phiPromptTransform
        else:
            return phiFinetuneTransform
    if("mistral" in x):
        if("prompt" in x):
            return mistralPromptTransform
        else:
            raise ValueError("Mistral finetune not implemented")
    if("gpt4" in x):
        return gpt4PromptTransform
        # if("prompt" in x):
        #     if("word2" in x):
        #         return gpt4PromptTransform
        #     if("word10" in x):
        #         return gpt4PromptTransform
    # if("phi_finetune" in x):
    #     return phi_finetune_Transform
    # if("phi_prompting" in x):
    #     return phi_prompting_Transform
    # if("GPT4" in x):
    #     return gpt4_Transform
    # if("gpt4" in x):
    #     return gpt4Transform


def predict_datafile(x):
    x = x.lower()
    y = "data/"    
    if("cddc" in x):
        y += "cDDC/"
    elif("ddc" in x):
        y += "DDC/"
    elif("cdstc" in x):
        y += "cDSTC7/"
    elif("dstc" in x):
        y += "DSTC7/"
    elif("csgp" in x):
        y += "cSGP/"
    elif("coasst" in x):
        y += "cOASST/"
    elif("sgp" in x):
        y += "SGP/"
    elif("oasst" in x):
        y += "OASST/"
    _=1
    if("unseen" in x):
        y += "unseen/"
    elif("seen" in x):
        y += "seen/"
    _=1
    y += "test_formatted.txt"
    return y










def predict_outfile(x):
    x = x.lower()
    y = "out."
    if("range" in x):
        y += "range."
    _=1
    if("unseen" in x):
        y += "unseen."
    elif("seen" in x):
        y += "seen."
    _=1
    if("cddc" in x):
        y += "cddc."
    elif("ddc" in x):
        y += "ddc."
    elif("cdstc7" in x):
        y += "cdstc7."
    elif("dstc7" in x):
        y += "dstc7."
    elif("csgp" in x):
        y += "csgp."
    elif("coasst" in x):
        y += "coasst."
    elif("sgp" in x):
        y += "sgp."
    elif("oasst" in x):
        y += "oasst."
    else:
        raise ValueError("Invalid dataset name")
    _=1
    if("mistral" in x):
        y += "mistral."
        if("prompt" in x):
            y+="prompt."
            if("word2" in x):
                y+="word2"
            if("word10" in x):
                y+="word10"
            else:
                y = y[:-1]
        else:
            y+="finetune"
    elif("gpt4" in x):
        y += "gpt4."
        if("prompt" in x):
            y+="prompt."
            if("word2" in x):
                y+="word2"
            elif("word10" in x):
                y+="word10"
            else:
                y = y[:-1]
        else:
            y = y[:-1]
    elif("phi" in x):
        y += "phi."
        if("prompt" in x):
            y+="prompt."
            if("word2" in x):
                y+="word2"
            elif("word10" in x):
                y+="word10"
            else:
                y = y[:-1]
        else:
            y+="finetune."
            if("word3" in x):
                y+="word3"
            elif("word5" in x):
                y+="word5"
            elif("word7" in x):
                y+="word7"
            elif("word10" in x):
                y+="word10"
            else:
                y = y[:-1]
    else:
        raise ValueError("Invalid model name")
    return y


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # take list of files 
    parser.add_argument('--files', type=str, nargs='+', required=True, help='List of files to be read, like --files file1 file2 file3')
    parser.add_argument('--new_config', action='store_true', help='Use new config')
    args = parser.parse_args()
    paths = []
    for file in args.files:
        paths += (glob.glob("**/"+file, recursive=True))
    args.files = paths
    # print(args.files)
    args.files = [i for i in args.files if '.json' in i]
    done = []
    not_done = []
    for file in args.files:
        outfile = predict_outfile(file)
        datafile = predict_datafile(file)
        transform = transforming_mapping_fn(file)
        print(file, "< ======= > ", outfile)
        print("Datafile: ", datafile)
        print("Authenticating data file")
        with open(datafile, 'r') as f:
            f = f.readlines()
            if(f[-1]==""):
                f = f[:-1]
        data = f
        with open(file, 'r') as f:
            f = f.readlines()
            if(f[-1]==""):
                f = f[:-1]
        inp = f
        print(len(inp))
        pred_dict = {}
        for idx, i in tqdm.tqdm(enumerate(inp), total=len(inp), desc="Reading predictions file and making Trie"):
            # print(i)
            try:
                i = json.loads(i)
            except Exception as e:
                print(e)
                print(i)
                i = {}
            x = transform(i, context = has_context(file), new_config = args.new_config).split('\t')
            pred_dict[x[0]] = '\t'.join(x)
        # print("some data: ", list(data_dict.items())[:5])
        # clear the output file
        print("number of prefixes extracted from suggestions: ", len(pred_dict))
        with open("outputs/"+outfile, 'w') as f:
            f.write("")
        print("Transforming data using", transform)
        for idx, line in tqdm.tqdm(enumerate(data)):
            prefix = line.split('\t')[0]
            if(has_context(file) and not args.new_config):
                prefix = prefix.split("<eou>")[-1]
            # prefix = prefix.replace(" ,", ",")
            # prefix = prefix.replace(" .", ".")
            # prefix = prefix.replace(" ?", "?")
            # prefix = prefix.replace(" !", "!")
            gt = line.split('\t')[1].strip('\n')
            gt = 'x' + gt
            gt = gt.strip()
            gt = gt[1:]
            predline = pred_dict.get(prefix, "-")   
            if(predline!="-"):
                outline = predline[:-1].split("\t")
                # print(outline)
                outline[1] = gt
                # print(outline)
                outrangeline = '\t'.join(outline + ['1']) + '\n'
                outline = '\t'.join(outline) + '\n'
            else:
                outline = '\t'.join([prefix, gt, '-', '-', '-'])+'\n'
                outrangeline = '\t'.join([prefix, gt, '-', '-', '-', '-']) + '\n'
            with open('outputs/'+outfile, "a") as wf:
                wf.write(outline)
        print("Output written to", outfile)
        done.append(outfile)
    print("Done: ", done)
    print("Not Done: ", not_done) 