from sharegpt import *
from get_oasst import *

import pickle as pkl

from tqdm import tqdm

def process(inp):
    out = []
    for utt in inp:
        tmp = utt
        tmp = tmp.replace('\n', ' ') # remove newlines
        tmp = tmp.replace('\t', ' ') # remove tabs
        out.append(tmp)
    return out

def create_text_data(input_path, output_path, dataset):
    with open(input_path, "rb") as f:
        data = pkl.load(f)
        
    # for d in data[:1]:
    #     print("UTTERANCES\n", d.utterances)
    #     print("RESPONSE\n", d.response)
    #     print("DIALOG\n", d.format_dialog())
    #     print("===")
    
    # convert the data to text
    data_text = []
    cnt = 0
    for i, d in tqdm(enumerate(data)):
        if(d.utterances == []):
            print("EMPTY UTTERANCES", i, d.idx)
            cnt+=1
            continue
        utterances = d.utterances
        
        for i, u in enumerate(utterances):
            context = utterances[:i]
            roles = [u.speaker for u in context]
            context = [u.text for u in context]
            response = utterances[i]
            response_role = response.speaker
            response = response.text
            
            if dataset == "OASST" and response_role == "assistant":
                continue
            if dataset == "SGP" and response_role == "gpt":
                continue
        
            context = process(context)
            response = process([response])[0]
        
            context = ' <EOU> '.join(context)
            if not context:
                d_text = '\t' + response
            else:
                d_text = context + ' <EOU> ' + '\t' + response
            data_text.append(d_text)
    
    with open(output_path, "w") as f:
        for d in data_text:
            f.write(d + '\n')
    
    print("Number of empty utterances: ", cnt)
    print("Done!")
    
def create_text_data_nc(input_path, output_path, dataset):
    with open(input_path, "rb") as f:
        data = pkl.load(f)
        
    # for d in data[:1]:
    #     print("UTTERANCES\n", d.utterances)
    #     print("RESPONSE\n", d.response)
    #     print("DIALOG\n", d.format_dialog())
    #     print("===")
    
    # convert the data to text
    data_text = []
    cnt = 0
    for i, d in tqdm(enumerate(data)):
        if(d.utterances == []):
            print("EMPTY UTTERANCES", i, d.idx)
            cnt+=1
            continue
        utterances = d.utterances
        
        for i, u in enumerate(utterances):
            response = utterances[i]
            response_role = response.speaker
            response = response.text
            
            if dataset == "OASST" and response_role == "assistant":
                continue
            if dataset == "SGP" and response_role == "gpt":
                continue
            
            response = process([response])[0]
            d_text = response
            data_text.append(d_text)
    
    with open(output_path, "w") as f:
        for d in data_text:
            f.write(d + '\n')
    
    print("Number of empty utterances: ", cnt)
    print("Done!")

if __name__ == "__main__":
    # OASST
    # create_text_data_nc("/home/bishals/external/Chat-AutoSuggest-Project/data/cOASST/train.pkl", "/home/bishals/external/Chat-AutoSuggest-Project/data/OASST/train.txt", "OASST")
    # create_text_data_nc("/home/bishals/external/Chat-AutoSuggest-Project/data/cOASST/test.pkl", "/home/bishals/external/Chat-AutoSuggest-Project/data/OASST/test_full.txt", "OASST")
    # create_text_data("/home/bishals/external/Chat-AutoSuggest-Project/data/cOASST/train.pkl", "/home/bishals/external/Chat-AutoSuggest-Project/data/cOASST/train.txt", "OASST")
    # create_text_data("/home/bishals/external/Chat-AutoSuggest-Project/data/cOASST/test.pkl", "/home/bishals/external/Chat-AutoSuggest-Project/data/cOASST/test_full.txt", "OASST")
    
    # SGP
    create_text_data("/home/bishals/external/Chat-AutoSuggest-Project/data/cSGP/ShareGPT_V3_unfiltered_cleaned_split_no_imsorry_train.pkl", "/home/bishals/external/Chat-AutoSuggest-Project/data/cSGP/train.txt", "SGP")
    create_text_data("/home/bishals/external/Chat-AutoSuggest-Project/data/cSGP/ShareGPT_V3_unfiltered_cleaned_split_no_imsorry_test.pkl", "/home/bishals/external/Chat-AutoSuggest-Project/data/cSGP/test_full.txt", "SGP")
    create_text_data_nc("/home/bishals/external/Chat-AutoSuggest-Project/data/cSGP/ShareGPT_V3_unfiltered_cleaned_split_no_imsorry_train.pkl", "/home/bishals/external/Chat-AutoSuggest-Project/data/SGP/train.txt", "SGP")
    create_text_data_nc("/home/bishals/external/Chat-AutoSuggest-Project/data/cSGP/ShareGPT_V3_unfiltered_cleaned_split_no_imsorry_test.pkl", "/home/bishals/external/Chat-AutoSuggest-Project/data/SGP/test_full.txt", "SGP")    
    
    