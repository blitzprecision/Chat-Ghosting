import argparse
from transformers import AutoModelForNextSentencePrediction, AutoTokenizer
import torch
from torch.utils.data import Dataset
import sys
sys.path.append('./code')
from rBERT.utils import outfileDataset
import tqdm
from copy import deepcopy
from multiprocessing import Pool
import os
# from utils.misc import has_context

def has_context(x):
    '''
    input
        x: takes in the name of the out file
    output
        returns 1 if "cddc" or "cdstc7" is present in the name of the out file
        else returns 0
    '''
    x = x.lower()
    if("cddc" in x or "cdstc7" in x):
        return 1
    return 0



def main(args):
    model = AutoModelForNextSentencePrediction.from_pretrained(args.model_name)
    model.load_state_dict(torch.load(args.ckpt)["model_state_dict"])
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model.eval()
    model.to(args.device)
    with open(args.old_outfile, "r") as f:
        old_data = f.readlines()
    if(not has_context(args.old_outfile)):
        old_data = list(map(lambda x: x.replace("<|EOU|>", ""), old_data))
    dataset = outfileDataset(tokenizer, old_data)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=args.bs, shuffle=False)
    with open(args.new_outfile, "w") as f:
        ctr = 0
        for batch in tqdm.tqdm(dataloader):
            input_ids = batch["input_ids"].squeeze(1).to(args.device)
            attention_mask = batch["attention_mask"].squeeze(1).to(args.device)
            token_type_ids = batch["token_type_ids"].squeeze(1).to(args.device)
            # print(input_ids)
            # print(attention_mask)
            outputs = model(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            for prob in probs:
                old_row = old_data[ctr].strip()
                ctr += 1
                new_row = old_row.split('\t')
                new_row[3] = str(1-prob[1].item())
                new_row[4] = str(1)
                f.write("\t".join(new_row) + "\n")



def execute(args):
    if(args.multi):
        with open(args.old_outfile, "r") as f:
            data = f.readlines()
        data1 = data[:len(data)//2]
        data2 = data[len(data)//2:]
        args1 = deepcopy(args)
        args1.old_outfile = args.old_outfile + ".part1"
        with open(args1.old_outfile, "w") as f:
            f.writelines(data1)
        args1.device = "cuda:0"
        args1.new_outfile = args.new_outfile + ".part1"
        args2 = deepcopy(args)
        args2.old_outfile = args.old_outfile + ".part2"
        with open(args2.old_outfile, "w") as f:
            f.writelines(data2)
        args2.device = "cuda:1"
        args2.new_outfile = args.new_outfile + ".part2"

        with Pool(2) as p:
            p.map(main, [args1, args2])

        with open(args.new_outfile, "w") as f:
            with open(args.new_outfile + ".part1", "r") as f1:
                f.writelines(f1.readlines())
            with open(args.new_outfile + ".part2", "r") as f2:
                f.writelines(f2.readlines())
        
        os.remove(args.new_outfile + ".part1")
        os.remove(args.new_outfile + ".part2")

        os.remove(args.old_outfile + ".part1")
        os.remove(args.old_outfile + ".part2")
    else:
        args.device = "cuda"
        main(args)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument('--model_name', type=str, default="bert-base-uncased")
    parser.add_argument("--old_outfile", type=str, required=True)
    parser.add_argument("--new_outfile", type=str, required=True)
    parser.add_argument("--bs", type=int, default=8)
    parser.add_argument("--multi", action="store_true")
    args = parser.parse_args()
    execute(args)