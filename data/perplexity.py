# import automodel and tokenier
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import argparse, os
import numpy as np
from tqdm import tqdm
from evaluate import load
from torch import nn


class Dataset:
    def __init__(self, data):
        self.data = data

    def __getitem__(self, i):
        return self.data[i]

    def __len__(self):
        return len(self.data)





class Perplexity:
    def __init__(self, model='gpt2', device='cpu'):
        self.model = AutoModelForCausalLM.from_pretrained(model)
        self.model.to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.tokenizer.pad_token = self.tokenizer.eos_token

    def get_perplexity(self, data, ppl_lengths = [1, 2, 3, 4, 5, 10, 20]):
        """
        Calculate the perplexity of the data
        """
        data = Dataset(data)
        data_loader = torch.utils.data.DataLoader(data, batch_size=1, shuffle=False)
        ppls = [[] for i in ppl_lengths]
        m = nn.Softmax(dim=1)
        for text in tqdm(data_loader):
            inputs = self.tokenizer(text, return_tensors='pt', truncation=True)
            inputs = inputs.to(self.model.device)
            outputs = self.model(input_ids = inputs['input_ids'], attention_mask = inputs['attention_mask'], labels = inputs['input_ids'], return_dict=True)
            vocab_size = outputs.logits.size(2)
            labels = inputs['input_ids'][0, 1:]
            logits = outputs.logits.view(-1, vocab_size)[:-1]
            probs = m(logits)
            for i, length in enumerate(ppl_lengths):
                loss = 0
                for ind in range(min(len(labels), length)):
                    loss += -torch.log(probs[ind, labels[ind]])
                loss /= min(len(labels), length)
                ppls[i].append(torch.exp(loss).item())
            # print(text, torch.exp(loss).item())
        # return ppls
        for i, length in enumerate(ppl_lengths):
            ppls[i] = np.mean(ppls[i])
        return ppls







if __name__ == '__main__':
    # Parse the arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--inp", type=str, required=True)
    parser.add_argument("--out", type=str, default="data/stats")
    args = parser.parse_args()
    if(not os.path.exists(args.out)):
        os.makedirs(args.out)
    args.out += "/" + args.inp.split('/')[1] + ".ppl"
    # load seen and unseen data
    seen_path = os.path.join(args.inp, "seen/", "test_formatted.txt")
    unseen_path = os.path.join(args.inp, "unseen/", "test_formatted.txt")
    with open(seen_path, 'r') as f:
        seen_data = f.readlines()
    with open(unseen_path, 'r') as f:
        unseen_data = f.readlines()
    seen_data = list(set([''.join(i.split('\t')) for i in seen_data]))
    unseen_data = list(set([''.join(i.split('\t')) for i in unseen_data]))
    # randomly select 1000 samples from each
    # seen_data = np.random.choice(seen_data, 1000)
    # unseen_data = np.random.choice(unseen_data, 1000)
    print("Seen data length: ", len(seen_data))
    print("Unseen data length: ", len(unseen_data))
    #print(seen_data)
    #print(unseen_data)
    model = Perplexity(device = 'cuda')
    print("Calculating perplexity for seen and unseen data")
    ppl_lengths = [1, 2, 3, 4, 5, 6, 7,8, 9, 10]
    print("seen")
    seen_perplexity = model.get_perplexity(seen_data, ppl_lengths)
    print("unseen")
    unseen_perplexity = model.get_perplexity(unseen_data, ppl_lengths)
    with open(args.out, 'w') as f:
        f.write("length;seenppl;unseenppl\n")
        for i, length in enumerate(ppl_lengths):
            f.write("{};{};{}\n".format(length, seen_perplexity[i], unseen_perplexity[i]))