import time
import pandas as pd
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel
import argparse
import os
from accelerate import Accelerator
import tqdm
import numpy as np
import sys
sys.path.append('./code')
from GPT2.utils import AutocompleteDataset
from transformers import AutoTokenizer


accelerator = Accelerator()

device = accelerator.device
print("PROCESS STARTED")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inp', type=str, required=True)
    parser.add_argument('--out', type=str, required=True)
    parser.add_argument('--ckpt', type=str)
    parser.add_argument('--tkmax_length', type=int, default=100)
    parser.add_argument('--mdmax_length', type=int, default=5)
    parser.add_argument('--sample_size', type=int, default=100)
    parser.add_argument("--context", action="store_true")
    args = parser.parse_args()

    print("Using device:", device)


    # load model and tokenizer
    print("Loading model and tokenizer...")

    # load tokenizer
    tokenizer = AutoTokenizer.from_pretrained('gpt2', max_length=args.tkmax_length, truncation_side='left', padding_side='left', padding='max_length')
    model = GPT2LMHeadModel.from_pretrained('gpt2')
    
    if(args.context):
        # add eos token EOU
        tokenizer.add_tokens(['<|EOU|>'], special_tokens=True)
        model.resize_token_embeddings(len(tokenizer))
    
    tokenizer.add_tokens(['<|BOT|>'])
    tokenizer.pad_token = tokenizer.eos_token
#    tokenizer.add_tokens(['<|BOT|>'])
    # model.resize_token_embeddings(len(tokenizer))

    if(args.ckpt is not None):
        ckpt = torch.load(args.ckpt)
        model.load_state_dict(ckpt["model_state_dict"])
        print("Checkpoint loaded - ", args.ckpt)
    else:
        print("No checkpoint loaded, using vanilla pretrained GPT2 model")
    model.eval()

    # load data
    print("Loading data...")
    with open(args.inp, "r") as f:
        data = f.read()
    dataset = data.split("\n")[:-1]
    infer_data = pd.DataFrame(dataset)
    infer_data = infer_data.sample(n=args.sample_size)
    sentences = infer_data.values.flatten().tolist()
    print("Preparing data...")
    dataset = AutocompleteDataset(tokenizer, sentences, tkmax_length=args.tkmax_length, infer=True, context = args.context)
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True)
    print("Data prepared")

    model, data_loader = accelerator.prepare(model, data_loader)

    print("Inferencing...")
    times = []
    for batch in tqdm.tqdm(data_loader):
        inputs, targets = batch
        inputs = list(inputs)
        targets = list(targets)
        # Prepare data
        encoding = tokenizer(inputs, max_length = args.tkmax_length, padding = 'max_length', truncation = True, return_tensors='pt')
        encoding = encoding.to(device)
        # generate outputs with attention masks
        # set pad token id to eos token id since we want to stop generation when eos token is generated
        start = time.time()
        generate_eos = tokenizer.convert_tokens_to_ids('<|endoftext|>')
        if(args.context):
            generate_eos = tokenizer.convert_tokens_to_ids('<|EOU|>')
        if(hasattr(model, "module")):
            generated_outputs = model.module.generate(input_ids=encoding.input_ids, attention_mask=encoding.attention_mask, num_beams=3, max_new_tokens=args.mdmax_length, early_stopping = True, return_dict_in_generate=True, output_scores=True, pad_token_id=tokenizer.eos_token_id, eos_token_id=generate_eos) 
        else:
            generated_outputs = model.generate(input_ids=encoding.input_ids, attention_mask=encoding.attention_mask, num_beams=3, max_new_tokens=args.mdmax_length, early_stopping = True, return_dict_in_generate=True, output_scores=True, pad_token_id=tokenizer.eos_token_id, eos_token_id=generate_eos)
        end = time.time()

        # print(generated_outputs)
        # exit(0)
        gen_sequences = generated_outputs.sequences[:, encoding.input_ids.shape[-1]:]

        # let's stack the logits generated at each step to a tensor and transform
        # logits to probs
        probs = torch.stack(generated_outputs.scores, dim=1).softmax(-1) # -> shape [3, 15, vocab_size]

        # now we need to collect the probability of the generated token
        # we need to add a dummy dim in the end to make gather work

        gen_probs = torch.gather(probs, 2, gen_sequences[:, :, None]).squeeze(-1)

        # get the average negative log likelihood across generated tokens for each sequence that are not pad tokens

        mask = gen_sequences != tokenizer.pad_token_id
        mask = mask.type(torch.FloatTensor).to(device)

        nll = -torch.log(gen_probs) * mask
        nll = nll.sum(1)
        subword_lens = mask.sum(1)

        for i in range(len(inputs)):
            prefix = inputs[i]
            gt = targets[i]
            pred = tokenizer.decode(gen_sequences[i], skip_special_tokens=True)
            confidence = str(nll[i].item())
            subword_len = str(subword_lens[i].item())
            times.append(end-start)
    with open(args.out, "w") as f:
        f.write(str(np.mean(times)))