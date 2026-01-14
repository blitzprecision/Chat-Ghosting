import pandas as pd
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel
import argparse
import os
from accelerate import Accelerator
import tqdm
import numpy as np
import sys
import wandb
sys.path.append("./code")
from GPT2.utils import AutocompleteDataset
from transformers import AutoTokenizer


accelerator = Accelerator()

device = accelerator.device
print("PROCESS STARTED")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inp", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--ckpt", type=str)
    parser.add_argument("--bs", type=int, default=4)
    parser.add_argument("--tkmax_length", type=int, default=256)
    parser.add_argument("--mdmax_length", type=int, default=256)
    parser.add_argument("--model_name", type=str, default="Not required")
    parser.add_argument("--context", action="store_true")
    parser.add_argument("--only_gt", action="store_true")
    parser.add_argument("--max_context", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()

    print("Using device:", device)

    # load model and tokenizer
    print("Loading model and tokenizer...")

    # load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        "gpt2",
        max_length=args.tkmax_length,
        truncation_side="left",
        padding_side="left",
        padding="max_length",
    )
    model = GPT2LMHeadModel.from_pretrained("gpt2")

    if args.context:
        # add eos token EOU
        tokenizer.add_tokens(["<|EOU|>"], special_tokens=True)
        model.resize_token_embeddings(len(tokenizer))

    tokenizer.add_tokens(["<|BOT|>"])
    tokenizer.pad_token = tokenizer.eos_token
    # model.resize_token_embeddings(len(tokenizer))

    if args.ckpt is not None:
        ckpt = torch.load(args.ckpt)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        print("Checkpoint loaded - ", args.ckpt)
    else:
        print("No checkpoint loaded, using vanilla pretrained GPT2 model")
    model.eval()

    # load data
    print("Loading data...")
    with open(args.inp, "r") as f:
        data = f.read()
    dataset = data.split("\n")[:-1]
    train_data = pd.DataFrame(dataset)
    sentences = train_data.values.flatten().tolist()
    print("Preparing data...")
    dataset = AutocompleteDataset(
        tokenizer,
        sentences,
        tkmax_length=args.tkmax_length,
        infer=True,
        context=args.context,
        max_context=args.max_context,
    )
    assert (args.start is None and args.end is None) or (
        args.start is not None and args.end is not None
    ), "Both start and end should be provided or none"

    if args.start is not None and args.end is not None:
        dataset.sentence = dataset.sentence[args.start:args.end]
    data_loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.bs, shuffle=False
    )
    print("Data prepared")

    if args.wandb:
        key = "092d260784db89780a6b4d51d28d98584b0cd07b"
        wandb.login(key=key, relogin=True)
        wandb.init(project="GPT2-inference", name=args.out)
    else:
        wandb.init(project="GPT2-infernce", name=args.out, mode="disabled")

    model, data_loader = accelerator.prepare(model, data_loader)

    print("Inferencing...")
    if args.resume:
        if not os.path.exists(args.out):
            with open(args.out, "w") as f:
                f.write("")
        lines = open(args.out, "r").readlines()
        if len(lines) > 0:
            if lines[-1].strip() == "":
                lines = lines[:-1]
        n_lines = len(lines)
    else:
        n_lines = 0
    wandb.log({"n_lines": n_lines})
    ctr = 0
    todo = len(data_loader)
    with open(args.out, "w" if not args.resume else "a") as f:
        for batch in tqdm.tqdm(data_loader):
            inputs, targets = batch
            if args.resume:
                if len(inputs) <= n_lines:
                    n_lines -= len(inputs)
                    continue
                inputs = inputs[n_lines:]
                targets = targets[n_lines:]
            inputs = list(inputs)
            targets = list(targets)
            # Prepare data
            encoding = tokenizer(
                inputs,
                max_length=args.tkmax_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            encoding = encoding.to(device)
            # generate outputs with attention masks
            # stop generating once '<|EOU|> token is generated
            generate_eos = tokenizer.convert_tokens_to_ids("<|endoftext|>")
            if args.context:
                generate_eos = tokenizer.convert_tokens_to_ids("<|EOU|>")
            if args.only_gt:
                inputs_as_seen_by_model = [
                    tokenizer.decode(enc, skip_special_tokens=True)
                    for enc in encoding.input_ids
                ]
                targets_can_predict_by_model = [
                    tokenizer.decode(
                        enc,
                        skip_special_tokens=True,
                    )
                    for enc in tokenizer(
                        targets,
                        max_length=args.mdmax_length,
                        padding="max_length",
                        truncation=True,
                        return_tensors="pt",
                    ).input_ids
                ]
                f.write(
                    "".join(
                        [
                            f"{input_ele}\t{target_ele}\n"
                            for input_ele, target_ele in zip(
                                inputs_as_seen_by_model, targets_can_predict_by_model
                            )
                        ]
                    )
                )
                continue
            if hasattr(model, "module"):
                generated_outputs = model.module.generate(
                    input_ids=encoding.input_ids,
                    attention_mask=encoding.attention_mask,
                    num_beams=3,
                    max_new_tokens=args.mdmax_length,
                    early_stopping=True,
                    return_dict_in_generate=True,
                    output_scores=True,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=generate_eos,
                )
            else:
                generated_outputs = model.generate(
                    input_ids=encoding.input_ids,
                    attention_mask=encoding.attention_mask,
                    num_beams=3,
                    max_new_tokens=args.mdmax_length,
                    early_stopping=True,
                    return_dict_in_generate=True,
                    output_scores=True,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=generate_eos,
                )
            # print(generated_outputs)
            # exit(0)
            gen_sequences = generated_outputs.sequences[
                :, encoding.input_ids.shape[-1] :
            ]

            # let's stack the logits generated at each step to a tensor and transform
            # logits to probs
            probs = torch.stack(generated_outputs.scores, dim=1).softmax(
                -1
            )  # -> shape [3, 15, vocab_size]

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
                ctr += 1
                prefix = inputs[i]
                gt = targets[i]
                pred = tokenizer.decode(gen_sequences[i], skip_special_tokens=True)
                confidence = str(nll[i].item())
                subword_len = str(subword_lens[i].item())
                f.write(f"{prefix}\t{gt}\t{pred}\t{confidence}\t{subword_len}\n")
                # print(([prefix, gt, pred, confidence, str(subword_len)]))
            wandb.log({"percentage_done": ctr / todo})