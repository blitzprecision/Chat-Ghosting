# import required libraries
import pandas as pd
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel
from torch.utils.data import Dataset, DataLoader
from transformers import AdamW
import argparse
import os
import wandb
from accelerate import Accelerator
import tqdm
import numpy as np
import namegenerator
import sys
import logging
sys.path.append("./code")
from GPT2.utils import AutocompleteDataset

os.environ["TOKENIZERS_PARALLELISM"] = "false"
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

accelerator = Accelerator()
device = accelerator.device
print("PROCESS STARTED")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str, required=True)
    parser.add_argument("--model_dir", type=str)
    parser.add_argument("--num_epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--val_data", type=str, default=None)
    parser.add_argument("--bs", type=int, default=4)
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--eval_every", type=int, default=7500)
    parser.add_argument("--tkmax_length", type=int, default=256)
    parser.add_argument("--mdmax_length", type=int, default=256)
    parser.add_argument("--initial_eval", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--model_name", type=str, default="gpt2")
    parser.add_argument("--context", action="store_true")
    parser.add_argument("--suffix_loss", action="store_true")
    parser.add_argument("--max_context", type=int, default=None)
    parser.add_argument("--out_truncate_no_of_words", type=int, default=None)
    args = parser.parse_args()
    return args


def main(args):
    # come with a new interseting name every time it is none
    if args.model_dir is None and args.ckpt is None and accelerator.is_main_process:
        args.model_dir = args.model_name + "-" + namegenerator.gen()
        if args.dev:
            args.model_dir += "-dev"
        os.makedirs(args.model_dir)
        # save args to model directory along with model name
        with open(os.path.join(args.model_dir, "args.txt"), "w") as f:
            f.write(args.model_name + "\n")
            f.write(str(args))

        print("The model directory is created!")
        print("Model Directory: ", args.model_dir)

    print("Using device:", device)

    with open(args.train_data, "r") as f:
        data = f.read()
    dataset = data.split("\n")
    train_data = pd.DataFrame(dataset)
    sentences = train_data.values.flatten().tolist()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        max_length=args.tkmax_length,
        truncation_side="left",
        padding_side="right",
        padding="max_length",
    )
    model = GPT2LMHeadModel.from_pretrained(args.model_name)

    if args.context:
        # add eos token EOU
        tokenizer.add_tokens(["<|EOU|>"], special_tokens=True)
        model.resize_token_embeddings(len(tokenizer))

    tokenizer.add_tokens(["<|BOT|>"])
    tokenizer.pad_token = tokenizer.eos_token
    # model.resize_token_embeddings(len(tokenizer))

    optimizer = AdamW(model.parameters(), lr=args.lr)
    # load ckpt if any
    if args.ckpt is not None:
        ckpt = torch.load(args.ckpt)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        initial_epoch = ckpt["epoch"] + 1
        args.model_dir = os.path.dirname(args.ckpt)
        print("model loaded from checkpoint")
        print("model directory: ", args.model_dir)

    else:
        initial_epoch = 0
        print("pretrained model loaded -- no checkpoint found")

    if args.wandb and accelerator.is_main_process:
        key = "092d260784db89780a6b4d51d28d98584b0cd07b"
        wandb.login(key=key, relogin=True)
        wandb.init(project="GPT2-autocompletion", name=args.model_dir)
    else:
        wandb.init(project="GPT2-autocompletion", name=args.model_dir, mode="disabled")

    # log to wandb the model directory
    wandb.config.update(args)

    # setup dataloader and optimizer
    print(len(sentences))
    dataset = AutocompleteDataset(
        tokenizer,
        sentences,
        tkmax_length=args.tkmax_length,
        context=args.context,
        suffix_loss=args.suffix_loss,
        max_context = args.max_context,
        out_truncate_no_of_words= args.out_truncate_no_of_words
    )
    print("total size of train dataset: ", len(dataset))
    dataloader = DataLoader(dataset, batch_size=args.bs, num_workers=4)
    if args.val_data is not None:
        with open(args.val_data, "r") as f:
            data = f.read()
        dataset = data.split("\n")
        val_data = pd.DataFrame(dataset)
        val_sentences = val_data.values.flatten().tolist()
        print("Tokenizing validation sentences...")
        val_dataset = AutocompleteDataset(
            tokenizer,
            val_sentences,
            tkmax_length=args.tkmax_length,
            context=args.context,
            suffix_loss=args.suffix_loss,
            max_context = args.max_context,
            out_truncate_no_of_words= args.out_truncate_no_of_words
        )
        print("total size of validation dataset: ", len(val_dataset))
        val_dataloader = DataLoader(val_dataset, batch_size=args.bs)

    optimizer = AdamW(model.parameters(), lr=args.lr)

    print("STARTING TRAINING")
    model, optimizer, dataloader, val_dataloader = accelerator.prepare(
        model, optimizer, dataloader, val_dataloader
    )

    for epoch in tqdm.tqdm(range(initial_epoch, args.num_epochs)):
        # Training phase
        model.train()
        total_train_loss = 0
        iterations = 0
        for batch in tqdm.tqdm(dataloader):
            inputs, targets = batch
            # Prepare data
            input_ids = inputs["input_ids"].squeeze(1)
            attention_mask = inputs["attention_mask"].squeeze(1)
            labels = targets["input_ids"].squeeze(1)

            if logger.level == logging.DEBUG:
                for input_id, label, attention_mask_ in zip(
                    input_ids, labels, attention_mask
                ):
                    input_id_ = input_id.clone()
                    label_ = label.clone()
                    label_[label_ == -100] = 0
                    input_id_text = tokenizer.decode(input_id_, skip_special_tokens=False)
                    label_text = tokenizer.decode(label_, skip_special_tokens=False)
                    logger.debug(f"Input Text: {input_id_text}")
                    logger.debug(f"Label Text: {label_text}")
                    logger.debug(f"Attention Mask: {attention_mask_}")

            optimizer.zero_grad()

            outputs = model(
                input_ids=input_ids, attention_mask=attention_mask, labels=labels
            )
            loss = outputs.loss
            accelerator.backward(loss)
            optimizer.step()

            if iterations % 100 == 0:
                # Decode and print input text
                input_text_ = (
                    "This is a sample text to check if the model is working properly."
                )
                r = 13
                input_text = input_text_[:r]
                encoding = tokenizer([input_text], return_tensors="pt").to(device)
                generate_eos = tokenizer.convert_tokens_to_ids("<|endoftext|>")
                if args.context:
                    generate_eos = tokenizer.convert_tokens_to_ids("<|EOU|>")
                with torch.no_grad():
                    if hasattr(model, "module"):
                        generated_ids = model.module.generate(
                            **encoding,
                            max_new_tokens=args.mdmax_length,
                            pad_token_id=tokenizer.eos_token_id,
                            eos_token_id=generate_eos,
                        )
                    else:
                        generated_ids = model.generate(
                            **encoding,
                            max_new_tokens=args.mdmax_length,
                            pad_token_id=tokenizer.eos_token_id,
                            eos_token_id=generate_eos,
                        )
                generated_texts = tokenizer.batch_decode(generated_ids)
                print(
                    f"Input Text: {input_text}, Generated Text: {generated_texts}, Ground Truth: {input_text_}"
                )
                # Generate model output and decode

                wandb.log(
                    {
                        "training loss": loss.item(),
                    }
                )

            total_train_loss += loss.item()
            if args.val_data is not None and (iterations + 1) % args.eval_every == 0:
                # Validation phase
                model.eval()
                total_val_loss = 0
                print("STARTING VALIDATION")
                with torch.no_grad():
                    for batch in tqdm.tqdm(val_dataloader):
                        inputs, targets = batch
                        # Prepare data
                        input_ids = inputs["input_ids"].squeeze(1)
                        attention_mask = inputs["attention_mask"].squeeze(1)
                        labels = targets["input_ids"].squeeze(1)

                        outputs = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels,
                        )
                        loss = outputs.loss

                        total_val_loss += loss.item()

                avg_val_loss = total_val_loss / len(val_dataloader)

                print(f"Epoch: {epoch}, Validation Loss: {avg_val_loss}")
                # also log perplexity
                wandb.log(
                    {
                        "avg_val_loss": avg_val_loss,
                        "perplexity_val_set": torch.exp(torch.tensor(avg_val_loss)),
                    }
                )
            iterations = iterations + 1

        avg_train_loss = total_train_loss / len(dataloader)

        if hasattr(model, "module"):
            _model = accelerator.unwrap_model(model.module)
            # _optimizer = optimizer.module
        else:
            _model = model
            _optimizer = optimizer

        print(f"Epoch: {epoch}, Training Loss: {avg_train_loss}")
        wandb.log({"avg_train_loss": avg_train_loss})

        if (
            accelerator.is_main_process
        ):  # Save model checkpoint at the end of each epoch
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": _model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": avg_train_loss,
            }
            checkpoint_path = os.path.join(args.model_dir, f"epoch_{epoch}.pth")
            torch.save(checkpoint, checkpoint_path)
            print(f"Checkpoint saved at '{checkpoint_path}'")


if __name__ == "__main__":
    main(get_args())
