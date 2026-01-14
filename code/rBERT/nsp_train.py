from transformers import AutoModelForNextSentencePrediction, AutoTokenizer, AutoModelForMaskedLM
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AdamW
import argparse
import os
import wandb
from accelerate import Accelerator
import tqdm
import numpy as np
import namegenerator
import sys
sys.path.append('./code')
from rBERT.utils import nspDataset



os.environ["TOKENIZERS_PARALLELISM"] = "false"


accelerator = Accelerator()
device = accelerator.device
print("PROCESS STARTED")



def main(args):
    if(args.model_dir is None and args.ckpt is None and accelerator.is_main_process):
        args.model_dir = args.model_name + "-" + namegenerator.gen()
        if(args.dev):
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

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForNextSentencePrediction.from_pretrained(args.model_name)
    mlm_ckpt = torch.load(args.mlm_ckpt)
    model.load_state_dict(mlm_ckpt["model_state_dict"], strict=False)


   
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
    
    if(args.wandb and accelerator.is_main_process):
        key = "092d260784db89780a6b4d51d28d98584b0cd07b"
        wandb.login(key=key, relogin=True)
        wandb.init(project="rBERT-nsp-autocompletion", name=args.model_dir)
    else:
        wandb.init(project="rBERT-nsp-autocompletion", name=args.model_dir, mode="disabled")

    wandb.config.update(args)

    # setup dataloader and optimizer
    print(len(sentences))
    dataset = nspDataset(tokenizer, sentences, tkmax_length=args.tkmax_length)
    print("total size of train dataset: ", len(dataset))
    dataloader = DataLoader(dataset, batch_size=args.bs, num_workers=4)
    if args.val_data is not None:
        with open(args.val_data, "r") as f:
          data = f.read()
        dataset = data.split("\n")
        val_data = pd.DataFrame(dataset)
        val_sentences = val_data.values.flatten().tolist()
        print("Tokenizing validation sentences...")
        val_dataset = nspDataset(tokenizer, val_sentences, tkmax_length=args.tkmax_length)
        print("total size of validation dataset: ", len(val_dataset))
        val_dataloader = DataLoader(val_dataset, batch_size=args.bs)
        
    
    print("STARTING TRAINING")
    model, optimizer, dataloader, val_dataloader = accelerator.prepare(model, optimizer, dataloader, val_dataloader)




    for epoch in tqdm.tqdm(range(initial_epoch, args.num_epochs)):
            # Training phase
            model.train()
            total_train_loss = 0
            iterations = 0
            for batch in tqdm.tqdm(dataloader):
                inputs, targets = batch
                # Prepare data
                input_ids = inputs['input_ids'].squeeze(1)
                attention_mask = inputs['attention_mask'].squeeze(1)
                labels = targets
                # print(input_ids)
                # print(labels)
                token_type_ids = inputs['token_type_ids'].squeeze(1)
                optimizer.zero_grad()
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids, labels=labels)
                # print(outputs)
                loss = outputs.loss
                accelerator.backward(loss)
                optimizer.step()
                
                if iterations%100 == 0:
                    # Decode and print input text
                    demo_sentences = ["hey, this is just a check, no need to worry about it okay ?"]
                    demo_dataLoader = nspDataset(tokenizer, demo_sentences, tkmax_length=args.tkmax_length)
                    demo_batch = next(iter(demo_dataLoader))
                    input_encoding = demo_batch[0]
                    input_ids = input_encoding['input_ids'].to(device)
                    attention_mask = input_encoding['attention_mask'].to(device)
                    token_type_ids = input_encoding['token_type_ids'].to(device)

                    with torch.no_grad():
                        if hasattr(model, "module"):
                            model_ = model.module
                        else:
                            model_ = model
                        gen = model_(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids, return_dict=True)
                    
                    #get the nsp prediction
                    logits = gen.logits
                    print(logits)
                    
                    # Generate model output and decode
                    wandb.log({
                        "training loss": loss.item(),
                        })
                
                total_train_loss += loss.item()
                if args.val_data is not None and (iterations+1)%args.eval_every == 0:
                    # Validation phase
                    model.eval()
                    total_val_loss = 0
                    print("STARTING VALIDATION")
                    with torch.no_grad():
                        for batch in tqdm.tqdm(val_dataloader):
                            inputs, targets = batch
                            # Prepare data
                            input_ids = inputs['input_ids'].squeeze(1)
                            attention_mask = inputs['attention_mask'].squeeze(1)
                            labels = targets
                            # print(input_ids)
                            # print(labels)
                            token_type_ids = inputs['token_type_ids'].squeeze(1)
                            optimizer.zero_grad()
                            outputs = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids, labels=labels)
                            # print(outputs)
                            loss = outputs.loss

                            total_val_loss += loss.item()

                    avg_val_loss = total_val_loss / len(val_dataloader)

                    print(f"Epoch: {epoch}, Validation Loss: {avg_val_loss}")
                    # also log perplexity
                    wandb.log({
                        "avg_val_loss": avg_val_loss,
                        "perplexity_val_set": torch.exp(torch.tensor(avg_val_loss))
                    })
                iterations = iterations + 1

            avg_train_loss = total_train_loss / len(dataloader)

            if hasattr(model, "module"):
                _model = accelerator.unwrap_model(model.module)
                # _optimizer = optimizer.module
            else:
                _model = model
                _optimizer = optimizer
            
            print(f"Epoch: {epoch}, Training Loss: {avg_train_loss}")
            wandb.log({
                "avg_train_loss": avg_train_loss
                })
            
            if(accelerator.is_main_process):                # Save model checkpoint at the end of each epoch
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': _model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': avg_train_loss,
                }
                checkpoint_path = os.path.join(args.model_dir, f'epoch_{epoch}.pth')
                torch.save(checkpoint, checkpoint_path)
                print(f"Checkpoint saved at '{checkpoint_path}'")

    
    



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_data', type=str, required=True)
    parser.add_argument('--model_dir', type=str)
    parser.add_argument('--num_epochs', type=int, default=40)
    parser.add_argument('--lr', type=float, default=5e-6)
    parser.add_argument('--val_data', type=str, default=None)
    parser.add_argument('--bs',  type=int, default=4)
    parser.add_argument('--ckpt', type=str, default=None)
    parser.add_argument('--eval_every', type=int, default=7500)
    parser.add_argument('--tkmax_length', type=int, default=256)
    parser.add_argument('--mdmax_length', type=int, default=256)
    parser.add_argument('--initial_eval', action='store_true')
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--dev', action='store_true')
    parser.add_argument('--model_name', type=str, default="bert-base-uncased")
    parser.add_argument('--mlm_ckpt', type=str, required=True)
    args = parser.parse_args()


    main(args)
    