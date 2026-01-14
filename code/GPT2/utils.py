import torch
from torch.utils.data import Dataset
import tqdm
import numpy as np
import argparse
from transformers import AutoTokenizer

CRED = "\033[91m"
CEND = "\033[0m"


class AutocompleteDataset(Dataset):
    def __init__(
        self,
        tokenizer,
        sentences,
        infer=False,
        tkmax_length=256,
        context=False,
        suffix_loss=False,
        debug=False,
        max_context=None,
        out_truncate_no_of_words=None,
    ):
        self.tokenizer = tokenizer
        self.context = context
        self.suffix_loss = suffix_loss
        self.max_context = max_context
        self.debug = debug
        self.infer = infer
        self.tkmax_length = tkmax_length
        self.out_truncate_no_of_words = out_truncate_no_of_words
        # preprocessing
        if self.context:
            self.sentence = [
                self.preprocess_text(row)
                for row in sentences
                if len(self.preprocess_text(row.split("\t")[-1])) >= 2 or self.infer
            ]
        else:
            self.sentence = [
                self.preprocess_text(row)
                for row in sentences
                if len(self.preprocess_text(row)) >= 2 or self.infer
            ]

    def __len__(self):
        # return 1000
        return len(self.sentence)

    def out_truncate(self, text):
        words = text.split(" ")
        if self.out_truncate_no_of_words and len(words) > self.out_truncate_no_of_words:
            return " ".join(words[: self.out_truncate_no_of_words])
        return text

    def __getitem__(self, idx):
        sentence = self.sentence[idx]
        if self.infer == True:
            input_text = sentence.split("\t")[0]
            if self.max_context is not None:
                input_text = "<|EOU|>".join(
                    input_text.split("<|EOU|>")[-(self.max_context + 1) :]
                )
            target_text = sentence.split("\t")[1]
            if self.debug:
                print(CRED + input_text + CEND + target_text)
            return input_text, target_text
        r = np.random.randint(1, len(sentence))
        input_text = (
            sentence[:r]
            + "<|BOT|>"
            + self.out_truncate(sentence[r:])
            + ((lambda: "<|EOU|>" if self.context else "<|endoftext|>")())
        )
        if self.context:
            context_sentence = " ".join(sentence.split("\t")[:-1])
            if self.max_context is not None:
                context_sentence = "<|EOU|>".join(
                    context_sentence.split("<|EOU|>")[-(self.max_context + 1) :]
                )  # doing max_context+1 because we have <|EOU|> at the end
            breaking_sentence = sentence.split("\t")[-1]
            r = np.random.randint(1, len(breaking_sentence))
            input_text = (
                context_sentence
                + breaking_sentence[:r]
                + "<|BOT|>"
                + self.out_truncate(breaking_sentence[r:])
                + "<|EOU|>"
            )
        if self.debug:
            print(CRED + input_text + CEND)
        # print(input_text)
        input_encoded = self.tokenizer(
            input_text,
            max_length=self.tkmax_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        labels = input_encoded
        # get idx of <|BOT|> token
        bot_idx = torch.where(
            input_encoded["input_ids"][0] == self.tokenizer.encode("<|BOT|>")[0]
        )[0]
        if len(bot_idx) != 0:
            bot_idx = bot_idx[0]
            # remove bot token
            l_pref = bot_idx
            l_suff = len(input_encoded["input_ids"][0]) - bot_idx - 1
            input_encoded["input_ids"][0] = torch.cat(
                (
                    input_encoded["input_ids"][0][:l_pref],
                    input_encoded["input_ids"][0][-l_suff:],
                    torch.tensor([self.tokenizer.pad_token_id]),
                )
            )
            input_encoded["attention_mask"][0] = torch.cat(
                (
                    input_encoded["attention_mask"][0][:l_pref],
                    input_encoded["attention_mask"][0][-l_suff:],
                    torch.tensor([0]),
                )
            )
            labels = {
                "input_ids": input_encoded["input_ids"].clone(),
                "attention_mask": input_encoded["attention_mask"].clone(),
            }
            if self.suffix_loss:
                labels["input_ids"][0][:l_pref] = -100

        # print(input_encoded['input_ids'][0], input_encoded['attention_mask'][0], labels['input_ids'][0])
        return input_encoded, labels

    def preprocess_text(self, text):
        text = text.strip().lower()
        if self.context:
            text = text.replace("<eou>", "<|EOU|>")
            text = text.strip("<|EOU|>")
        return text


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(
        "gpt2",
        max_length=128,
        truncation_side="left",
        padding_side="right",
        padding="max_length",
    )
    tokenizer.add_tokens(["<|EOU|>"], special_tokens=True)
    tokenizer.add_tokens(["<|BOT|>"])
    tokenizer.pad_token = tokenizer.eos_token
    # sentences = [
    #     "Hi myname is sandeep<eou> hey are you listening <eou> please say you are listening <eou>\t hello hi! Sandeep"
    # ]
    sentences = [
        "Hi myname is sandeep<eou> hey are you listening <eou> please say you are listening <eou> hello hi! Sa\tndeep"
    ]
    dataset = AutocompleteDataset(
        tokenizer, sentences, debug=True, context=True, max_context=1, infer=True
    )
    for i in range(10):
        dataset.__getitem__(0)
