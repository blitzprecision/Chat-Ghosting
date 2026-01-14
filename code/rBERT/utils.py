# Dataset class for MLM
from torch.utils.data import Dataset
import torch
from transformers import BertTokenizer
import numpy as np


class mlmDataset(Dataset):
    def __init__(self, tokenizer, sentences, tkmax_length = 256, p = 0.15):
        self.tokenizer = tokenizer
        self.sentence = [self.preprocess_text(row) for row in sentences if len(self.preprocess_text(row))>=2]
        self.tkmax_length = tkmax_length
        self.p = p

    def __len__(self):
        return len(self.sentence)
    
    def __getitem__(self, idx):
        sentence = self.sentence[idx]
        input_text = sentence
        r = np.random.randint(1, len(sentence))
        # use ₆ to capture trailing spaces
        ex_token = "₆"
        ex_token_ids = [self.tokenizer.convert_tokens_to_ids(ex_token), self.tokenizer.convert_tokens_to_ids("##" + ex_token)]
        prefix = sentence[:r] + ex_token
        suffix = ex_token + sentence[r:]
        input_encoded = self.tokenizer(prefix, suffix, max_length = self.tkmax_length, padding = 'max_length', truncation = True, return_tensors='pt')
        # first_sep_index = torch.where(input_encoded['input_ids'][0] == self.tokenizer.sep_token_id)[0][0]
        #delete adjacent tokens
        # print((input_encoded['input_ids'][0][:first_sep_index-1]).size())
        # print(torch.tensor([self.tokenizer.sep_token_id]).size())
        # print(input_encoded['input_ids'][0][first_sep_index+2:].size())
        # print(input_encoded['input_ids'][0])
        # print(torch.cat((input_encoded['input_ids'][0][:first_sep_index-1], torch.tensor([self.tokenizer.sep_token_id]), input_encoded['input_ids'][0][first_sep_index+2:]), 0).size())
        # input_encoded['input_ids'][0] = torch.cat((input_encoded['input_ids'][0][:first_sep_index-1], torch.tensor([self.tokenizer.sep_token_id]), input_encoded['input_ids'][0][first_sep_index+2:], torch.tensor([self.tokenizer.pad_token_id, self.tokenizer.pad_token_id])), 0)
        # input_encoded['attention_mask'][0] = torch.cat((input_encoded['attention_mask'][0][:first_sep_index-1], torch.tensor([1]), input_encoded['attention_mask'][0][first_sep_index+2:], torch.tensor([0, 0])), 0)
        # input_encoded['token_type_ids'][0] = torch.cat((input_encoded['token_type_ids'][0][:first_sep_index-1], torch.tensor([0]), input_encoded['token_type_ids'][0][first_sep_index+2:], torch.tensor([0, 0])), 0)
        # print(input_encoded['input_ids'][0])
        labels = input_encoded['input_ids'].clone()
        # 15% BERT masking
        # donot include special tokens in masking
        maskable_labels_mask = (labels != self.tokenizer.pad_token_id) & (labels != self.tokenizer.cls_token_id) & (labels != self.tokenizer.sep_token_id) & (labels != ex_token_ids[0]) & (labels != ex_token_ids[1])
        maskable_indices = torch.where(maskable_labels_mask)[1]
        # shuffle the indices
        shuffle_indices = maskable_indices[torch.randperm(maskable_indices.size(0))]
        masked_indices = shuffle_indices[:min(1, int(self.p * maskable_indices.size(0)))]
        mask = torch.full(size=(labels.size(1),), fill_value=False, dtype=torch.bool)
        mask[masked_indices] = True
        input_encoded['input_ids'][0][masked_indices] = self.tokenizer.mask_token_id
        labels[0][~mask] = -100
        # print(input_encoded['input_ids'][0], mask)
        # print(maskable_labels_mask)
        # print(maskable_indices)
        labels = {
            'input_ids': labels
        }
        return input_encoded, labels
    
    def preprocess_text(self, text):
        text = text.strip().lower()
        return text


class nspDataset(Dataset):
    def __init__(self, tokenizer, sentences, tkmax_length = 256, p = 0.15):
        self.tokenizer = tokenizer
        self.sentence = [self.preprocess_text(row) for row in sentences if len(self.preprocess_text(row))>=2]
        self.tkmax_length = tkmax_length
        self.p = p

    def __len__(self):
        return len(self.sentence)
    
    def __getitem__(self, idx):
        sentence = self.sentence[idx]
        r = np.random.randint(1, len(sentence))
        # use ₆ to capture trailing spaces
        ex_token = "₆"
        ex_token_ids = [self.tokenizer.convert_tokens_to_ids(ex_token), self.tokenizer.convert_tokens_to_ids("##" + ex_token)]
        prefix = sentence[:r] + ex_token
        suffix = ex_token + sentence[r:]
        input_encoded = self.tokenizer(prefix, suffix, max_length = self.tkmax_length, padding = 'max_length', truncation = True, return_tensors='pt')
        labels = torch.tensor([0])

        nidx = np.random.randint(0, len(self.sentence))
        r_ = np.random.randint(1, len(self.sentence[nidx]))
        while(nidx == idx and r == r_):
            nidx = np.random.randint(0, len(self.sentence))
            r_ = np.random.randint(1, len(self.sentence[nidx]))
        sentence_ = self.sentence[nidx]
        # use ₆ to capture trailing spaces
        prefix_ = sentence_[:r_] + ex_token
        suffix_ = ex_token + sentence_[r_:]
        if(np.random.rand() > 0.5):
            input_encoded = self.tokenizer(prefix, suffix_, max_length = self.tkmax_length, padding = 'max_length', truncation = True, return_tensors='pt')
            labels = torch.tensor([1])
        return input_encoded, labels
    
    def preprocess_text(self, text):
        text = text.strip().lower()
        return text




class outfileDataset(Dataset):
    def __init__(self, tokenizer, outlines, tkmax_length = 256):
        self.tokenizer = tokenizer
        self.tkmax_length = tkmax_length
        self.outlines = outlines

    def __len__(self):
        return len(self.outlines)
    
    def __getitem__(self, idx):
        outline = self.outlines[idx].split('\t')
        prefix = outline[0]
        gen_suffix = outline[2]
        # use ₆ to capture trailing spaces
        ex_token = "₆"
        ex_token_ids = [self.tokenizer.convert_tokens_to_ids(ex_token), self.tokenizer.convert_tokens_to_ids("##" + ex_token)]
        prefix = prefix + ex_token
        suffix = ex_token + gen_suffix
        input_encoded = self.tokenizer(prefix, suffix, max_length = self.tkmax_length, padding = 'max_length', truncation = True, return_tensors='pt')
        return input_encoded
    
    def preprocess_text(self, text):
        text = text.strip().lower()
        return text



if __name__ == "__main__":
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    dataset = nspDataset(tokenizer, ["Hello, my do\tg i\ts cu\tt\te"], tkmax_length=20)
    print(dataset.__getitem__(0))

