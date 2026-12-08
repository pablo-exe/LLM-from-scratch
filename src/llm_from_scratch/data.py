import torch
from transformers import AutoTokenizer
from torch.utils.data import DataLoader, Dataset

class GPTDataset(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        super().__init__()
        ids = tokenizer.encode(txt)
        self.X = []
        self.y = []

        for i in range(max_length, len(ids), stride):
            self.X.append(torch.tensor(ids[i-max_length:i]))
            self.y.append(torch.tensor(ids[i+-max_length+1:i+1]))
        
    def __getitem__(self, index):
        return self.X[index], self.y[index]
    def __len__(self):
        return len(self.X)

def create_dataloader(txt, batch_size=4, max_length=256, stride=128, shuffle=True, drop_last=True, num_workers=0):
    tokenizer = AutoTokenizer.from_pretrained('gpt2')
    dataset = GPTDataset(txt, tokenizer, max_length, stride)
    dataloader = DataLoader(dataset, batch_size, shuffle=shuffle, drop_last=drop_last, num_workers=num_workers)
    return dataloader

def textToTokens(x, tokenizer):
    tokens = tokenizer.encode(x, return_tensors = 'pt')
    return tokens

def tokensToText(x, tokenizer):
    flat = x.squeeze(0)
    return tokenizer.decode(flat.tolist())
