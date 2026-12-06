from transformers import AutoTokenizer

def textToTokens(x, tokenizer):
    tokens = tokenizer.encode(x, return_tensors = 'pt')

def tokensToText(x, tokenizer):
    flat = x.squeeze(0)
