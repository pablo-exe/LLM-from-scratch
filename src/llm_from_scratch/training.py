from pathlib import Path

from transformers import AutoTokenizer
import torch

from .data import create_dataloader, textToTokens, tokensToText
from .model import GPTModel
from .utils import calc_loss_loader, calc_loss_batch, generate_text_simple

def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(
        train_loader, model, device, num_batches=eval_iter
        )
        val_loss = calc_loss_loader(
        val_loader, model, device, num_batches=eval_iter
        )
        model.train()
    return train_loss, val_loss

def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_embedding.weight.shape[0]
    encoded = textToTokens(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
        model=model, idx=encoded,
        max_new_tokens=50, context_size=context_size
        )
    decoded_text = tokensToText(token_ids, tokenizer)
    print(decoded_text.replace("\n", " "))
    model.train()

def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs, eval_freq, eval_iter, start_context, tokenizer):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1
    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                f"Train loss {train_loss:.3f}, "
                f"Val loss {val_loss:.3f}"
                )
        generate_and_print_sample(
            model, tokenizer, device, start_context
        )
    return train_losses, val_losses, track_tokens_seen


if __name__ == "__main__":
    data_path = Path(__file__).resolve().parents[2] / "notebooks" / "the-verdict.txt"
    with open(data_path, 'r', encoding='UTF-8') as file:
        text = file.read()

    tokenizer = AutoTokenizer.from_pretrained('gpt2')

    train_txt = text[:int(0.9 * len(text))]
    val_txt = text[int(0.9 * len(text)):]

    torch.manual_seed(123)
    train = create_dataloader(train_txt, 4, 128, 128)
    val = create_dataloader(val_txt, 4, 128, 128)

    model = GPTModel(768, 12, 12, 50257, 0.1, 128)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0004, weight_decay=0.1
        )
    num_epochs = 10
    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train, val, optimizer, device,
        num_epochs=num_epochs, eval_freq=5, eval_iter=5,
        start_context="Every effort moves you", tokenizer=tokenizer
        )
