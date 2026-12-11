"""Standalone GPT-style character model inference. No train.py import."""
import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

# A space is the last character (48 symbols in total).
LETTERS = 'abcdefghijklmnopqrstuvwxyz1234567890?!.()-+@/:, '
MODEL_FILE = Path(__file__).resolve().with_name('model.pt')


def get_device(name='auto'):
    if name != 'auto':
        return torch.device(name)
    return torch.device('mps' if torch.backends.mps.is_available()
                        else 'cuda' if torch.cuda.is_available() else 'cpu')


DEVICE = get_device()


# Change these defaults to customize generation.
TEMPERATURE = 0.8
NEW_CHARS = 200
TOP_K = 0  # 0 means no top-k filtering.


def encode(text, letters=LETTERS):
    lookup = {c: i for i, c in enumerate(letters)}
    return [lookup.get(c, lookup[' ']) for c in text.lower()]


def decode(tokens, letters=LETTERS):
    return ''.join(letters[t] for t in tokens)


class Attention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.head_size = width // heads
        self.dropout = dropout
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = [z.reshape(b, t, self.heads, self.head_size)
                   .transpose(1, 2) for z in (q, k, v)]
        x = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0
        )
        x = x.transpose(1, 2).contiguous().reshape(b, t, c)
        return self.out_dropout(self.projection(x))


class Block(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.attention = Attention(width, heads, dropout)
        self.ff = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(),
            nn.Linear(4 * width, width), nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.ff(self.norm2(x))


class Transformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        width = config['width']
        heads = config['heads']
        depth = config['layers']
        dropout = config['dropout']
        self.context = config['context']
        vocab = len(config['letters'])
        if min(width, heads, depth, self.context) <= 0 or width % heads:
            raise ValueError('Positive dimensions required; width must divide evenly into heads.')
        self.tokens = nn.Embedding(vocab, width)
        self.positions = nn.Embedding(self.context, width)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(width, heads, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab, bias=False)
        self.apply(self.init_weights)
        # GPT-style smaller initialization on residual projections.
        for block in self.blocks:
            for projection in (block.attention.projection, block.ff[2]):
                nn.init.normal_(projection.weight, std=0.02 / math.sqrt(2 * depth))

    @staticmethod
    def init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, tokens):
        t = tokens.size(1)
        if not 0 < t <= self.context:
            raise ValueError('Input must fit the context window.')
        positions = torch.arange(t, device=tokens.device)
        x = self.dropout(self.tokens(tokens) + self.positions(positions))
        for block in self.blocks:
            x = block(x)
        return self.output(self.norm(x))


def load_model(path=MODEL_FILE, device=DEVICE):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f'No model found at {path}. Train a model first.')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = Transformer(checkpoint['config'])
    model.load_state_dict(checkpoint['model'])
    del checkpoint
    return model.to(device).eval()


@torch.inference_mode()
def run(model, text, amount=NEW_CHARS, temperature=TEMPERATURE, top_k=TOP_K):
    """Return just the generated continuation, not the original prompt."""
    if amount < 0 or temperature < 0 or top_k < 0:
        raise ValueError('Amount, temperature and top_k must be nonnegative.')
    model.eval()
    letters = model.config['letters']
    device = next(model.parameters()).device
    ids = encode(text, letters)[-model.context:] or encode(' ', letters)
    tokens = torch.tensor([ids], dtype=torch.long, device=device)
    generated = []
    for _ in range(amount):
        logits = model(tokens)[:, -1, :]
        if temperature == 0:
            next_token = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k:
                k = min(top_k, logits.size(-1))
                cutoff = torch.topk(logits, k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < cutoff, float('-inf'))
            next_token = torch.multinomial(F.softmax(logits, dim=-1), 1)
        generated.append(next_token)
        tokens = torch.cat((tokens, next_token), dim=1)[:, -model.context:]
    return decode(torch.cat(generated, dim=1)[0].tolist(), letters) if generated else ''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=MODEL_FILE)
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    parser.add_argument('--temperature', type=float, default=TEMPERATURE)
    parser.add_argument('--amount', type=int, default=NEW_CHARS)
    parser.add_argument('--top-k', type=int, default=TOP_K)
    args = parser.parse_args()
    if min(args.temperature, args.amount, args.top_k) < 0:
        parser.error('Generation settings must be nonnegative.')
    device = get_device(args.device)
    model = load_model(args.model, device)
    print(f'Model loaded on {device} from {args.model.resolve()}')
    print(f"Context: {model.context} | Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print('Type /exit to quit. Each prompt is independent.')
    while True:
        try:
            text = input('\nYou: ')
            if text.strip().lower() == '/exit':
                break
            print('Model:', text + run(model, text, args.amount, args.temperature, args.top_k))
        except (EOFError, KeyboardInterrupt):
            print()
            break


if __name__ == '__main__':
    main()
