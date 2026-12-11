"""Standalone GPT-style character model trainer. No run.py import."""
import argparse
import hashlib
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


# ======================== EDIT THESE SETTINGS ========================
# Architecture defaults for NEW models. Existing checkpoints keep their
# saved architecture; use --fresh or a different --model to change it.
CONFIG = {
    'layers': 12,
    'width': 1024,
    'context': 256,
    'heads': 8,
    'dropout': 0.1,
    'letters': LETTERS,
}
DATA_FILE = Path(__file__).resolve().with_name('traindata.txt')
EPOCHS = 5           # Additional full passes over the training text.
LEARNING_RATE = 0.0003
BATCH_SIZE = 4
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0      # 0 disables gradient clipping.
SAVE_EVERY = 100     # Optimizer steps; 0 saves only at epoch/end boundaries.
LOG_EVERY = 10
SEED = 42
# ====================================================================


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


def save_model(model, optimizer, step, epochs, progress, path=MODEL_FILE):
    """Atomic replacement keeps the previous checkpoint if a save fails."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save({
        'config': model.config,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'step': step,
        'epochs': epochs,
        'progress': progress,
    }, temporary)
    temporary.replace(path)


def train(args):
    device = get_device(args.device)
    if args.epochs <= 0 or args.batch_size <= 0 or args.lr <= 0:
        raise SystemExit('Epochs, batch size and learning rate must be positive.')
    if min(args.weight_decay, args.grad_clip, args.save_every) < 0 or args.log_every <= 0:
        raise SystemExit('Invalid weight decay, gradient clipping or logging/saving interval.')
    if args.steps is not None and args.steps <= 0:
        raise SystemExit('--steps must be positive.')
    torch.manual_seed(args.seed)
    data_path, model_path = args.data, args.model
    if not data_path.is_file():
        raise SystemExit(f'Create {data_path} and put training text inside.')
    if data_path.resolve() == model_path.resolve():
        raise SystemExit('Training text and model must be different files.')
    checkpoint = None
    if model_path.exists() and not args.fresh:
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    config = dict(checkpoint['config'] if checkpoint is not None else CONFIG)
    for key in ('layers', 'width', 'context', 'heads', 'dropout'):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    if config['letters'] != LETTERS:
        raise SystemExit('Checkpoint alphabet differs from the new alphabet. Use --fresh or a new --model path.')
    if checkpoint is not None and config != checkpoint['config']:
        raise SystemExit('Architecture differs from the checkpoint. Use --fresh or a new --model path.')
    if not 0 <= config['dropout'] < 1:
        raise SystemExit('Dropout must be in [0, 1).')
    text = data_path.read_text(encoding='utf-8')
    data_hash = hashlib.sha256(text.encode('utf-8')).hexdigest()
    data = torch.tensor(encode(text, config['letters']), dtype=torch.long)
    del text
    if data.numel() < 2:
        raise SystemExit('Training text needs at least two characters.')
    model = Transformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    step = completed_epochs = 0
    progress = {}
    if checkpoint is not None:
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        step = checkpoint['step']
        completed_epochs = checkpoint.get('epochs', 0)
        progress = checkpoint.get('progress', {})
        # Explicitly apply current training settings after restoring AdamW.
        for group in optimizer.param_groups:
            group['lr'] = args.lr
            group['weight_decay'] = args.weight_decay
        del checkpoint
        print(f'Resuming: {step} steps, {completed_epochs} complete epochs.', flush=True)
    context = min(config['context'], data.numel() - 1)
    # Split into consecutive windows, then shuffle their order each epoch.
    # Every adjacent character pair is a target exactly once per full epoch.
    starts = torch.arange(0, data.numel() - 1, context)
    offsets = torch.arange(context)
    batches = math.ceil(starts.numel() / args.batch_size)
    signature = {'data_hash': data_hash, 'batch_size': args.batch_size,
                 'context': context, 'seed': args.seed}
    cursor = 0
    previous_loss = 0.0
    previous_tokens = 0
    if progress.get('signature') == signature:
        cursor = progress.get('cursor', 0)
        previous_loss = progress.get('loss', 0.0)
        previous_tokens = progress.get('tokens', 0)
    elif progress.get('cursor', 0):
        print('Data, batch size or seed changed; restarting the unfinished epoch.', flush=True)
    if cursor:
        print(f'Continuing unfinished epoch at batch {cursor + 1}/{batches}.', flush=True)
    initial_step = step
    model.train()
    print(f'Device: {device} | Parameters: {sum(p.numel() for p in model.parameters()):,}', flush=True)
    print(f'Characters: {data.numel():,} | Context: {config["context"]} | Batch size: {args.batch_size} | Batches/epoch: {batches:,}', flush=True)
    print(f'LR: {args.lr:g} | Checkpoint: {model_path.resolve()}', flush=True)
    try:
        epoch_index = 0
        while epoch_index < args.epochs or args.steps is not None:
            # --steps overrides --epochs; shuffle windows, not characters.
            generator = torch.Generator().manual_seed(args.seed + completed_epochs)
            shuffled = starts[torch.randperm(starts.numel(), generator=generator)]
            total_loss = previous_loss
            total_tokens = previous_tokens
            for batch_index, batch_starts in enumerate(shuffled[cursor * args.batch_size:].split(args.batch_size), cursor + 1):
                indices = batch_starts[:, None] + offsets
                valid = indices < data.numel() - 1
                # Ignore targets beyond the last character in the file.
                x = data[indices.clamp(max=data.numel() - 1)].to(device)
                y = data[(indices + 1).clamp(max=data.numel() - 1)].masked_fill(~valid, -100).to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, len(config['letters'])), y.reshape(-1))
                loss.backward()
                if args.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                step += 1
                count = int(valid.sum())
                value = loss.item()
                total_loss += value * count
                total_tokens += count
                if step == initial_step + 1 or step % args.log_every == 0:
                    print(f'Epoch {completed_epochs + 1} | Batch {batch_index}/{batches} | Step {step} | Loss {value:.4f}', flush=True)
                finished_epoch = batch_index == batches
                if finished_epoch:
                    completed_epochs += 1
                    epoch_index += 1
                    print(f'Epoch {completed_epochs} complete | Mean loss {total_loss / total_tokens:.4f}', flush=True)
                stop = args.steps is not None and step - initial_step >= args.steps
                if finished_epoch or stop or (args.save_every and step % args.save_every == 0):
                    progress = {'signature': signature,
                                'cursor': 0 if finished_epoch else batch_index,
                                'loss': 0.0 if finished_epoch else total_loss,
                                'tokens': 0 if finished_epoch else total_tokens}
                    save_model(model, optimizer, step, completed_epochs, progress, model_path)
                if stop:
                    print(f'Training finished at step {step}. Saved {model_path.resolve()}.', flush=True)
                    return
            cursor = 0
            previous_loss = 0.0
            previous_tokens = 0
    except KeyboardInterrupt:
        print('\nStopped. The most recent completed checkpoint is preserved (if one exists).', flush=True)
        return
    print(f'Training finished. Saved {model_path.resolve()}.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA_FILE)
    parser.add_argument('--model', type=Path, default=MODEL_FILE)
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    parser.add_argument('--epochs', type=int, default=EPOCHS, help='additional full passes over text')
    parser.add_argument('--steps', type=int, help='additional optimizer steps; overrides epochs')
    parser.add_argument('--lr', '--learning-rate', type=float, default=LEARNING_RATE)
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument('--weight-decay', type=float, default=WEIGHT_DECAY)
    parser.add_argument('--grad-clip', type=float, default=GRAD_CLIP)
    parser.add_argument('--save-every', type=int, default=SAVE_EVERY)
    parser.add_argument('--log-every', type=int, default=LOG_EVERY)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--layers', type=int)
    parser.add_argument('--width', type=int)
    parser.add_argument('--context', '--context-window', type=int)
    parser.add_argument('--heads', type=int)
    parser.add_argument('--dropout', type=float)
    parser.add_argument('--fresh', action='store_true', help='start over and replace the checkpoint on the next save')
    train(parser.parse_args())


if __name__ == '__main__':
    main()
