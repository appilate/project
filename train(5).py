"""GPT-style character trainer: answer-only fine-tuning or raw pretraining."""
import argparse
import hashlib
import math
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

# ======================== EDIT THESE SETTINGS ========================
ROOT = Path(__file__).resolve().parent
MODE = 'finetune'  # 'finetune' or 'pretrain'
DATA_FILE = ROOT / 'traindata.txt'
MODEL_FILE = ROOT / 'model.pt'  # original pretrained checkpoint
FINETUNE_FILE = ROOT / 'model_finetuned.pt'  # separate, resumable output
VALIDATION_FILE = None  # automatic: traindata_val.txt or finetunedata_val.txt
VALIDATION_FRACTION = 0.05  # used only if no separate chat validation file
VALIDATE_EVERY = 500  # 0 = epoch/end only
EPOCHS = 2  # additional epochs; --steps overrides this
LEARNING_RATE = 0.000025
BATCH_SIZE = 16
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
SAVE_EVERY = 100
LOG_EVERY = 5
SEED = 42
END = '(end)'
LETTERS = 'abcdefghijklmnopqrstuvwxyz1234567890?!.()-+@/:, '
# Defaults only for new models. Existing checkpoints determine architecture.
CONFIG = {'layers': 14, 'width': 512, 'context': 256, 'heads': 16,
          'dropout': 0.1, 'letters': LETTERS}
# =====================================================================


def get_device(name='auto'):
    if name != 'auto':
        return torch.device(name)
    return torch.device('mps' if torch.backends.mps.is_available()
                        else 'cuda' if torch.cuda.is_available() else 'cpu')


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
            dropout_p=self.dropout if self.training else 0.0)
        x = x.transpose(1, 2).contiguous().reshape(b, t, c)
        return self.out_dropout(self.projection(x))


class Block(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.attention = Attention(width, heads, dropout)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                nn.Linear(4 * width, width), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.ff(self.norm2(x))


class Transformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        width, heads, depth = config['width'], config['heads'], config['layers']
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


def save_model(model, optimizer, step, epochs, progress, path=MODEL_FILE,
               mode='pretrain', source_step=0):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save({'config': model.config, 'model': model.state_dict(),
                'optimizer': optimizer.state_dict(), 'step': step,
                'epochs': epochs, 'progress': progress, 'training_mode': mode,
                'source_step': source_step}, temporary)
    temporary.replace(path)


def clean(text, letters=LETTERS):
    return ' '.join(''.join(c if c in letters else ' ' for c in text.lower()).split())


def read_chat(path, config):
    """Read complete single-turn records; never train across record boundaries."""
    records = []
    seen = set()
    bad = long = duplicate = added = 0
    with path.open(encoding='utf-8') as f:
        for line in f:
            line = clean(line, config['letters'])
            if not line:
                continue
            q, sep, a = line[6:].partition(' ai: ') if line.startswith('user: ') else ('', '', '')
            q, a = q.strip(), a.strip()
            if not sep or not q or not a or any(s in q or s in a for s in ('user:', 'ai:')) or END in q:
                bad += 1
                continue
            has_end = a.endswith(END)
            body = a[:-len(END)].rstrip() if has_end else a
            if not body or END in body:
                bad += 1
                continue
            prompt = f'user: {q} ai:'
            record = f'{prompt} {body} {END}'
            # One fewer input position than total characters (next-char targets).
            if len(record) - 1 > config['context']:
                long += 1
                continue
            if record in seen:
                duplicate += 1
                continue
            seen.add(record)
            added += not has_end
            records.append((q, record, len(prompt)))
    print(f'{path.name}: {len(records):,} chat records | malformed/raw skipped {bad:,} | '
          f'too long {long:,} | duplicate {duplicate:,} | end added {added:,}', flush=True)
    if not records:
        raise SystemExit(f'No usable chat records in {path}. Expected user: question ai: answer (end). '
                         'For ordinary text use --mode pretrain.')
    return records


class ChatData:
    def __init__(self, records, config):
        self.context = config['context']
        self.pad = config['letters'].index(' ')
        self.items = [(torch.tensor(encode(r, config['letters']), dtype=torch.uint8), start)
                      for _, r, start in records]
        self.signature = hashlib.sha256('\n'.join(r for _, r, _ in records).encode()).hexdigest()

    def __len__(self):
        return len(self.items)

    def batch(self, indices, device):
        examples = [self.items[i] for i in indices.tolist()]
        # Right padding cannot affect earlier predictions under causal attention.
        length = min(self.context, math.ceil(max(t.numel()-1 for t, _ in examples)/8)*8)
        x = torch.full((len(examples), length), self.pad, dtype=torch.long)
        y = torch.full_like(x, -100)
        for i, (t, start) in enumerate(examples):
            n = t.numel()-1
            x[i, :n] = t[:-1]
            # start is index of space immediately after ai:. Include space and (end).
            y[i, start-1:n] = t[start:]
        count = int((y != -100).sum())
        return x.to(device), y.to(device), count


class RawData:
    def __init__(self, path, config):
        text = path.read_text(encoding='utf-8')
        self.signature = hashlib.sha256(text.encode()).hexdigest()
        letters = config['letters']
        lookup = {c: i for i, c in enumerate(letters)}
        # Compact CPU storage; same lowercase/unsupported-character rule as old trainer.
        encoded = bytearray(lookup.get(c, lookup[' ']) for c in text.lower())
        self.data = torch.frombuffer(encoded, dtype=torch.uint8) if encoded else torch.empty(0, dtype=torch.uint8)
        if self.data.numel() < 2:
            raise SystemExit(f'{path} needs at least two characters.')
        self.context = min(config['context'], self.data.numel()-1)
        self.offsets = torch.arange(self.context)
        self.count = math.ceil((self.data.numel()-1)/self.context)

    def __len__(self):
        return self.count

    def batch(self, indices, device):
        pos = indices[:, None]*self.context + self.offsets
        valid = pos < self.data.numel()-1
        x = self.data[pos.clamp(max=self.data.numel()-1)].long()
        y = self.data[(pos+1).clamp(max=self.data.numel()-1)].long().masked_fill(~valid, -100)
        return x.to(device), y.to(device), int(valid.sum())


def load_data(args, config):
    if args.mode == 'pretrain':
        train = RawData(args.data, config)
        val = RawData(args.validation, config) if args.validation else None
        return train, val
    records = read_chat(args.data, config)
    val_path = args.validation
    if val_path is None:
        candidates = [args.data.with_name(args.data.stem+'_val'+args.data.suffix)]
        if args.data.name == 'traindata.txt':
            candidates.append(args.data.with_name('finetunedata_val.txt'))
        val_path = next((p for p in candidates if p.is_file() and p.stat().st_size), None)
    if val_path is not None:
        if val_path.resolve() == args.data.resolve():
            raise SystemExit('Training and validation must be separate files.')
        validation = read_chat(val_path, config)
        train_questions = {q for q, _, _ in records}
        before = len(validation)
        validation = [r for r in validation if r[0] not in train_questions]
        print(f'Validation: {val_path} | removed {before-len(validation):,} overlapping questions', flush=True)
        if not validation:
            print('No non-overlapping validation records; using an internal split instead.', flush=True)
    else:
        validation = []
    if not validation and args.validation_fraction:
        questions = sorted({q for q, _, _ in records})
        random.Random(args.seed+1).shuffle(questions)
        if len(questions) >= 2:
            n = min(len(questions)-1, max(1, round(len(questions)*args.validation_fraction)))
            held = set(questions[:n])
            validation = [r for r in records if r[0] in held]
            records = [r for r in records if r[0] not in held]
            print('Validation: internal split by whole questions.', flush=True)
    if not validation:
        print('No validation set; held-out loss will not be available.', flush=True)
    return ChatData(records, config), ChatData(validation, config) if validation else None


@torch.no_grad()
def evaluate(model, data, args, device):
    if data is None:
        return None
    was_training = model.training
    model.eval()
    total = count = 0
    try:
        for ids in torch.arange(len(data)).split(args.batch_size):
            x, y, n = data.batch(ids, device)
            logits = model(x)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction='sum')
            total += loss.item()
            count += n
    finally:
        model.train(was_training)
    return total/count


def train(args):
    if (args.epochs <= 0 or args.batch_size <= 0 or not math.isfinite(args.lr) or args.lr <= 0
            or args.log_every <= 0 or min(args.save_every, args.validate_every) < 0
            or not math.isfinite(args.weight_decay) or args.weight_decay < 0
            or not math.isfinite(args.grad_clip) or args.grad_clip < 0
            or not 0 <= args.validation_fraction < 1 or (args.steps is not None and args.steps <= 0)):
        raise SystemExit('Invalid training settings.')
    device = get_device(args.device)
    torch.manual_seed(args.seed)
    model_path = args.model or (FINETUNE_FILE if args.mode == 'finetune' else MODEL_FILE)
    if args.data.resolve() == model_path.resolve() or (args.validation and args.validation.resolve() == model_path.resolve()):
        raise SystemExit('Data and checkpoint paths must differ.')
    if args.mode == 'finetune' and model_path.resolve() == args.base_model.resolve():
        raise SystemExit('Fine-tuning output must differ from the base checkpoint to protect pretrained weights.')
    if args.fresh and args.mode == 'finetune':
        raise SystemExit('Fine-tuning always loads existing weights. Use a new --model path to start again.')
    continuing = model_path.is_file() and not args.fresh
    source = model_path if continuing else args.base_model if args.mode == 'finetune' else None
    if source is not None and not source.is_file():
        raise SystemExit(f'Missing checkpoint: {source}. Fine-tuning will not start from random weights.')
    checkpoint = torch.load(source, map_location='cpu', weights_only=True) if source is not None else None
    config = dict(checkpoint['config'] if checkpoint is not None else CONFIG)
    for key in ('layers', 'width', 'context', 'heads', 'dropout'):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    if config['letters'] != LETTERS or not 0 <= config['dropout'] < 1:
        raise SystemExit('Incompatible alphabet or dropout setting.')
    if checkpoint is not None and config != checkpoint['config']:
        raise SystemExit('Architecture differs from checkpoint. Expand separately first.')
    training, validation = load_data(args, config)
    model = Transformer(config)
    step = epochs = source_step = 0
    progress = {}
    same_phase = False
    if checkpoint is not None:
        model.load_state_dict(checkpoint['model'], strict=True)
        step = int(checkpoint.get('step', 0))
        same_phase = continuing and checkpoint.get('training_mode', 'pretrain') == args.mode
        source_step = int(checkpoint.get('source_step', 0)) if same_phase else step
        if same_phase:
            epochs = int(checkpoint.get('epochs', 0))
            progress = checkpoint.get('progress', {})
        print(f'Loaded weights from {source} | total step {step:,}', flush=True)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if same_phase and not args.reset_optimizer and checkpoint.get('optimizer') is not None:
        optimizer.load_state_dict(checkpoint['optimizer'])
        for group in optimizer.param_groups:
            group['lr'] = args.lr
            group['weight_decay'] = args.weight_decay
        print('Resuming optimizer.', flush=True)
    else:
        print('Starting fresh AdamW optimizer (model weights retained if loaded).', flush=True)
    del checkpoint
    batches = math.ceil(len(training)/args.batch_size)
    signature = {'data_hash': training.signature, 'batch_size': args.batch_size,
                 'context': training.context, 'seed': args.seed}
    if args.mode == 'finetune':
        signature.update(mode='finetune', answer_mask_version=1)
    cursor = total_loss = total_tokens = 0
    if progress.get('signature') == signature and not args.reset_optimizer:
        cursor = int(progress.get('cursor', 0))
        total_loss = float(progress.get('loss', 0.0))
        total_tokens = int(progress.get('tokens', 0))
        if not 0 <= cursor < batches:
            cursor = total_loss = total_tokens = 0
    elif progress.get('cursor', 0):
        print('Settings or data changed; restarting unfinished epoch.', flush=True)
    initial_step = step
    initial_epochs = epochs
    print(f'Mode: {args.mode} | Device: {device} | Parameters: {sum(p.numel() for p in model.parameters()):,}', flush=True)
    print(f'Config: {config}\nTrain examples/windows: {len(training):,} | Batches/epoch: {batches:,} | LR: {args.lr:g}', flush=True)
    print(f'Output: {model_path.resolve()} | Starting batch {cursor+1}/{batches}', flush=True)
    if validation is not None:
        print(f'Validation examples/windows: {len(validation):,}', flush=True)
    if args.mode == 'finetune':
        print(f'Answer-only loss: space after ai:, answer, and {END}; prompt and padding ignored.', flush=True)
    model.train()
    last_val_step = None
    try:
        if validation is not None:
            print(f'Validation | Step {step} | Loss {evaluate(model, validation, args, device):.4f}', flush=True)
            last_val_step = step
        while args.steps is not None or epochs-initial_epochs < args.epochs:
            generator = torch.Generator().manual_seed(args.seed+epochs)
            shuffled = torch.randperm(len(training), generator=generator)
            for batch_index, ids in enumerate(shuffled[cursor*args.batch_size:].split(args.batch_size), cursor+1):
                x, y, count = training.batch(ids, device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
                value = loss.item()
                if not math.isfinite(value):
                    raise RuntimeError('Non-finite loss; previous checkpoint preserved. Try a lower learning rate.')
                loss.backward()
                if args.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                step += 1
                total_loss += value*count
                total_tokens += count
                if step == initial_step+1 or step % args.log_every == 0:
                    print(f'Epoch {epochs+1} | Batch {batch_index}/{batches} | Step {step} | Loss {value:.4f}', flush=True)
                finished = batch_index == batches
                stop = args.steps is not None and step-initial_step >= args.steps
                if finished:
                    epochs += 1
                    print(f'Epoch {epochs} complete | Mean loss {total_loss/total_tokens:.4f}', flush=True)
                progress = {'signature': signature, 'cursor': 0 if finished else batch_index,
                            'loss': 0.0 if finished else total_loss, 'tokens': 0 if finished else total_tokens}
                if finished or stop or (args.save_every and step % args.save_every == 0):
                    save_model(model, optimizer, step, epochs, progress, model_path, args.mode, source_step)
                if validation is not None and last_val_step != step and (finished or stop or (args.validate_every and step % args.validate_every == 0)):
                    print(f'Validation | Step {step} | Loss {evaluate(model, validation, args, device):.4f}', flush=True)
                    last_val_step = step
                if stop:
                    print(f'Finished. Saved {model_path.resolve()}', flush=True)
                    return
            cursor = total_loss = total_tokens = 0
    except KeyboardInterrupt:
        print('\nStopped. Last completed checkpoint is preserved; unsaved steps may be repeated.', flush=True)
        return
    print(f'Finished. Saved {model_path.resolve()}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['pretrain', 'finetune'], default=MODE)
    parser.add_argument('--data', type=Path, default=DATA_FILE)
    parser.add_argument('--model', type=Path, help='output/resume checkpoint; mode-specific default')
    parser.add_argument('--base-model', type=Path, default=MODEL_FILE, help='pretrained source on first fine-tuning run')
    parser.add_argument('--validation', '--val-data', type=Path, default=VALIDATION_FILE)
    parser.add_argument('--validation-fraction', type=float, default=VALIDATION_FRACTION)
    parser.add_argument('--validate-every', type=int, default=VALIDATE_EVERY)
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--steps', type=int, help='additional steps; overrides epochs')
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
    parser.add_argument('--fresh', action='store_true', help='pretrain from random weights; replaces output on save')
    parser.add_argument('--reset-optimizer', action='store_true', help='retain weights, reset AdamW and unfinished epoch')
    train(parser.parse_args())


if __name__ == '__main__':
    main()
