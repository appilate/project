"""Automatic mixed raw-text and answer-only training for the original right-aligned run script.
Launch both scripts from the same working directory (with model.txt and data.txt).
Each launch loads saved weights only, starts a fresh AdamW optimizer, and counts
from epoch 0. No checkpoint is read or written. Saves are atomic JSON replacements.
"""
import json
import hashlib
import math
import os
import random
import time
from array import array
from pathlib import Path

import torch
from torch import nn

# ======================== YOUR SETTINGS ========================
EPOCHS = 20                 # Epochs in this session, starting at 0
STEPS_PER_EPOCH = 1000         # Random batches per epoch (not a full corpus pass)
BATCH_SIZE = 128
LEARNING_RATE = 0.000025
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0               # 0 disables gradient clipping
SAVE_EVERY = 5              # Save model.txt every N epochs, and at the end
PRINT_EVERY = 100             # 0 disables per-step progress
SAMPLE_EVERY = 1              # 0 disables generated samples
SAMPLE_PROMPT = 'user: what is a dog ai:'  # Same format as your run script
SAMPLE_LENGTH = 100
GREEDY_SAMPLE_LENGTH = 30    # Extra sample matching the run script; 0 disables
TEMPERATURE = 0.6
TOP_K = 10                    # 0 samples from all characters
VALIDATION_FRACTION = 0.05    # Held-out lines in auto/answer mode; tail in general; 0 disables
VALIDATION_BATCHES = 100
VALIDATE_EVERY = 1            # 0 disables validation
TRAINING_MODE = 'answer'       # 'auto': detect both; 'answer': chats only; 'general': all text
RAW_TRAINING_FRACTION = 0   # Share of batch for raw text in auto mode
CHAT_TRAINING_FRACTION = 1  # Share for answer-only chat in auto mode (sum to 1)
# If only one type is present, auto uses that type unless its fraction is 0.
# Fractions control sampling, NOT how much of the file gets loaded.
ANSWER_START_FRACTION = 0.60  # Extra training on first answer characters; 0 = uniform targets
ANSWER_START_CHARS = 6        # Includes the space after ai:
# The next three settings apply to raw/general text, never to chat answers.
SHORT_CONTEXT_FRACTION = 0.25
FULL_CONTEXT_FRACTION = 0.50
SHORT_CONTEXT_MAX = 32
DEVICE = 'mps'               # 'auto', 'mps', 'cpu', or 'cuda'
SEED = None                  # None = fresh random training seed each launch
VALIDATION_SEED = 43         # Fixed validation batches across launches
DATA_FILE = 'data.txt'
# ===============================================================

# Do not change these if you want compatibility with your original model.
LETTERS = 'abcdefghijklmnopqrstuvwxyz1234567890?!.()-+@/:; '
LAYERS = 6
HIDDEN = 1024
INPUT_SIZE = 12288
OUTPUT_SIZE = len(LETTERS)
CONTEXT = INPUT_SIZE // OUTPUT_SIZE
CHAR_TO_ID = {c: i for i, c in enumerate(LETTERS)}
# These are fixed to match the unchanged run script.
ALIGNMENT = 'right'
MODEL_FILE = 'model.txt'
assert OUTPUT_SIZE == 48 and INPUT_SIZE % OUTPUT_SIZE == 0


def clean(text):
    return ' '.join(''.join(c if c in CHAR_TO_ID else ' ' for c in text.lower()).split())


def get_device():
    if DEVICE != 'auto':
        return torch.device(DEVICE)
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.ModuleList([nn.Linear(INPUT_SIZE, HIDDEN)] +
                                    [nn.Linear(HIDDEN, HIDDEN) for _ in range(LAYERS - 1)])
        self.output = nn.Linear(HIDDEN, OUTPUT_SIZE)
        # Every parameter is overwritten by model.txt before training starts.

    def forward(self, x):
        for layer in self.hidden:
            x = torch.relu(layer(x))
        return self.output(x)  # raw logits for cross entropy


class Batcher:
    def __init__(self, device):
        self.device = device
        self.positions = torch.arange(CONTEXT, device=device).unsqueeze(0)
        self.offsets = self.positions * OUTPUT_SIZE

    def __call__(self, data, generator=None):
        # Validation uses a seeded CPU generator for repeatable batches.
        random_device = self.device if generator is None else torch.device('cpu')
        def randint(low, high, shape):
            return torch.randint(low, high, shape, device=random_device,
                                 generator=generator).to(self.device)

        ends = randint(1, len(data), (BATCH_SIZE,))
        lengths = randint(1, CONTEXT + 1, (BATCH_SIZE,))
        n_full = int(BATCH_SIZE * FULL_CONTEXT_FRACTION)
        n_short = int(BATCH_SIZE * SHORT_CONTEXT_FRACTION)
        lengths[:n_full] = CONTEXT
        if n_short:
            lengths[n_full:n_full+n_short] = randint(
                1, min(SHORT_CONTEXT_MAX, CONTEXT) + 1, (n_short,))
        lengths = torch.minimum(lengths, ends)

        indices = ends[:, None] - CONTEXT + self.positions
        valid = self.positions >= CONTEXT - lengths[:, None]

        chars = data[indices.clamp(0, len(data) - 1)].long()
        # A single scatter directly into the flat input; no Python char loops
        # or extra dense one-hot tensor/mask multiplication.
        x = torch.zeros(BATCH_SIZE, INPUT_SIZE, device=self.device)
        x.scatter_(1, self.offsets + chars, valid.float())
        return x, data[ends].long()



class AnswerData:
    """Packed records with one eligible target per answer character.

    Targets include the separator space after ai: so prompts ending in ai:
    work in the unchanged runner. No question or role-marker targets.
    Each target carries its own record start to prevent cross-record context.
    """
    def __init__(self, records, device):
        encoded = bytearray()
        targets = array('i')
        starts = array('i')
        early = array('i')
        for question, answer in records:
            prefix = f'user: {question} ai:'
            record = prefix + ' ' + answer
            start = len(encoded)
            first = start + len(prefix)
            encoded.extend(CHAR_TO_ID[c] for c in record)
            end = len(encoded)
            if end >= 2**31:
                raise ValueError('Answer corpus too large for compact indices; split it into smaller files.')
            first_target_index = len(targets)
            targets.extend(range(first, end))
            starts.extend([start] * (end - first))
            early.extend(range(first_target_index,
                               first_target_index + min(ANSWER_START_CHARS, end - first)))
        def to_tensor(values, dtype):
            return torch.frombuffer(values, dtype=dtype).clone().to(device)
        self.data = to_tensor(encoded, torch.uint8)
        self.targets = to_tensor(targets, torch.int32)
        self.starts = to_tensor(starts, torch.int32)
        self.early = to_tensor(early, torch.int32)
        self.record_count = len(records)

    def __len__(self):
        return self.targets.numel()


def read_answer_records(path):
    """Read one user/AI pair per line, as produced by the user's downloader."""
    records = []
    seen = set()
    skipped = duplicates = 0
    with path.open('r', encoding='utf-8', errors='replace') as f:
        for line in f:
            line = clean(line)
            if not line:
                continue
            if not line.startswith('user: '):
                skipped += 1
                continue
            question, sep, answer = line[len('user: '):].partition(' ai: ')
            question, answer = question.strip(), answer.strip()
            # Multi-turn lines are not part of the one-pair format. Reject
            # them rather than accidentally training on a later user turn.
            if (not sep or not question or not answer or 'user:' in question
                    or 'user:' in answer or 'ai:' in question or 'ai:' in answer):
                skipped += 1
                continue
            if len(f'user: {question} ai: {answer}') > CONTEXT:
                # The chat downloader caps records at 256. Reject longer
                # lines to ensure the complete question is always visible.
                skipped += 1
                continue
            pair = (question, answer)
            if pair in seen:
                duplicates += 1
                continue
            seen.add(pair)
            records.append(pair)
    print(f'Valid chat records: {len(records):,} | skipped malformed/long: {skipped:,} | duplicates: {duplicates:,}', flush=True)
    if not records:
        raise ValueError('No usable chat records. Expected one user: question ai: answer line per record (max 256 characters). Set TRAINING_MODE to auto or general for ordinary text.')
    return records


def load_answer_data(path, device):
    return split_answer_records(read_answer_records(path), device)


def split_answer_records(records, device, allow_small=False):
    # Stable split by WHOLE records, not characters. Exact duplicates were
    # removed above so no identical pair appears in both train and validation.
    random.Random(VALIDATION_SEED).shuffle(records)
    n_val = 0
    if VALIDATION_FRACTION:
        if len(records) < 2:
            if not allow_small:
                raise ValueError('Need at least two valid records for validation, or set VALIDATION_FRACTION = 0.')
        else:
            n_val = max(1, min(len(records)-1, int(len(records) * VALIDATION_FRACTION)))
    train = AnswerData(records[:-n_val] if n_val else records, device)
    val = AnswerData(records[-n_val:], device) if n_val else None
    print(f'Train records: {train.record_count:,} | answer targets: {len(train):,}', flush=True)
    if val is not None:
        print(f'Validation records: {val.record_count:,} | answer targets: {len(val):,}', flush=True)
    return train, val


class AnswerBatcher:
    def __init__(self, device):
        self.device = device
        self.positions = torch.arange(CONTEXT, device=device).unsqueeze(0)
        self.offsets = self.positions * OUTPUT_SIZE

    def __call__(self, data, generator=None, n=None):
        n = BATCH_SIZE if n is None else n
        random_device = self.device if generator is None else torch.device('cpu')
        def randint(high, n):
            return torch.randint(high, (n,), device=random_device,
                                 generator=generator).to(self.device)

        # Uniform answer-character targets. During training only, optionally
        # devote some rows to response beginnings; validation stays uniform.
        ids = randint(len(data), n)
        n_early = int(n * ANSWER_START_FRACTION) if generator is None else 0
        if n_early:
            ids[:n_early] = data.early[randint(data.early.numel(), n_early)].long()
        ends = data.targets[ids].long()
        starts = data.starts[ids].long()
        indices = ends[:, None] - CONTEXT + self.positions
        valid = indices >= starts[:, None]
        chars = data.data[indices.clamp(0, data.data.numel()-1)].long()
        x = torch.zeros(n, INPUT_SIZE, device=self.device)
        x.scatter_(1, self.offsets + chars, valid.float())
        return x, data.data[ends].long()

class RawLines:
    """Compact raw text; line boundaries are never crossed by a context."""
    def __init__(self):
        self.encoded = bytearray()
        self.ends = array('q')  # cumulative count of eligible targets

    def add(self, text):
        self.encoded.extend(text.encode('ascii').translate(ENCODE_TABLE))
        self.ends.append((self.ends[-1] if self.ends else 0) + len(text) - 1)

    def finish(self, device):
        if not self.ends:
            return None
        self.data = torch.frombuffer(self.encoded, dtype=torch.uint8).clone().to(device)
        self.bounds = torch.frombuffer(self.ends, dtype=torch.int64).clone()
        self.target_count = self.ends[-1]
        self.line_count = len(self.ends)
        del self.encoded, self.ends
        return self

    def __len__(self):
        return self.target_count


# Every supported character is ASCII. Translate directly to compact IDs.
ENCODE_TABLE = bytes(CHAR_TO_ID.get(chr(i), CHAR_TO_ID[' ']) for i in range(256))


class RawLineBatcher:
    def __init__(self, device):
        self.device = device
        self.positions = torch.arange(CONTEXT, device=device).unsqueeze(0)
        self.offsets = self.positions * OUTPUT_SIZE

    def __call__(self, data, generator=None, n=None):
        n = BATCH_SIZE if n is None else n
        # CPU searchsorted is portable to MPS. Only small index arrays move to GPU.
        ids = torch.randint(len(data), (n,), generator=generator)
        lines = torch.searchsorted(data.bounds, ids, right=True)
        prev = torch.where(lines > 0, data.bounds[(lines - 1).clamp_min(0)], 0)
        starts = (prev + lines).to(self.device)
        ends = (ids + lines + 1).to(self.device)
        lengths = torch.randint(1, CONTEXT + 1, (n,), generator=generator)
        n_full = int(n * FULL_CONTEXT_FRACTION)
        n_short = int(n * SHORT_CONTEXT_FRACTION)
        lengths[:n_full] = CONTEXT
        if n_short:
            lengths[n_full:n_full+n_short] = torch.randint(
                1, min(SHORT_CONTEXT_MAX, CONTEXT) + 1, (n_short,), generator=generator)
        lengths = torch.minimum(lengths.to(self.device), ends - starts)
        indices = ends[:, None] - CONTEXT + self.positions
        valid = self.positions >= CONTEXT - lengths[:, None]
        chars = data.data[indices.clamp(0, data.data.numel()-1)].long()
        x = torch.zeros(n, INPUT_SIZE, device=self.device)
        x.scatter_(1, self.offsets + chars, valid.float())
        return x, data.data[ends].long()


class MixedData:
    def __init__(self, raw, chat):
        self.raw, self.chat = raw, chat


class MixedBatcher:
    def __init__(self, device):
        self.raw_batcher = RawLineBatcher(device)
        self.chat_batcher = AnswerBatcher(device)

    def counts(self, data):
        has_raw = data.raw is not None and RAW_TRAINING_FRACTION > 0
        has_chat = data.chat is not None and CHAT_TRAINING_FRACTION > 0
        if has_raw and has_chat:
            if BATCH_SIZE < 2:
                raise ValueError('Mixed training needs BATCH_SIZE >= 2.')
            n_raw = max(1, min(BATCH_SIZE - 1, round(BATCH_SIZE * RAW_TRAINING_FRACTION)))
        elif has_raw:
            n_raw = BATCH_SIZE
        elif has_chat:
            n_raw = 0
        else:
            raise ValueError('No enabled raw or chat data available.')
        return n_raw, BATCH_SIZE - n_raw

    def __call__(self, data, generator=None):
        n_raw, n_chat = self.counts(data)
        batches = []
        if n_raw:
            batches.append(self.raw_batcher(data.raw, generator, n_raw))
        if n_chat:
            batches.append(self.chat_batcher(data.chat, generator, n_chat))
        if len(batches) == 1:
            return batches[0]
        return torch.cat([b[0] for b in batches]), torch.cat([b[1] for b in batches])


def load_mixed_data(path, device):
    raw_train, raw_val = RawLines(), RawLines()
    chats, seen = [], set()
    malformed = duplicates = ignored = 0
    threshold = int(VALIDATION_FRACTION * 2**64)
    with path.open('r', encoding='utf-8', errors='replace') as f:
        for line in f:
            line = clean(line)
            if not line:
                continue
            if line.startswith('user:'):
                q, sep, a = line[5:].strip().partition(' ai: ')
                q, a = q.strip(), a.strip()
                if (not sep or not q or not a or any(t in q or t in a for t in ('user:', 'ai:'))
                        or len(f'user: {q} ai: {a}') > CONTEXT):
                    malformed += 1
                    continue
                if CHAT_TRAINING_FRACTION == 0:
                    ignored += 1
                    continue
                pair = (q, a)
                if pair in seen:
                    duplicates += 1
                else:
                    seen.add(pair)
                    chats.append(pair)
            elif RAW_TRAINING_FRACTION > 0 and len(line) >= 2:
                # Stable content-based split: identical raw lines cannot appear in both sets.
                key = hashlib.blake2b(line.encode('ascii'), digest_size=8,
                                      key=str(VALIDATION_SEED).encode()[:64]).digest()
                bucket = raw_val if int.from_bytes(key, 'little') < threshold else raw_train
                bucket.add(line)
            else:
                ignored += 1
    del seen
    # Very small raw corpora can hash entirely into validation. Use them for training instead.
    if not raw_train.ends and raw_val.ends:
        raw_train, raw_val = raw_val, raw_train
    raw_train, raw_val = raw_train.finish(device), raw_val.finish(device)
    chat_train, chat_val = split_answer_records(chats, device, allow_small=True) if chats else (None, None)
    del chats
    for label, raw in (('Train', raw_train), ('Validation', raw_val)):
        if raw is not None:
            print(f'{label} raw lines: {raw.line_count:,} | raw targets: {len(raw):,}', flush=True)
    print(f'Malformed chat lines skipped: {malformed:,} | duplicate chats: {duplicates:,} | other ignored lines: {ignored:,}', flush=True)
    train = MixedData(raw_train, chat_train)
    val = MixedData(raw_val, chat_val) if raw_val is not None or chat_val is not None else None
    batcher = MixedBatcher(device)
    n_raw, n_chat = batcher.counts(train)
    print(f'Actual training batch: {n_raw} raw + {n_chat} answer-only ({BATCH_SIZE} total)', flush=True)
    if VALIDATION_FRACTION:
        if raw_train is not None and raw_val is None:
            print('Warning: no held-out raw lines; raw validation unavailable.', flush=True)
        if chat_train is not None and chat_val is None:
            print('Warning: no held-out chat records; chat validation unavailable.', flush=True)
    return train, val, batcher


def encode_prompt(text, device):
    context = text.lower()[-CONTEXT:]
    offset = CONTEXT - len(context)
    x = torch.zeros(INPUT_SIZE, device=device)
    slots = [(offset + i) * OUTPUT_SIZE + CHAR_TO_ID.get(c, CHAR_TO_ID[' '])
             for i, c in enumerate(context)]
    if slots:
        x[torch.tensor(slots, dtype=torch.long, device=device)] = 1.0
    return x


@torch.no_grad()
def generate(model, prompt, device):
    model.eval()
    result = prompt.lower()
    for _ in range(SAMPLE_LENGTH):
        logits = model(encode_prompt(result, device))
        if TEMPERATURE == 0:
            next_id = logits.argmax().item()
        elif TOP_K:
            values, indices = logits.topk(min(TOP_K, OUTPUT_SIZE))
            choice = torch.multinomial(torch.softmax(values / TEMPERATURE, dim=0), 1)
            next_id = indices[choice].item()
        else:
            next_id = torch.multinomial(torch.softmax(logits / TEMPERATURE, dim=0), 1).item()
        result += LETTERS[next_id]
    return result


@torch.no_grad()
def generate_greedy(model, prompt, device):
    """Same matrix-vector math as the run script with temp = 0."""
    model.eval()
    result = prompt
    for _ in range(GREEDY_SAMPLE_LENGTH):
        x = encode_prompt(result, device)
        for layer in model.hidden:
            x = torch.relu(layer.weight @ x + layer.bias)
        logits = model.output.weight @ x + model.output.bias
        scores = logits.tolist()
        result += LETTERS[scores.index(max(scores))]
    return result


def load_model(model, path):
    """Read exactly the seven-element JSON format used by loadModel()."""
    with path.open('r', encoding='utf-8') as f:
        saved = json.load(f)
    if not isinstance(saved, list) or len(saved) != 7:
        raise ValueError('model.txt must contain the original seven-element JSON list')
    if len(saved[1]) != LAYERS or len(saved[2]) != LAYERS:
        raise ValueError('model.txt must contain exactly six hidden layers')

    def checked_tensor(value, shape, name):
        tensor = torch.tensor(value, dtype=torch.float32)
        if tuple(tensor.shape) != tuple(shape):
            raise ValueError(f'{name}: expected shape {tuple(shape)}, got {tuple(tensor.shape)}')
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f'{name}: model.txt contains NaN or infinity')
        return tensor

    # Scratch buffers are not trainable, but their shapes must match the runner.
    checked_tensor(saved[0], (INPUT_SIZE,), 'input buffer')
    checked_tensor(saved[3], (LAYERS, HIDDEN), 'hidden output buffer')
    checked_tensor(saved[6], (OUTPUT_SIZE,), 'output buffer')
    with torch.no_grad():
        for i, layer in enumerate(model.hidden):
            layer.weight.copy_(checked_tensor(saved[1][i], layer.weight.shape, f'hidden {i} weights'))
            layer.bias.copy_(checked_tensor(saved[2][i], layer.bias.shape, f'hidden {i} bias'))
        model.output.weight.copy_(checked_tensor(saved[4], model.output.weight.shape, 'output weights'))
        model.output.bias.copy_(checked_tensor(saved[5], model.output.bias.shape, 'output bias'))


def atomic_json_export(model, path):
    # Original format: input, hidden weights, hidden bias, hidden outputs,
    # output weights, output bias, output values.
    # Never replace a working model with invalid parameters.
    if not all(torch.isfinite(p.detach()).all().item() for p in model.parameters()):
        raise FloatingPointError('Non-finite parameters; previous model.txt is unchanged.')
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        f.write('[')
        json.dump([0.0] * INPUT_SIZE, f, separators=(',', ':'), allow_nan=False)
        f.write(',[')
        for i, layer in enumerate(model.hidden):
            if i:
                f.write(',')
            json.dump(layer.weight.detach().cpu().tolist(), f, separators=(',', ':'), allow_nan=False)
        f.write(']')
        for item in ([layer.bias.detach().cpu().tolist() for layer in model.hidden],
                     [[0.0] * HIDDEN for _ in range(LAYERS)],
                     model.output.weight.detach().cpu().tolist(),
                     model.output.bias.detach().cpu().tolist(), [0.0] * OUTPUT_SIZE):
            f.write(',')
            json.dump(item, f, separators=(',', ':'), allow_nan=False)
        f.write(']')
    os.replace(temp, path)


def save(model, path):
    start = time.perf_counter()
    atomic_json_export(model, path)
    print(f'Saved {path} ({time.perf_counter() - start:.1f}s)', flush=True)


@torch.no_grad()
def validate(model, data, batcher, device):
    model.eval()
    rng = torch.Generator(device='cpu').manual_seed(VALIDATION_SEED)
    stats = torch.zeros(2, device=device)
    mixed = isinstance(batcher, MixedBatcher)
    counts = batcher.counts(data) if mixed else (0, 0)
    parts = torch.zeros(2, 2, device=device) if mixed else None
    for _ in range(VALIDATION_BATCHES):
        x, y = batcher(data, rng)
        logits = model(x)
        losses = nn.functional.cross_entropy(logits, y, reduction='none')
        correct = (logits.argmax(dim=1) == y).float()
        stats += torch.stack((losses.mean(), correct.mean()))
        if mixed:
            offset = 0
            for i, n in enumerate(counts):
                if n:
                    parts[i] += torch.stack((losses[offset:offset+n].mean(), correct[offset:offset+n].mean()))
                offset += n
    loss, accuracy = (stats / VALIDATION_BATCHES).tolist()
    if mixed:
        for name, n, (part_loss, part_acc) in zip(('Raw', 'Chat answer'), counts, (parts / VALIDATION_BATCHES).tolist()):
            if n:
                print(f'  {name} validation loss {part_loss:.4f} | accuracy {part_acc:.2%} ({n} rows/batch)', flush=True)
    return loss, accuracy


def check_settings():
    if TRAINING_MODE not in ('auto', 'general', 'answer'):
        raise ValueError("TRAINING_MODE must be 'auto', 'general', or 'answer'.")
    if not (0 <= RAW_TRAINING_FRACTION <= 1 and 0 <= CHAT_TRAINING_FRACTION <= 1
            and math.isclose(RAW_TRAINING_FRACTION + CHAT_TRAINING_FRACTION, 1.0, abs_tol=1e-8)):
        raise ValueError('Raw and chat training fractions must sum to 1.')
    if not (0 <= ANSWER_START_FRACTION <= 1) or ANSWER_START_CHARS < 1:
        raise ValueError('Invalid answer start sampling settings')
    if not (0 <= VALIDATION_FRACTION < 1):
        raise ValueError('Invalid VALIDATION_FRACTION')
    if not (0 <= FULL_CONTEXT_FRACTION <= 1 and 0 <= SHORT_CONTEXT_FRACTION <= 1
            and FULL_CONTEXT_FRACTION + SHORT_CONTEXT_FRACTION <= 1):
        raise ValueError('Context fractions must sum to at most 1')
    if min(EPOCHS, STEPS_PER_EPOCH, BATCH_SIZE, SAVE_EVERY, SHORT_CONTEXT_MAX,
           VALIDATION_BATCHES) < 1:
        raise ValueError('Epochs, steps, batch size, save interval, short max and validation batches must be positive')
    if LEARNING_RATE <= 0 or TEMPERATURE < 0 or TOP_K < 0 or WEIGHT_DECAY < 0 or GRAD_CLIP < 0:
        raise ValueError('Invalid learning rate, sampling or optimizer settings')
    if min(PRINT_EVERY, SAMPLE_EVERY, VALIDATE_EVERY, SAMPLE_LENGTH, GREEDY_SAMPLE_LENGTH) < 0:
        raise ValueError('Intervals and sample length cannot be negative')
    if any(c not in CHAR_TO_ID for c in SAMPLE_PROMPT):
        raise ValueError('SAMPLE_PROMPT must contain only characters supported by the run script')
    if GREEDY_SAMPLE_LENGTH and len(SAMPLE_PROMPT) + GREEDY_SAMPLE_LENGTH > CONTEXT:
        raise ValueError('Greedy sample must fit the unchanged run script context limit')


def main():
    check_settings()
    # open('model.txt') in the run script uses the working directory, NOT __file__.
    model_path = Path(MODEL_FILE).resolve()
    data_path = Path(DATA_FILE).resolve()
    print(f'Model file (load and save): {model_path}', flush=True)
    print(f'Data file: {data_path}', flush=True)
    if not model_path.is_file():
        raise FileNotFoundError(f'{model_path} not found. Launch from the same directory as the run script, with its saved model.txt. No random model will be created.')
    session_seed = torch.seed() if SEED is None else SEED
    torch.manual_seed(session_seed)
    device = get_device()
    print(f'Device: {device} | alignment: {ALIGNMENT} | context: {CONTEXT} | seed: {session_seed}', flush=True)
    print('Reading data...', flush=True)
    if TRAINING_MODE == 'auto':
        print('Mode: automatic mixed raw text + answer-only training', flush=True)
        train_data, val_data, batcher = load_mixed_data(data_path, device)
        print(f'Extra answer-start sampling: {ANSWER_START_FRACTION:.0%} of chat rows; validation is uniform within each type.', flush=True)
    elif TRAINING_MODE == 'answer':
        print('Mode: answer-only supervised fine-tuning (complete question context)', flush=True)
        train_data, val_data = load_answer_data(data_path, device)
        batcher = AnswerBatcher(device)
        print(f'Extra answer-start sampling: {ANSWER_START_FRACTION:.0%} of training batch; validation is uniform.', flush=True)
    else:
        print('Mode: general next-character training', flush=True)
        text = clean(data_path.read_text(encoding='utf-8', errors='replace'))
        if len(text) < 2:
            raise ValueError('data.txt needs at least two supported characters')
        # Compact byte storage for corpus; only gathered characters become long.
        encoded = bytearray(CHAR_TO_ID[c] for c in text)
        data = torch.frombuffer(encoded, dtype=torch.uint8).clone().to(device)
        del text, encoded
        n_val = max(2, int(len(data) * VALIDATION_FRACTION)) if VALIDATION_FRACTION and len(data) >= 4 else 0
        train_data = data[:-n_val] if n_val else data
        val_data = data[-n_val:] if n_val else None
        if len(train_data) < 2:
            raise ValueError('Training split too small; decrease validation fraction')
        print(f'Train characters: {len(train_data):,} | validation: {n_val:,}', flush=True)
        batcher = Batcher(device)

    model = Network().to(device=device, dtype=torch.float32)
    print(f'Loading weights from {model_path} ...', flush=True)
    load_model(model, model_path)
    # Create a completely new optimizer AFTER loading weights. No old settings,
    # momentum, epoch counters or optimizer state are ever restored.
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    completed = 0
    print('Loaded existing weights and biases; fresh AdamW optimizer.', flush=True)
    print(f'Parameters: {sum(p.numel() for p in model.parameters()):,}', flush=True)
    if TRAINING_MODE == 'auto':
        print('Combined loss/accuracy measure raw next-character and chat answer targets; separate validation metrics appear below.', flush=True)
    elif TRAINING_MODE == 'answer':
        print('Loss and accuracy measure answer characters (including the separator space), not entire questions or complete answers.', flush=True)
    print(f'Epoch 0/{EPOCHS} | batch {BATCH_SIZE} | steps {STEPS_PER_EPOCH} | LR {LEARNING_RATE:g} | decay {WEIGHT_DECAY:g} | grad clip {GRAD_CLIP:g}', flush=True)
    criterion = nn.CrossEntropyLoss()
    last_epoch = EPOCHS
    last_saved = None
    if val_data is not None and VALIDATE_EVERY:
        val_loss, val_acc = validate(model, val_data, batcher, device)
        print(f'Initial validation loss {val_loss:.4f} | accuracy {val_acc:.2%}', flush=True)
    if SAMPLE_EVERY and GREEDY_SAMPLE_LENGTH:
        print('Initial run-script sample:', repr(generate_greedy(model, SAMPLE_PROMPT, device)), flush=True)
    try:
        for epoch in range(completed + 1, last_epoch + 1):
            start = time.perf_counter()
            model.train()
            stats = torch.zeros(2, device=device)
            for step in range(1, STEPS_PER_EPOCH + 1):
                x, y = batcher(train_data)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                losses = nn.functional.cross_entropy(
                    logits, y, reduction='none'
                )

                # Identify the previous character.
                previous_space = x[:, -OUTPUT_SIZE + CHAR_TO_ID[' ']]

                # Prioritize choosing the next word.
                weights = 1.0 + 3.0 * previous_space

                loss = (losses * weights).sum() / weights.sum()
                loss.backward()
                if GRAD_CLIP:
                    nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
                # Accumulate on GPU; only synchronize for actual log output.
                with torch.no_grad():
                    stats += torch.stack((loss.detach(), (logits.argmax(dim=1) == y).float().mean()))
                if PRINT_EVERY and step % PRINT_EVERY == 0:
                    avg_loss, acc = (stats / step).tolist()
                    print(f'Epoch {epoch}/{last_epoch} | step {step}/{STEPS_PER_EPOCH} | loss {avg_loss:.4f} | acc {acc:.2%}', flush=True)
            avg_loss, acc = (stats / STEPS_PER_EPOCH).tolist()
            if not math.isfinite(avg_loss):
                raise FloatingPointError('Non-finite training loss. Try lowering LEARNING_RATE; previous saves are unchanged.')
            completed = epoch
            print(f'\nEpoch {epoch} | train loss {avg_loss:.4f} | accuracy {acc:.2%} | {time.perf_counter()-start:.1f}s', flush=True)
            if val_data is not None and VALIDATE_EVERY and epoch % VALIDATE_EVERY == 0:
                val_loss, val_acc = validate(model, val_data, batcher, device)
                print(f'Validation loss {val_loss:.4f} | accuracy {val_acc:.2%}', flush=True)
            if SAMPLE_EVERY and epoch % SAMPLE_EVERY == 0:
                print('Sample:', repr(generate(model, SAMPLE_PROMPT, device)), flush=True)
                if GREEDY_SAMPLE_LENGTH:
                    print('Run-script sample (greedy):', repr(generate_greedy(model, SAMPLE_PROMPT, device)), flush=True)
            if epoch % SAVE_EVERY == 0 or epoch == last_epoch:
                save(model, model_path)
                last_saved = completed
    except KeyboardInterrupt:
        print('\nInterrupted: saving current weights (possibly partway through an epoch).', flush=True)
        save(model, model_path)
        return
    if last_saved != completed:
        save(model, model_path)
    print(f'Training finished. Your run script can now load {model_path}', flush=True)


if __name__ == '__main__':
    main()



 