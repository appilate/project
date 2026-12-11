from pathlib import Path
import random
import re
import math

# ================= SETTINGS =================
# Amount of CLEANED output from each source in MiB. 0 disables.
# Raw text (language learning)
WIKIPEDIA_MB = 100
TINYSTORIES_MB = 100
FINEWEB_EDU_MB = 100
FINEWEB_MB = 100
C4_MB = 100
WIKITEXT_MB = 100
# Formatted questions and answers
DAILY_DIALOG_MB = 0
COMMONSENSE_MB = 0
SCIENCE_MB = 0
ARITHMETIC_MB = 0
ULTRACHAT_MB = 0
DOLLY_MB = 0
SQUAD_MB = 0
# Optional local curated chat file, one user: ... ai: ... per line
LOCAL_CHAT_MB = 0
LOCAL_CHAT_FILE = 'toy.txt'

OUTPUT_FILE = 'data.txt'
MAX_QUESTION = 100
MAX_ANSWER = 150
MAX_RECORD = 256
RAW_CHUNK_CHARS = 4096  # Preserve paragraphs/long stretches of prose
MIN_RAW_CHARS = 40
SEED = 42
ARITHMETIC_MAX = 99
SHUFFLE_BUFFER = 200  # Larger buffers may slow streaming startup
SHUFFLE_OUTPUT = True
INCLUDE_FOLLOWUP_TURNS = False  # Avoid dialogue missing earlier context
SKIP_FAILED_SOURCES = False  # True permits partial output on download errors
# ============================================

letters = 'abcdefghijklmnopqrstuvwxyz1234567890?!.()-+@/:; '
ROOT = Path(__file__).resolve().parent
MB = 1024 * 1024


def clean(text):
    return re.sub(r'\s+', ' ', ''.join(c if c in letters else ' ' for c in text.lower())).strip()


def make_record(question, answer):
    if not isinstance(question, str) or not isinstance(answer, str):
        return None
    q, a = clean(question), clean(answer)
    if not q or not a or any(x in q or x in a for x in ('user:', 'ai:')):
        return None
    if not a.endswith(('.', '?', '!')):
        a += '.'
    record = f'user: {q} ai: {a}'
    if len(q) > MAX_QUESTION or len(a) > MAX_ANSWER or len(record) > MAX_RECORD:
        return None
    return record


def stream(name, split='train', config=None):
    from datasets import load_dataset
    args = (name, config) if config else (name,)
    ds = load_dataset(*args, split=split, streaming=True)
    return ds.shuffle(seed=SEED, buffer_size=SHUFFLE_BUFFER) if SHUFFLE_BUFFER else ds


def raw_text(name, config=None):
    for entry in stream(name, config=config):
        text = entry.get('text')
        if isinstance(text, str):
            yield text


def raw_chunks(source):
    for text in source():
        if not isinstance(text, str):
            continue
        # Newlines within a document become spaces. Split only at word boundaries.
        text = clean(text)
        while len(text) > RAW_CHUNK_CHARS:
            end = text.rfind(' ', 0, RAW_CHUNK_CHARS + 1)
            if end <= 0:
                end = RAW_CHUNK_CHARS
            chunk, text = text[:end].strip(), text[end:].strip()
            if len(chunk) >= MIN_RAW_CHARS:
                yield chunk
        if len(text) >= MIN_RAW_CHARS:
            yield text


def chat_pairs(messages, role_key, value_key, user_role, assistant_role):
    for a, b in zip(messages, messages[1:]):
        if a.get(role_key) == user_role and b.get(role_key) == assistant_role:
            yield a.get(value_key), b.get(value_key)
            if not INCLUDE_FOLLOWUP_TURNS:
                break


def daily_dialog():
    for e in stream('agentlans/li2017dailydialog'):
        yield from chat_pairs(e['conversations'], 'from', 'value', 'human', 'gpt')


def multiple_choice(name, question_key, config=None):
    for e in stream(name, config=config):
        choices = e['choices']
        if e['answerKey'] not in choices['label']:
            continue
        idx = choices['label'].index(e['answerKey'])
        yield f"{e[question_key]} options: {'; '.join(choices['text'])}", choices['text'][idx]


def arithmetic():
    n = ARITHMETIC_MAX + 1
    total = n * n
    rng = random.Random(SEED)
    start, stride = rng.randrange(total), rng.randrange(1, total + 1)
    while math.gcd(stride, total) != 1:
        stride = stride % total + 1
    for i in range(total):
        a, b = divmod((start + i * stride) % total, n)
        yield f'what is {a}+{b}?', str(a + b)
        if a >= b:
            yield f'what is {a}-{b}?', str(a - b)


def ultrachat():
    for e in stream('HuggingFaceH4/ultrachat_200k', 'train_sft'):
        yield from chat_pairs(e['messages'], 'role', 'content', 'user', 'assistant')


def dolly():
    for e in stream('databricks/databricks-dolly-15k'):
        if not e['context'].strip():
            yield e['instruction'], e['response']


def squad():
    # Keep the passage: SQuAD answers are grounded in supplied context.
    # Strict question limits mean few records may qualify.
    for e in stream('rajpurkar/squad'):
        answers = e['answers']['text']
        if answers:
            yield f"{e['context']} question: {e['question']}", answers[0]


def local_chat():
    with (ROOT / LOCAL_CHAT_FILE).open(encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line.startswith('user: ') and ' ai: ' in line:
                yield tuple(line[6:].split(' ai: ', 1))


def chat_records(source):
    for q, a in source():
        record = make_record(q, a)
        if record is not None:
            yield record


def collect(name, kind, target_mb, source, records):
    target = int(target_mb * MB)
    if not target:
        print(f'{name}: disabled')
        return 0, 0
    print(f'\n{name}: target {target_mb:g} MiB', flush=True)
    written = count = scanned = 0
    # Track rejected chat pairs in progress too.
    if kind == 'chat':
        iterator = (make_record(q, a) for q, a in source())
    else:
        iterator = raw_chunks(source)
    try:
        for record in iterator:
            scanned += 1
            if record and record not in records:
                remaining = target - written
                if kind == 'raw' and len(record) + 1 > remaining:
                    if remaining > MIN_RAW_CHARS:
                        record = record[:remaining - 1].rsplit(' ', 1)[0].strip()
                    else:
                        break
                size = len(record.encode('utf-8')) + 1
                if record and record not in records and size <= target - written and (kind == 'chat' or len(record) >= MIN_RAW_CHARS):
                    records[record] = kind
                    written += size
                    count += 1
            if scanned % 1000 == 0:
                print(f'\r{written / MB:.3f}/{target_mb:g} MiB | {count:,} saved | {scanned:,} scanned', end='', flush=True)
            if target - written < (MIN_RAW_CHARS + 1 if kind == 'raw' else MAX_RECORD + 1):
                break
    except Exception as exc:
        print(f'\n{name} failed: {exc}', flush=True)
        if not SKIP_FAILED_SOURCES:
            raise
    print(f'\r{name}: {written / MB:.3f}/{target_mb:g} MiB | {count:,} records | {scanned:,} scanned', flush=True)
    if target - written >= (MIN_RAW_CHARS + 1 if kind == 'raw' else MAX_RECORD + 1):
        print('  Target not reached; no duplicate padding added.')
    return written, count


def main():
    sources = [
        ('Wikipedia', 'raw', WIKIPEDIA_MB, lambda: raw_text('wikimedia/wikipedia', '20231101.en')),
        ('TinyStories', 'raw', TINYSTORIES_MB, lambda: raw_text('roneneldan/TinyStories')),
        ('FineWeb-Edu', 'raw', FINEWEB_EDU_MB, lambda: raw_text('HuggingFaceFW/fineweb-edu', 'sample-10BT')),
        ('FineWeb', 'raw', FINEWEB_MB, lambda: raw_text('HuggingFaceFW/fineweb', 'sample-10BT')),
        ('C4', 'raw', C4_MB, lambda: raw_text('allenai/c4', 'en')),
        ('WikiText', 'raw', WIKITEXT_MB, lambda: raw_text('Salesforce/wikitext', 'wikitext-103-raw-v1')),
        ('DailyDialog', 'chat', DAILY_DIALOG_MB, daily_dialog),
        ('CommonsenseQA', 'chat', COMMONSENSE_MB, lambda: multiple_choice('tau/commonsense_qa', 'question')),
        ('OpenBookQA', 'chat', SCIENCE_MB, lambda: multiple_choice('allenai/openbookqa', 'question_stem', 'main')),
        ('Arithmetic', 'chat', ARITHMETIC_MB, arithmetic),
        ('UltraChat', 'chat', ULTRACHAT_MB, ultrachat),
        ('Dolly', 'chat', DOLLY_MB, dolly),
        ('SQuAD', 'chat', SQUAD_MB, squad),
        ('Local chat', 'chat', LOCAL_CHAT_MB, local_chat),
    ]
    if any(not math.isfinite(mb) or mb < 0 for _, _, mb, _ in sources) or ARITHMETIC_MAX < 0 or not 0 < MIN_RAW_CHARS <= RAW_CHUNK_CHARS or min(MAX_QUESTION, MAX_ANSWER, MAX_RECORD) < 1 or SHUFFLE_BUFFER < 0:
        raise ValueError('Invalid dataset settings.')
    print(f'Total requested: {sum(mb for _, _, mb, _ in sources):g} MiB')
    records = {}
    stats = []
    for name, kind, mb, source in sources:
        size, count = collect(name, kind, mb, source, records)
        stats.append((name, kind, mb, size, count))
    if not records:
        print('No records collected. Existing output left unchanged.')
        return
    ordered = list(records)
    if SHUFFLE_OUTPUT:
        random.Random(SEED).shuffle(ordered)
    output = ROOT / OUTPUT_FILE
    temp = output.with_name(output.name + '.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as f:
        for record in ordered:
            f.write(record + '\n')
    temp.replace(output)
    print('\nFINAL DATASET')
    for name, kind, mb, size, count in stats:
        print(f'{name:15} {kind:4} {size / MB:8.3f} / {mb:g} MiB | {count:,} records')
    for kind in ('raw', 'chat'):
        print(f'{kind}: {sum(s[3] for s in stats if s[1] == kind) / MB:.3f} MiB')
    print(f'Total: {output.stat().st_size / MB:.3f} MiB | {len(records):,} records')
    print('Saved to:', output)
    if any(k == 'raw' and size for _, k, _, size, _ in stats):
        print('For mixed/raw training use ANSWER_ONLY_TRAINING = False; True skips raw text.')


if __name__ == '__main__':
    main()

