import json
import math
import os
import shutil
from pathlib import Path

import torch

NEW_WIDTH = 1024
ROOT = Path(__file__).resolve().parent


def expand(saved, width):
    inputs, weights, biases, hidden, output, out_bias, out = saved
    old = len(biases[0])
    if width <= old:
        raise ValueError(f'New width must be greater than {old}.')
    if len(weights) != len(biases) or not weights:
        raise ValueError('Invalid hidden layers.')
    new_weights, new_biases = [], []
    for i, (w, b) in enumerate(zip(weights, biases)):
        w = torch.tensor(w, dtype=torch.float32)
        b = torch.tensor(b, dtype=torch.float32)
        old_in = len(inputs) if i == 0 else old
        new_in = len(inputs) if i == 0 else width
        if w.shape != (old, old_in) or b.shape != (old,):
            raise ValueError(f'Unexpected shape at layer {i}.')
        nw = torch.zeros(width, new_in)
        nw[:old, :old_in] = w
        nw[old:].normal_(0, math.sqrt(2 / new_in))
        nb = torch.zeros(width)
        nb[:old] = b
        new_weights.append(nw.tolist())
        new_biases.append(nb.tolist())
    ow = torch.tensor(output, dtype=torch.float32)
    if ow.shape != (len(out_bias), old):
        raise ValueError('Unexpected output shape.')
    no = torch.zeros(len(out_bias), width)
    no[:, :old] = ow
    return [[0.0] * len(inputs), new_weights, new_biases,
            [[0.0] * width for _ in weights], no.tolist(),
            out_bias, [0.0] * len(out_bias)]


def main():
    path = ROOT / 'model.txt'
    with path.open() as f:
        saved = json.load(f)
    old = len(saved[2][0])
    backup = ROOT / f'model_backup_{old}.txt'
    if backup.exists():
        raise FileExistsError(f'Backup already exists: {backup}')
    print(f'Expanding {old} -> {NEW_WIDTH} neurons...', flush=True)
    expanded = expand(saved, NEW_WIDTH)
    del saved
    shutil.copy2(path, backup)
    temp = ROOT / 'model_expanded.tmp'
    with temp.open('w') as f:
        json.dump(expanded, f, separators=(',', ':'), allow_nan=False)
    os.replace(temp, path)
    print(f'Original saved as {backup.name}')
    print(f'Expanded model saved as {path.name}')
    print(f'Set hidden width to {NEW_WIDTH} in train.py and run.py.')


if __name__ == '__main__':
    main()

