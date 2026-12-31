"""Restore commas in short unpunctuated Han spans using the selected written ensemble."""
import hashlib
import json
import math
import re
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn


class BoundaryNetwork(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.chars = nn.Embedding(vocab_size, 112, padding_idx=0)
        self.edges = nn.Embedding(6, 8, padding_idx=0)
        self.distance = nn.Embedding(17, 8, padding_idx=0)
        self.gru = nn.GRU(136, 112, bidirectional=True, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(.14), nn.Linear(224, 112), nn.GELU(), nn.Linear(112, 7))

    def forward(self, sequence):
        mask = sequence[:, :, 0] != 0
        positions = torch.arange(sequence.shape[1], device=sequence.device).unsqueeze(0)
        left = ((positions + 1) * mask).clamp(0, 16)
        right = ((mask.sum(1, keepdim=True) - positions) * mask).clamp(0, 16)
        inputs = torch.cat([
            self.chars(sequence[:, :, 0]), self.edges(sequence[:, :, 1]),
            self.distance(left), self.distance(right),
        ], dim=-1)
        hidden, _ = self.gru(inputs)
        return self.head(hidden)[:, :, 3].sigmoid()


class WordEdges:
    def __init__(self, expected_hash: str):
        path = distribution('jieba').locate_file('jieba/dict.txt')
        raw = path.read_bytes().replace(b'\r\n', b'\n')
        if hashlib.sha256(raw).hexdigest() != expected_hash:
            raise ValueError('The dictionary must match jieba 0.42.1')
        frequency = {}
        for line in raw.decode('utf8').splitlines():
            word, count, _ = line.split()
            frequency[word] = int(count)
        self.unknown = -math.log(sum(frequency.values()))
        self.logp = {word: math.log(n) + self.unknown for word, n in frequency.items() if n}
        self.longest = max(map(len, self.logp))

    def encode(self, text: str):
        # Viterbi over unigram scores. Prefer a single character on ties.
        size = len(text)
        best = [0.] * (size + 1)
        previous = [0] * (size + 1)
        for end in range(1, size + 1):
            last = end - 1
            best[end] = best[last] + self.logp.get(text[last], self.unknown)
            previous[end] = last
            for start in range(max(0, end - self.longest), last):
                score = self.logp.get(text[start:end])
                if score is not None and best[start] + score > best[end]:
                    best[end] = best[start] + score
                    previous[end] = start
        inside = [True] * (size + 1)
        while size:
            inside[size] = False
            size = previous[size]
        inside[0] = False
        return [1 + int(left) + 2 * int(right) for left, right in zip(inside, inside[1:])]


class Phrasing:
    def __init__(self, directory: Path):
        config = json.loads((directory / 'config.json').read_text(encoding='utf8'))
        self.vocab = config['vocabulary']
        self.threshold = config['threshold']
        self.lexicon = WordEdges(config['dictionary_sha256'])
        state = load_file(directory / 'written.safetensors', device='cpu')
        self.models = []
        for index in range(config['members']):
            prefix = f'models.{index}.'
            weights = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            network = BoundaryNetwork(len(self.vocab) + 3)
            network.load_state_dict(weights, strict=True)
            self.models.append(network.eval())

    @torch.inference_mode()
    def gaps(self, text: str):
        if not re.fullmatch('[一-鿿]{2,39}', text):
            return []
        edges = self.lexicon.encode(text)
        data = [[self.vocab.get(char, 1), edge] for char, edge in zip(text, edges, strict=True)]
        data.append([2, 5])
        data.extend([[0, 0]] * (40 - len(data)))
        sequence = torch.tensor([data], dtype=torch.long)
        predictions = [model(sequence)[0, :len(text)-1].numpy() for model in self.models]
        means = np.mean(predictions, axis=0)
        return (np.flatnonzero(means >= self.threshold) + 1).tolist()

    def punctuate(self, text: str) -> str:
        def insert(match):
            run = match.group()
            cuts = set(self.gaps(run))
            return ''.join(ch + ('，' if i in cuts else '') for i, ch in enumerate(run, 1))

        return re.sub('[一-鿿]+', insert, text)
