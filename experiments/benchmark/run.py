"""Lexical pronunciation at CPP test anchors. Run on a local 2.0.1 installation."""
import argparse
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from time import perf_counter_ns
import tomllib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CPP_REV = '170526efad0a3ef9b55a9ad4579f73218f9be06c'
CPP_SHA = {
    'test.sent': 'c34e2073b0c7e468b92903b021a7d42bacc87f88ea6c06863e9fa5cdfd727cbe',
    'test.lb': '1101ba8bb0842b4fe273690c4c1899cdaf656ee1d79ebba4fb8dc10fbcc598f8',
}
DLL_SHA = '33a324e76351ba5c9cb02845c2e643258ffbb0b50cb2caed4291dc997ed0d7bd'
YOMI = ROOT / 'models/cache/mili-tts/mili-yomi-zh-q8_0.gguf'
EXE = HERE / 'target/release/neu-zh-cpp.exe'
PUNCT = set('。，、；：「」？！（）《》…—,.?!·“”" ')
SYLLABLE = re.compile(r'[a-zü:]+[1-5]?')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Unexpected SHA-256 for {path.name}')


def han(ch):
    return '\u4e00' <= ch <= '\u9fff'


def canonical(reading):
    value = (reading or '').lower().replace('u:', 'v').replace('ü', 'v')
    if value and value[-1].isalpha():
        value += '5'  # pypinyin tone3 can omit the lexical neutral digit
    return value


def corpus():
    for name, expected in CPP_SHA.items():
        verify(HERE / 'cpp' / name, expected)
    sentences, labels = [(HERE / 'cpp' / name).read_text(encoding='utf8').splitlines() for name in CPP_SHA]
    if len(sentences) != 10254:
        raise ValueError('Unexpected CPP test size')
    for index, (sent, label) in enumerate(zip(sentences, labels, strict=True), 1):
        before, target, after = sent.split('▁')
        if len(target) != 1 or not han(target):
            raise ValueError(f'Invalid marker at row {index}')
        yield {'id': index, 'text': before + target + after, 'pos': len(before), 'gold': canonical(label)}


class Options(C.Structure):
    _fields_ = [('n_threads', C.c_int), ('data_dir', C.c_char_p), ('neural_engine', C.c_int),
                ('telemetry', C.c_int), ('reserved', C.c_int * 4)]


class Stock:
    def __init__(self, install):
        os.environ.update(NEUTTS_TELEMETRY='0', DO_NOT_TRACK='1', HF_HUB_OFFLINE='1')
        package = install / '.venv/Lib/site-packages/neutts'
        library = package / 'neutts.dll'
        models = install / 'models'
        verify(library, DLL_SHA)
        profile = tomllib.loads((ROOT / 'models/neutts-mini-1.toml').read_text())['models'][0]
        weights = {}
        for asset in profile['assets']:
            name = asset['role']
            if name in ('backbone', 'decoder'):
                path = models / Path(asset['path']).name
                weights[name] = os.fsencode(path)
            elif name in ('voice', 'voice_metadata'):
                continue
            else:
                path = package / Path(asset['path']).relative_to('cache/neutts')
            verify(path, asset['sha256'])
        lib = self.lib = C.CDLL(str(library))
        ptr = C.c_void_p
        string = C.c_char_p
        out = C.POINTER(ptr)
        signatures = {
            'neutts_options_default': (Options, []),
            'neutts_last_error': (string, []),
            'neutts_version': (string, []),
            'neutts_model_open': (C.c_int, [string, string, C.POINTER(Options), out]),
            'neutts_model_close': (None, [ptr]),
            'neutts_normalise': (C.c_int, [ptr, string, string, out]),
            'neutts_string_free': (None, [ptr]),
        }
        for name, (restype, args) in signatures.items():
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = restype, args
        if lib.neutts_version() != b'2.0.1':
            raise ValueError('Expected libneutts 2.0.1')
        options = lib.neutts_options_default()
        options.data_dir = os.fsencode(package / 'neutts-data')
        options.n_threads = 1
        options.neural_engine = 2
        options.telemetry = 0
        self.handle = ptr()
        if lib.neutts_model_open(weights['backbone'], weights['decoder'], C.byref(options), C.byref(self.handle)):
            raise RuntimeError(lib.neutts_last_error())

    def normalize(self, text):
        value = C.c_void_p()
        if self.lib.neutts_normalise(self.handle, text.encode(), b'zh', C.byref(value)):
            raise RuntimeError(self.lib.neutts_last_error())
        try:
            return C.string_at(value).decode()
        finally:
            self.lib.neutts_string_free(value)

    def close(self):
        self.lib.neutts_model_close(self.handle)


def aligned_stock(row, normalized):
    # NeuTTS 2.0.1 exposes no source spans. Use an input-only subset without
    # number, sign, letter or unit expansions. Count failures in that subset.
    text = row['text']
    if not all(han(ch) or ch in PUNCT for ch in text):
        return None
    tokens = [word.strip(',.!?;:"\'') for word in normalized.split()]
    syllables = [word for word in tokens if word]
    if len(syllables) != sum(map(han, text)) or not all(map(SYLLABLE.fullmatch, syllables)):
        return ''
    offset = sum(map(han, text[:row['pos']]))
    return canonical(syllables[offset])


def measure(install, rows):
    model = Stock(install)
    try:
        model.normalize('今天天气很好。')
        for row in rows:
            start = perf_counter_ns()
            normalized = model.normalize(row['text'])
            row['stock_ns'] = perf_counter_ns() - start
            row['stock'] = aligned_stock(row, normalized)
    finally:
        model.close()
    payload = ''.join(json.dumps({'text': row['text'], 'pos': row['pos']}, ensure_ascii=False) + '\n' for row in rows)
    result = subprocess.run([EXE, YOMI], input=payload, stdout=subprocess.PIPE, encoding='utf8', check=True)
    for row, line in zip(rows, result.stdout.splitlines(), strict=True):
        response = json.loads(line)
        row['yomi_ns'] = response['ns']
        row['rule'] = canonical(response['rule'])
        row['yomi'] = canonical(response['yomi'])
        high_conf = response['neural'] and response['confidence'] >= 0.8
        row['overlay'] = row['yomi'] if high_conf and row['yomi'] and row['stock'] else row['stock']


def evaluate(rows, systems):
    stats = {'rows': len(rows), 'scores': {}}
    for key in systems:
        correct = sum(row[key] == row['gold'] for row in rows)
        stats['scores'][key] = {'correct': correct, 'wrong_or_missing': len(rows) - correct,
                                'missing': sum(not row[key] for row in rows),
                                'accuracy_pct': round(correct * 100 / len(rows), 4)}
        if 'stock' in systems and key != 'stock':
            stats['scores'][key].update(
                fixed=sum(r['stock'] != r['gold'] == r[key] for r in rows),
                regressed=sum(r['stock'] == r['gold'] != r[key] for r in rows),
            )
    return stats


def timing(rows, key):
    times = sorted(row[key + '_ns'] / 1e6 for row in rows)
    return {f'p{p}_ms': round(times[math.ceil(len(times) * p / 100) - 1], 4) for p in [50, 95]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--install', type=Path, default=ROOT.parent / 'neutts-mini-1')
    parser.add_argument('--output', type=Path, default=HERE / 'cpp-report.json')
    args = parser.parse_args()
    rows = list(corpus())
    verify(YOMI, '3b0047ca00e52fbb7b19c74f8d8ccabff23720aa92dfbd1479df695614a54003')
    measure(args.install.resolve(), rows)
    comparable = [r for r in rows if r['stock'] is not None]
    aligned = [r for r in comparable if r['stock']]
    systems = ['stock', 'rule', 'yomi', 'overlay']
    report = {
        'cpp_revision': CPP_REV, 'cpp_test_sha256': CPP_SHA,
        'hashes': {file.name: digest(file) for file in (Path(__file__), HERE / 'src/main.rs', HERE / 'Cargo.lock', YOMI, EXE)},
        'neutts_dll_sha256': DLL_SHA,
        'cpp_all': evaluate(rows, ['rule', 'yomi']),
        'han_and_punctuation': evaluate(comparable, systems),
        'aligned': evaluate(aligned, systems),
        'per_call': {key: timing(rows, key) for key in ('stock', 'yomi')},
    }
    output = json.dumps(report, indent=2)
    args.output.write_text(output + '\n', encoding='utf8')
    print(output)


if __name__ == '__main__':
    main()
