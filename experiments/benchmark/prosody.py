"""Small fixed diagnostic for internal lexical and phrase boundaries."""
import json
import re
import subprocess
from run import ROOT, HERE, EXE, YOMI, Stock, digest, han, verify

SOURCE = HERE / 'psp/unisound-rhy.utf8'
PSP_REV = '5bc24d7c3ac6075899142db6648344c2211615fe'


def decode(line):
    # Both tags after punctuation and tags directly after a Han character
    # belong to the preceding spoken syllable. Only score internal gaps.
    text = re.sub(r'#[123]', '', line)
    levels = [0] * sum(map(han, text))
    cursor = 0
    for token in re.findall(r'#[123]|.', line):
        if len(token) == 2:
            if not cursor or levels[cursor - 1]:
                raise ValueError('Ambiguous source boundary')
            levels[cursor - 1] = int(token[1])
        elif han(token):
            cursor += 1
    if levels[-1]:
        raise ValueError('Unexpected final label')
    return text, levels[:-1]


def punctuation(normalized, expected):
    result = []
    for token in re.findall(r'[a-zü:]+[1-5]?|[.?!,;:]', normalized):
        if token[0].isalpha():
            result.append(0)
        elif result:
            result[-1] = 2
    if len(result) != expected + 1:
        raise ValueError('Cannot align normalized sentence')
    return result[:-1]


def score(gold, prediction, threshold):
    tp = sum(g >= threshold and p >= threshold for g,p in zip(gold, prediction, strict=True))
    fp = sum(g < threshold and p >= threshold for g,p in zip(gold, prediction, strict=True))
    fn = sum(g >= threshold and p < threshold for g,p in zip(gold, prediction, strict=True))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn)
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': round(precision, 5) if precision is not None else None,
            'recall': round(recall, 5), 'f1': round(2 * tp / (2 * tp + fp + fn), 5)}


def experiment(rows, frontend, stripped):
    inputs = [''.join(filter(han, text)) if stripped else text for text, _ in rows]
    payload = ''.join(json.dumps({'text': text},ensure_ascii=False) + '\n' for text in inputs)
    run = subprocess.run([EXE, YOMI], input=payload, stdout=subprocess.PIPE, encoding='utf8', check=True)
    references, explicit, proposed = [], [], []
    for text, (_, levels), line in zip(inputs, rows, run.stdout.splitlines(), strict=True):
        raw = json.loads(line)['breaks']
        yomi = [brk for ch, brk in zip(text, raw, strict=True) if han(ch)][:-1]
        stock = punctuation(frontend.normalize(text), len(levels))
        combined = [max(p, b) for p, b in zip(stock, yomi, strict=True)]
        references.extend(levels)
        explicit.extend(stock)
        proposed.extend(combined)
    return {'sentences': len(rows), 'gaps': len(references),
            'any_break': {'punctuation_only': score(references, explicit, 1),
                          'punctuation_plus_yomi': score(references, proposed, 1)},
            'phrase_or_stronger': {'punctuation_only': score(references, explicit, 2),
                                   'punctuation_plus_yomi': score(references, proposed, 2)}}


def main():
    verify(SOURCE, '748c4da10fb86af9ad2b634ac3ff0513668858fef0abd93a276758e0cb9f5891')
    verify(YOMI, '3b0047ca00e52fbb7b19c74f8d8ccabff23720aa92dfbd1479df695614a54003')
    rows = [decode(line) for line in SOURCE.read_text(encoding='utf8').splitlines()]
    frontend = Stock(ROOT.parent / 'neutts-mini-1')
    try:
        report = {'source_revision': PSP_REV, 'source_sha256': digest(SOURCE), 'script_sha256': digest(HERE / 'prosody.py'),
                  'original_punctuation': experiment(rows, frontend, False),
                  'all_punctuation_removed': experiment(rows, frontend, True)}
    finally:
        frontend.close()
    output = json.dumps(report, indent=2)
    (HERE / 'prosody-report.json').write_text(output + '\n', encoding='utf8')
    print(output)


if __name__ == '__main__':
    main()
