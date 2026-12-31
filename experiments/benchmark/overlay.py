"""Frozen CPP policy applied to all characters without a target index or labels."""
import json
import subprocess
import sys

from run import EXE, PUNCT, ROOT, SYLLABLE, YOMI, Stock, canonical, han, verify

CONFIDENCE = 0.80


def apply_overlay(text, normalized, prediction):
    """Return one canonical lexical reading per source char (None for punctuation).

    A None result at the sentence level means the unmodified NeuTTS path should
    handle the whole utterance. The result contains pre-sandhi pinyin units and
    must not be sent as ordinary written text to neutts_normalise again.
    """
    if not all(han(ch) or ch in PUNCT for ch in text):
        return None
    tokens = [word.strip(',.!?;:"\'') for word in normalized.split()]
    syllables = [word for word in tokens if word]
    if len(syllables) != sum(map(han, text)) or not all(map(SYLLABLE.fullmatch, syllables)):
        return None
    originals = iter(syllables)
    readings = []
    for char, merged, raw, confidence in zip(text, prediction['readings'], prediction['neural'],
                                             prediction['confidence'], strict=True):
        if not han(char):
            readings.append(None)
            continue
        base = canonical(next(originals))
        use_yomi = raw and confidence >= CONFIDENCE and merged and base
        readings.append(canonical(merged) if use_yomi else base)
    return readings


def main():
    verify(YOMI, '3b0047ca00e52fbb7b19c74f8d8ccabff23720aa92dfbd1479df695614a54003')
    frontend = Stock(ROOT.parent / 'neutts-mini-1')
    try:
        with subprocess.Popen([EXE, YOMI], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              encoding='utf8') as worker:
            for line in sys.stdin:
                text = json.loads(line)['text']
                normalized = frontend.normalize(text)
                worker.stdin.write(json.dumps({'text': text}, ensure_ascii=False) + '\n')
                worker.stdin.flush()
                prediction = json.loads(worker.stdout.readline())
                readings = apply_overlay(text, normalized, prediction)
                print(json.dumps({'normalized': normalized, 'overlay': readings}, ensure_ascii=False), flush=True)
            worker.stdin.close()
            if worker.wait():
                raise RuntimeError('Yomi process exited with errors')
    finally:
        frontend.close()


if __name__ == '__main__':
    main()
