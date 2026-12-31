"""Install the pinned public files together with your authorized local Mini 1 decoder."""
import argparse
from pathlib import Path
import shutil
import tempfile

from huggingface_hub import hf_hub_download
from speak import DECODER, RELEASE, ROOT, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--decoder', type=Path, required=True, help='Existing authorized Q8 decoder file')
    parser.add_argument('--models', type=Path, default=ROOT / 'models')
    args = parser.parse_args()
    verify(args.decoder, RELEASE['sha256'][DECODER])
    target = args.models.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        for name, expected in RELEASE['sha256'].items():
            verify(target / name, expected)
        print('Local model files already verified.')
        return
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        stage = Path(work) / 'bundle'
        for name, expected in RELEASE['sha256'].items():
            if name == DECODER:
                source = args.decoder
            else:
                source = hf_hub_download(RELEASE['repo'], name, revision=RELEASE['revision'])
            path = stage / name
            path.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source, path)
            verify(path, expected)
        stage.rename(target)
    print('Verified model files installed.')


if __name__ == '__main__':
    main()
