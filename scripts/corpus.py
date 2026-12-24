from pathlib import Path
from collections import Counter
import gzip
import hashlib
import urllib.request

HASH = dict(de='726e39b2fa9eb9ffb6dc763fb35a179f80fae06ffc5d28b6ace5faa883de28a6',
            en='d79cfa999dd4c51d2cb42499b6796d5a882c3a8a961923c25a898c90f8bbd56f')


def corpus():
    texts = []
    for lang in ('en', 'de'):
        path = Path('.local', f'train.{lang}.gz')
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            urllib.request.urlretrieve('https://raw.githubusercontent.com/multi30k/dataset/master/data/task1/raw/' + path.name, path)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == HASH[lang]
        texts.append(gzip.open(path, 'rt', encoding='utf8').read().splitlines())
    words = [w for a, b in zip(*texts, strict=True) for w in (a+' <de> '+b+' <en>').lower().split()]
    vocab = {w:i+1 for i, (w, _) in enumerate(Counter(words).most_common(12287))}
    return [vocab.get(w, 0) for w in words]


if __name__ == '__main__':
    print(len(corpus()))
