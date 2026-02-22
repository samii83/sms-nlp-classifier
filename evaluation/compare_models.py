import json
from pathlib import Path


def load_metrics(path):
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text())


def main():
    base = Path(__file__).parent.parent / 'models_saved'
    models = {
        'tfidf': base / 'tfidf_metrics.json',
        'cnn': base / 'cnn_metrics.json',
        'bert': base / 'bert_metrics.json'
    }
    results = {}
    for k, p in models.items():
        m = load_metrics(p)
        results[k] = m

    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
