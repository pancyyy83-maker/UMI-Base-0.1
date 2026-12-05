"""Answer a fresh randomized-cast problem with a released round-three checkpoint."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import batch_predict, load_model
from project import Examples, codec
from train import precision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--cast', required=True, help='Four printed pairs, e.g. "2 Rosa, 0 Ada, 3 Finn, 1 Lea"')
    parser.add_argument('--question', required=True, help='For example "Number of Ada?" or "First actor?"')
    parser.add_argument('--story', help='Optional complete English event including its punctuation')
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    args = parser.parse_args()
    precision()
    text = 'Cast: '+args.cast.rstrip('.')+'.\n'
    if args.story:
        text += 'Story: '+args.story+'\n'
    text += args.question+' 0-3 cast='
    model, arm = load_model(args.checkpoint,args.device)
    data = Examples([{'id':'user','prompt':text}],codec(),args.device)
    p, mass, top = batch_predict(model,arm,data,[0])
    print(json.dumps({'prompt':text,'digit':max(range(4),key=p[0].__getitem__), 'four_probabilities':p[0],
                      'full_vocab_digit_mass':mass[0],'unrestricted_token':top[0]},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
