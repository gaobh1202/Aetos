"""Validate a complete recorded assembly/handover episode without Isaac Sim."""
import argparse
import json
from aetos_multiam.tasks.demo_dataset import load_and_validate

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode')
    args=parser.parse_args()
    meta,arrays=load_and_validate(args.episode)
    print(json.dumps(dict(task=meta['task'],samples=len(arrays['t']),
                         duration_s=float(arrays['t'][-1]),endpoint=meta.get('endpoint'),valid=True),indent=2))
