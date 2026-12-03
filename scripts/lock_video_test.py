"""Audit identity-disjoint unseen test and create an exclusive immutable-hash lock."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.video_evaluation import read_rows,audit_split
from backend.evaluation_protocol import references,write_lock


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--development',type=Path,action='append',required=True)
    parser.add_argument('--observed',type=Path,action='append',default=[])
    parser.add_argument('--attestation',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a new output; never overwrite a test lock')
    audit=audit_split(read_rows(args.manifest),[r for p in args.development for r in read_rows(p)],
        json.loads(args.attestation.read_text(encoding='utf-8')),
        [r for p in args.observed for r in read_rows(p)])
    args.output.mkdir(parents=True)
    (args.output/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    if audit['eligible_for_declared_separate_test']:
        write_lock(args.output/'test-lock.json',references(args.manifest,args.development,args.observed,args.attestation),audit)
        status='LOCKED'
    else:status='NOT_LOCKED'
    print(json.dumps({'status':status,'reasons':audit['reasons']}))


if __name__=='__main__':main()
