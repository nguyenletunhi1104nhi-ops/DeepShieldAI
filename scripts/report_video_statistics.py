"""Re-report recorded predictions; never manufacture an independent test designation."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.video_evaluation import read_rows,videos,identity_complete
from backend.evaluation_statistics import connected_groups,evaluate_statistics,assess_acceptance
from backend.evaluation_protocol import PROTOCOL
from backend.training import sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a new output; do not overwrite evaluation evidence')
    rows=json.loads(args.predictions.read_text(encoding='utf-8'))
    manifest=videos(read_rows(args.manifest))
    by_id={r['source_video_id']:r for r in manifest}
    if {r['source_video_id'] for r in rows}!=by_id.keys():raise ValueError('Must account for every manifest video')
    if any(int(by_id[r['source_video_id']]['label'])!=r['source_label'] for r in rows):raise ValueError('Source labels differ')
    protocol=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    statistics=evaluate_statistics(rows,connected_groups(manifest),**{
        k:protocol['bootstrap'][k] for k in ('repetitions','seed')})
    report={'purpose':'RECORDED_DEVELOPMENT_DIAGNOSTIC_NOT_INDEPENDENT_TEST',
        'predictions_sha256':sha256(args.predictions),'manifest_sha256':sha256(args.manifest),
        'protocol_sha256':sha256(PROTOCOL),'accepted_protocol':protocol,'statistics':statistics,
        'reviewed_identity_fields_complete':all(identity_complete(r) for r in manifest),
        'acceptance':assess_acceptance(statistics,protocol,separate_test=False),
        'independent_test_performed':False,'model_scoring_performed':False,'production_updated':False}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'statistics':statistics,'acceptance':report['acceptance']}))


if __name__=='__main__':main()
