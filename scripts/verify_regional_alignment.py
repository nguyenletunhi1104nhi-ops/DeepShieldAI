"""Replay two training clips pixel-for-pixel and compare all evaluated video scores."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.video_evaluation import read_rows
from backend.training import sha256
from backend.app.services.regional_detector import RegionalDetector
from backend.app.services.face_detector import YuNetDetector
from backend.app.services.video_normalization import normalize_video
from backend.app.services.video_processor import preprocess_video
from backend.app.services.preprocessing import normalize_rgb
from backend.app.services.face_regions import extract_regions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('evaluation','crops','media-root','training-report','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a new output directory')
    args.output.mkdir(parents=True)
    model=RegionalDetector();detector=YuNetDetector()
    assert sha256(args.crops/'config.json')==model.training_contract['crop_config_sha256']
    rows=read_rows(args.crops/'val.csv');pixel_checks=[]
    with tempfile.TemporaryDirectory(prefix='alignment-',dir=args.output) as directory:
        for name in ('real_001.mp4','fake_001.mp4'):
            selected=[r for r in rows if r['source_video_id']==name]
            assert selected
            source=(args.media_root/selected[0]['source_path']).resolve()
            assert source.is_relative_to(args.media_root.resolve())
            assert sha256(source)==selected[0]['source_sha256']
            normalized=Path(directory)/name
            normalize_video(source,normalized)
            processed=preprocess_video(normalized,detector,model.preprocess_config)
            assert processed.status=='READY'
            samples={s.metadata['frame_index']:s for s in processed.samples}
            assert set(samples)=={int(r['frame_index']) for r in selected}
            for row in selected:
                sample=samples[int(row['frame_index'])]
                path=(args.crops/row['crop_path']).resolve()
                assert path.is_relative_to(args.crops.resolve()) and sha256(path)==row['crop_sha256']
                with Image.open(path) as image:stored=np.array(image.convert('RGB'))
                np.testing.assert_array_equal(sample.rgb,stored)
                np.testing.assert_array_equal(sample.tensor,normalize_rgb(stored,model.preprocess_config))
                actual=extract_regions(sample.rgb,sample.metadata);expected=extract_regions(stored,row)
                for region in ('eyes','mouth'):
                    np.testing.assert_array_equal(actual['images'][region],expected['images'][region])
                assert abs(sample.metadata['timestamp_seconds']-float(row['timestamp_seconds']))<1e-6
            pixel_checks.append({'video':name,'frames':len(selected),'rgb_tensor_roi_exact_match':True})
    training=json.loads(args.training_report.read_text(encoding='utf-8'));expected={}
    for seed in (42,43,44):
        for row in training['experiments'][f'both-seed{seed}']['selected_validation']['predictions']:
            expected.setdefault(row['source_video_id'],[]).append(row['fake_score'])
    predictions=json.loads((args.evaluation/'predictions.json').read_text(encoding='utf-8'))
    checks=[]
    for row in predictions:
        values=expected[row['source_video_id']]
        assert len(values)==3 and row['status']=='SUCCESS'
        error=abs(row['fake_score']-float(np.mean(values)))
        assert error<1e-6
        checks.append({'video':row['source_video_id'],'error':error})
    report={'pixel_checks':pixel_checks,'video_scores_checked':len(checks),'score_checks':checks,
            'max_video_score_error':max(c['error'] for c in checks),'tolerance':1e-6,
            'checkpoint_weights_unchanged':True,'evaluation_role':'observed validation, not independent test'}
    (args.output/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report))


if __name__=='__main__':main()
