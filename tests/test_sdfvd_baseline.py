from PIL import Image
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.app.services.deepfake_detector import MODEL_CONFIG
from backend.app.services.preprocessing import FaceSample, PreprocessResult
from scripts import baseline_sdfvd as module


def test_summary_keeps_abstentions_and_errors_in_input_denominator():
    rows = [
        {'source_label': 0, 'status': 'SUCCESS', 'label': 'REAL', 'fake_score': .1, 'binary_label': 'REAL'},
        {'source_label': 0, 'status': 'SUCCESS', 'label': 'FAKE', 'fake_score': .9, 'binary_label': 'FAKE'},
        {'source_label': 0, 'status': 'INSUFFICIENT_DATA', 'label': None},
        {'source_label': 1, 'status': 'SUCCESS', 'label': 'UNCERTAIN', 'fake_score': .4, 'binary_label': 'REAL'},
        {'source_label': 1, 'status': 'SUCCESS', 'label': 'REAL', 'fake_score': .1, 'binary_label': 'REAL'},
        {'source_label': 1, 'status': 'ERROR', 'label': None}]
    for row in rows: row['wall_seconds'] = 1.
    summary = module.summarize(rows)
    assert summary['total_videos'] == 6 and summary['scored_videos'] == 4
    assert summary['binary_accuracy_scored_only'] == .25
    assert summary['confident_coverage_all_inputs'] == .5
    assert summary['decisions_by_source_label']['FAKE'] == {'UNCERTAIN': 1, 'REAL': 1, 'ERROR': 1}
    assert summary['binary_confusion_matrix_scored_only_threshold_0_5'] == {'tn': 1, 'fp': 1, 'fn': 2, 'tp': 0}
    assert module.summarize([])['binary_accuracy_scored_only'] is None


def test_exports_exact_scored_rgb_and_preserves_source_labels(tmp_path, monkeypatch):
    source = tmp_path / 'clip.mp4'; source.write_bytes(b'fixture')
    output = tmp_path / 'output'; output.mkdir()
    row = {'id': 'sdfvd_fixture.mp4', 'label': '1', 'path': 'clip.mp4',
           'sha256': module.digest_file(source), 'source': 'fixture',
           'candidate_pair_id': 'pair', 'group_id': 'whole_source', 'split': 'external_candidate_holdout'}
    rgb = np.full((256,256,3), [200,50,10], dtype=np.uint8)
    record = {'frame_index': 0, 'timestamp_seconds': 0., 'faces_detected': 1, 'status': 'READY'}
    tensor = np.ascontiguousarray(((rgb.astype(np.float32)/255-.5)/.5).transpose(2,0,1))
    item = PreprocessResult('video','READY',[FaceSample(rgb,tensor,record)],[record],
                            frames_sampled=1, frames_expected=1)
    monkeypatch.setattr(module,'normalize_video',lambda *args:{'normalization':'fixture'})
    monkeypatch.setattr(module,'preprocess_video',lambda *args:item)
    class Classifier:
        preprocess_config = MODEL_CONFIG
        model_version = 'fixture'
        def predict_batch(self,batch):
            np.testing.assert_array_equal(batch[0],tensor)
            return np.array([.8],np.float32)
    prediction, frames, crops = module.evaluate(row,tmp_path.resolve(),output,None,Classifier())
    assert prediction['label']=='FAKE' and len(crops)==1
    assert crops[0]['source_label']==1 and not crops[0]['training_allowed']
    saved=np.asarray(Image.open(output/crops[0]['crop_path']).convert('RGB'))
    np.testing.assert_array_equal(saved,rgb)
    source.write_bytes(b'changed')
    failed, frames, crops = module.evaluate(row,tmp_path.resolve(),output,None,Classifier())
    assert failed['status']=='ERROR' and failed['fake_score'] is None and not crops


def test_crop_export_error_clears_previously_computed_scores(tmp_path, monkeypatch):
    source=tmp_path/'clip.mp4'; source.write_bytes(b'fixture')
    output=tmp_path/'out'; output.mkdir()
    row={'id':'sdfvd_fixture.mp4','label':'1','path':'clip.mp4','sha256':module.digest_file(source),
         'source':'fixture','candidate_pair_id':'pair','group_id':'whole_source','split':'external_candidate_holdout'}
    record={'frame_index':0,'timestamp_seconds':0.,'faces_detected':1,'status':'READY'}
    item=PreprocessResult('video','READY',[FaceSample(np.zeros((256,256,3),np.uint8),
        np.zeros((3,256,256),np.float32),record)],[record],frames_sampled=1,frames_expected=1)
    monkeypatch.setattr(module,'normalize_video',lambda *args:{'normalization':'fixture'})
    monkeypatch.setattr(module,'preprocess_video',lambda *args:item)
    monkeypatch.setattr(module,'write_image',lambda *args:False)
    class Classifier:
        preprocess_config=MODEL_CONFIG
        model_version='fixture'
        def predict_batch(self,batch): return np.array([.9],np.float32)
    prediction,frames,crops=module.evaluate(row,tmp_path.resolve(),output,None,Classifier())
    assert prediction['status']=='ERROR' and prediction['fake_score'] is None
    assert prediction['max_fake_score'] is None and prediction['risk_level'] is None
    assert all(r['fake_score'] is None for r in prediction['frame_scores'])
