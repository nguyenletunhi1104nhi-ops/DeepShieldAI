from dataclasses import replace
import cv2
import numpy as np
import pytest
from backend.app.services.deepfake_detector import MODEL_CONFIG
from backend.app.services.preprocessing import Detection
from backend.app.services.video_processor import preprocess_video


def test_two_fps_covers_same_timeline_with_half_second_samples(tmp_path):
    path=tmp_path/'clip.mp4'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),24,(96,96))
    assert writer.isOpened()
    for _ in range(96):writer.write(np.full((96,96,3),100,np.uint8))
    writer.release()
    class Detector:
        def detect(self,bgr):return [Detection((20,20,50,50),.99)]
    one=preprocess_video(path,Detector(),replace(MODEL_CONFIG,sample_fps=1,max_frames=30))
    two=preprocess_video(path,Detector(),replace(MODEL_CONFIG,sample_fps=2,max_frames=60))
    assert one.frames_expected==4 and two.frames_expected==8
    assert [r['frame_index'] for r in one.records]==[0,24,48,72]
    assert [r['frame_index'] for r in two.records]==[0,12,24,36,48,60,72,84]
    assert two.records[-1]['timestamp_seconds']==pytest.approx(3.5,abs=.05)
