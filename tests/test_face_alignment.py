from dataclasses import replace
import cv2
import numpy as np
import pytest
from backend.app.services.face_alignment import AlignmentError, align_face, similarity_matrix, target_landmarks
from backend.app.services.preprocessing import Detection, PreprocessConfig, process_frame


def test_similarity_recovers_known_rotation_scale_translation():
    points = target_landmarks(256)
    angle = .23
    rotation = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    linear = 1.4*rotation
    source = points @ linear.T + np.array([25., -12.])
    matrix = similarity_matrix(source,points)
    np.testing.assert_allclose(source @ matrix[:,:2].T + matrix[:,2],points,atol=1e-9)
    assert np.linalg.det(matrix[:,:2]) > 0


def test_template_margin_and_scaling():
    normal = target_landmarks(256,1)
    expanded = target_landmarks(256,1.3)
    np.testing.assert_allclose(expanded-128,(normal-128)/1.3)
    np.testing.assert_allclose(target_landmarks(128),target_landmarks(256)/2)


@pytest.mark.parametrize('points',[[],[(0,0)]*5,[(i,i) for i in range(5)],
    [(float('nan'),0)]*5])
def test_invalid_geometry_is_rejected(points):
    with pytest.raises(AlignmentError):
        similarity_matrix(points,target_landmarks(256))


def test_alignment_inverse_and_tensor_contract():
    landmarks=target_landmarks(256)
    detection=Detection((40,40,170,170),.99,tuple(map(tuple,landmarks)))
    image=np.zeros((256,256,3),np.uint8)
    image[:,:,2]=255
    class Detector:
        def detect(self,bgr): return [detection]
    sample,record=process_frame(image,Detector(),PreprocessConfig(size=256,alignment='yunet_5pt'))
    assert sample.tensor.shape==(3,256,256) and sample.tensor.dtype==np.float32
    np.testing.assert_allclose(sample.tensor[0],1)
    np.testing.assert_allclose(sample.tensor[2],-1)
    forward=np.vstack([record['source_to_output_affine'],[0,0,1]])
    inverse=np.vstack([record['output_to_source_affine'],[0,0,1]])
    np.testing.assert_allclose(forward@inverse,np.eye(3),atol=1e-10)
    assert 'crop_xyxy_clipped' not in record  # aligned geometry must not pretend to be a square crop


def test_missing_landmarks_does_not_silently_fallback():
    class Detector:
        def detect(self,bgr): return [Detection((5,5,40,40),.99)]
    image=np.zeros((80,80,3),np.uint8)
    square,_=process_frame(image,Detector(),PreprocessConfig())
    assert square is not None
    aligned,record=process_frame(image,Detector(),PreprocessConfig(alignment='yunet_5pt'))
    assert aligned is None and record['status']=='INVALID_LANDMARKS'
    assert any('ALIGNMENT_FAILED' in w for w in record['warnings'])


def test_invalid_config_and_reflection_order():
    with pytest.raises(ValueError): PreprocessConfig(alignment='unknown')
    with pytest.raises(ValueError): PreprocessConfig(alignment_scale=float('nan'))
    points=target_landmarks(256)[[1,0,2,4,3]]
    with pytest.raises(AlignmentError):
        align_face(np.zeros((256,256,3),np.uint8),Detection((0,0,256,256),.99,tuple(map(tuple,points))),256)


def test_image_alignment_failure_never_calls_classifier(tmp_path):
    from PIL import Image
    from backend.app.services.deepfake_detector import MODEL_CONFIG, predict_image
    path=tmp_path/'face.png'
    Image.new('RGB',(80,80),'white').save(path)
    class Detector:
        def detect(self,bgr): return [Detection((5,5,40,40),.99)]
    class Classifier:
        preprocess_config=replace(MODEL_CONFIG,alignment='yunet_5pt')
        model_version='test'
        def predict_batch(self,batch): raise AssertionError('Must not infer on failed alignment')
    result=predict_image(path,Detector(),Classifier())
    assert result['label'] is None and result['fake_score'] is None
    assert result['preprocessing_status']=='INVALID_LANDMARKS'
    assert 'reason' in result
