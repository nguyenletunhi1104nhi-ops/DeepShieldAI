import numpy as np
import pytest

from backend.app.services.crop_boundary import render_crop,CropBoundaryError
from backend.app.services.preprocessing import crop_face,Detection,PreprocessConfig


def test_reflection_reconstructs_existing_contract_exactly():
    bgr=np.arange(100*140*3,dtype=np.uint8).reshape(100,140,3)
    detection=Detection((10,0,40,60),.95)
    config=PreprocessConfig(size=256,interpolation='cubic')
    sample=crop_face(bgr,detection,config)
    actual,metadata=render_crop(bgr,sample.metadata['crop_xyxy_unclipped'],detection.bbox)
    np.testing.assert_array_equal(actual,sample.rgb)
    assert metadata['padding_tblr']==sample.metadata['padding_tblr']


def test_shift_preserves_visible_face_without_reflection():
    bgr=np.zeros((100,140,3),np.uint8)
    rgb,metadata=render_crop(bgr,[-12,-12,72,72],[10,0,40,60],mode='shift_inside')
    assert rgb.shape==(256,256,3)
    assert metadata['crop_xyxy_unclipped']==[0,0,84,84]
    assert metadata['padding_tblr']==[0,0,0,0]
    assert metadata['visible_face_retained_fraction']==1
    assert not metadata['context_reduced']


def test_interior_image_is_unchanged():
    bgr=np.arange(120*140*3,dtype=np.uint8).reshape(120,140,3)
    args=(bgr,[40,30,100,90],[50,40,30,35])
    old,_=render_crop(*args)
    new,metadata=render_crop(*args,mode='shift_inside')
    np.testing.assert_array_equal(old,new)
    assert metadata['shift_xy']==[0,0]


def test_reduce_context_only_when_face_still_fits():
    bgr=np.zeros((80,120,3),np.uint8)
    _,metadata=render_crop(bgr,[-10,-10,110,110],[30,10,50,60],mode='shift_inside')
    assert metadata['context_reduced'] and metadata['actual_side']==80
    assert metadata['visible_face_retained_fraction']==1
    with pytest.raises(CropBoundaryError,match='FACE_WOULD_BE_CUT'):
        render_crop(np.zeros((100,40,3),np.uint8),[-20,-20,100,100],[0,0,40,90],mode='shift_inside')


@pytest.mark.parametrize('box',[[0,0,0,0],[0,0,10,20],[0,float('nan'),20,20],[.5,0,20.5,20]])
def test_invalid_recorded_geometry_fails(box):
    with pytest.raises(CropBoundaryError):
        render_crop(np.zeros((30,30,3),np.uint8),box,[5,5,10,10],mode='shift_inside')
