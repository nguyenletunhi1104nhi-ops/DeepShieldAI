import hashlib
from types import SimpleNamespace

import numpy as np
from PIL import Image

from backend.app.services.image_io import write_image
from backend.app.services import face_detector


def test_unicode_png_export_roundtrips_without_changing_pixels(tmp_path):
    path=tmp_path/'thư mục có dấu'/'khuôn mặt.png'
    path.parent.mkdir()
    pixels=np.arange(12*16*3,dtype=np.uint8).reshape(12,16,3)
    assert write_image(path,pixels)
    with Image.open(path) as image:restored=np.asarray(image.convert('RGB'))
    np.testing.assert_array_equal(restored,pixels[:,:,::-1])


def test_yunet_loads_verified_model_bytes_instead_of_native_unicode_path(tmp_path,monkeypatch):
    path=tmp_path/'mô hình.onnx';payload=b'test model buffer';path.write_bytes(payload)
    monkeypatch.setattr(face_detector,'MODEL_SHA256',hashlib.sha256(payload).hexdigest())
    created=object();calls=[]
    def create(framework,weights,config,size,*args):
        calls.append(framework)
        assert framework=='onnx' and weights.tobytes()==payload and config.size==0 and size==(320,320)
        return created
    monkeypatch.setattr(face_detector.cv2,'FaceDetectorYN',SimpleNamespace(create=create))
    detector=face_detector.YuNetDetector(path)
    assert detector._detector is created and calls==['onnx']
