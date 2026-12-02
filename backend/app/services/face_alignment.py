"""Five-point similarity alignment, using DeepfakeBench v1.0.1 target geometry.

YuNet points differ from the dlib eye/lip points used by the original training
pipeline. This is an explicit experimental variant, not an exact reproduction.
"""
import cv2
import numpy as np


class AlignmentError(ValueError):
    pass


def target_landmarks(size, margin_scale=1.3):
    # Reference: DeepfakeBench v1.0.1 preprocessing/preprocess.py lines 112–155.
    points = np.array([[30.2946, 51.6963], [65.5318, 51.5014], [48.0252, 71.7366],
                       [33.5493, 92.3655], [62.7299, 92.2041]], dtype=np.float64)
    points[:, 0] += 8.0
    return (points * (size / 112.0) + size * (margin_scale-1) / 2) / margin_scale


def similarity_matrix(source, target):
    """Least-squares similarity; allow rotation/uniform scaling, never reflection."""
    source, target = np.asarray(source, np.float64), np.asarray(target, np.float64)
    if source.shape != (5, 2) or target.shape != (5, 2) or not (
            np.isfinite(source).all() and np.isfinite(target).all()):
        raise AlignmentError('Five finite two-dimensional landmarks are required')
    x, y = source-source.mean(axis=0), target-target.mean(axis=0)
    variance = np.sum(x*x) / len(x)
    if variance < 1e-6 or np.linalg.matrix_rank(x) < 2:
        raise AlignmentError('Landmarks are degenerate')
    u, singular, vt = np.linalg.svd(y.T @ x / len(x))
    signs = np.array([1., 1. if np.linalg.det(u @ vt) > 0 else -1.])
    rotation = (u * signs) @ vt
    scale = np.sum(singular * signs) / variance
    if not np.isfinite(scale) or scale <= 0:
        raise AlignmentError('Invalid similarity scale')
    linear = scale * rotation
    translation = target.mean(axis=0) - linear @ source.mean(axis=0)
    return np.column_stack((linear, translation))


def align_face(bgr, detection, size, margin_scale=1.3):
    points = np.asarray(detection.landmarks, dtype=np.float64)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        raise AlignmentError('Missing/invalid YuNet landmarks')
    # YuNet: subject's right eye, left eye, nose, right mouth, left mouth.
    # This corresponds to image-left to image-right on an upright frontal face.
    if points[0,0] >= points[1,0] or points[3,0] >= points[4,0] or (
            points[3:5,1].mean() <= points[:2,1].mean()):
        raise AlignmentError('Unsupported landmark orientation/order')
    target = target_landmarks(size, margin_scale)
    matrix = similarity_matrix(points, target)
    fitted = points @ matrix[:,:2].T + matrix[:,2]
    rmse = float(np.sqrt(np.mean(np.sum((fitted-target)**2,axis=1))))
    if rmse > size*.15:
        raise AlignmentError('Landmarks do not fit the reference face geometry')
    # Match upstream warpAffine interpolation and constant black border.
    aligned = cv2.warpAffine(bgr, matrix, (size, size), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.warpAffine(np.full(bgr.shape[:2],255,np.uint8), matrix, (size,size),
                           flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    return aligned, {
        'alignment_mode': 'yunet_5pt', 'alignment_template': 'deepfakebench-v1.0.1-5pt',
        'alignment_scale': margin_scale, 'alignment_rmse_pixels': round(rmse,4),
        'source_to_output_affine': matrix.tolist(),
        'output_to_source_affine': cv2.invertAffineTransform(matrix).tolist(),
        'alignment_border_fraction': round(float(np.mean(valid==0)),4),
        'warnings': ['YUNET_LANDMARKS_DIFFER_FROM_DLIB_TRAINING_POINTS'],
    }
