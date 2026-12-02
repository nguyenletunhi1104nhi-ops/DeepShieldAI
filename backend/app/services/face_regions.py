"""Experimental landmark ROIs from an existing square face crop; no model scores."""
import ast
import math

import cv2
import numpy as np


class RegionError(ValueError):
    pass


def values(value):
    return ast.literal_eval(value) if isinstance(value, str) else value


def _rectangle(points, width, height, aspect):
    center = np.mean(points, axis=0)
    width = max(width, height * aspect)
    height = width / aspect
    return [math.floor(center[0]-width/2), math.floor(center[1]-height/2),
            math.ceil(center[0]+width/2), math.ceil(center[1]+height/2)]


def extract_regions(rgb, metadata, minimum_native_short_side=8, minimum_retained_area=.8):
    """Return RGB eyes/mouth only when geometry and real-pixel bounds are valid.

    Landmark coordinates refer to the normalized VIDEO frame, not this PNG.
    Existing reflection padding is excluded from the region sampling bounds.
    Missing/invalid regions are explicit; no invented landmark or crop fallback.
    """
    if (not math.isfinite(minimum_native_short_side) or minimum_native_short_side <= 0 or
        not math.isfinite(minimum_retained_area) or not 0 < minimum_retained_area <= 1):
        raise RegionError('Invalid region quality limits')
    if rgb.dtype != np.uint8 or rgb.shape != (256,256,3):
        raise RegionError('Expected RGB uint8 square 256x256 crop')
    if int(metadata.get('faces_detected', 1)) != 1:
        raise RegionError('Exactly one detected face is required')
    try:
        points = np.asarray(values(metadata['landmarks_xy']), dtype=np.float64)
        box = np.asarray(values(metadata['crop_xyxy_unclipped']), dtype=np.float64)
        source = np.asarray(values(metadata['source_size_wh']), dtype=np.float64)
    except (KeyError, ValueError, TypeError, SyntaxError) as exc:
        raise RegionError('Missing or invalid square-crop landmark metadata') from exc
    if (points.shape != (5,2) or box.shape != (4,) or source.shape != (2,) or
        not all(np.isfinite(v).all() for v in (points,box,source)) or (source <= 0).any()):
        raise RegionError('Five finite landmarks and valid crop/source geometry required')
    side = box[2]-box[0]
    if side <= 0 or abs(side-(box[3]-box[1])) > 1e-6:
        raise RegionError('Only recorded square crops are supported')
    if (points < 0).any() or (points[:,0] >= source[0]).any() or (points[:,1] >= source[1]).any():
        raise RegionError('Landmarks outside real source pixels')
    eyes = points[:2]
    mouth = points[3:5]
    eye_vector = eyes[1]-eyes[0]
    distance = float(np.linalg.norm(eye_vector))
    if distance < 4 or eye_vector[0] <= 0 or mouth[1,0] <= mouth[0,0]:
        raise RegionError('Degenerate or reversed landmark geometry')
    angle = math.degrees(math.atan2(eye_vector[1],eye_vector[0]))
    if abs(angle) > 45 or np.linalg.norm(mouth[1]-mouth[0]) < 2:
        raise RegionError('Unsupported head roll or degenerate mouth')
    eye_center, mouth_center = eyes.mean(0), mouth.mean(0)
    if mouth_center[1] <= eye_center[1] or not eye_center[1]-distance*.2 <= points[2,1] <= mouth_center[1]+distance*.2:
        raise RegionError('Inconsistent eye/nose/mouth layout')
    scale = 256/side
    # Pixel-center mapping used by OpenCV resize.
    mapped = (points-box[:2]+.5)*scale-.5
    valid = [0,0,256,256]
    for axis in (0,1):
        if box[axis] < 0:
            valid[axis] = math.ceil((-box[axis]+2)*scale)
        if box[axis+2] > source[axis]:
            valid[axis+2] = math.floor((source[axis]-box[axis]-2)*scale)
    valid = [max(0,min(256,int(v))) for v in valid]
    d = distance*scale
    requests = {
        'eyes': (_rectangle(mapped[:2], 1.8*d, max(.8*d,abs(mapped[1,1]-mapped[0,1])+.6*d), 2.), (128,64)),
        'mouth': (_rectangle(mapped[3:5], 1.35*d, max(.9*d,abs(mapped[4,1]-mapped[3,1])+.6*d), 4/3), (128,96))}
    images, records = {}, {}
    for name, (requested, size) in requests.items():
        left, top = max(requested[0],valid[0]), max(requested[1],valid[1])
        right, bottom = min(requested[2],valid[2]), min(requested[3],valid[3])
        width, height = max(0,right-left), max(0,bottom-top)
        fraction = width*height/((requested[2]-requested[0])*(requested[3]-requested[1]))
        native_short = min(width,height)/scale
        status = ('INSUFFICIENT_REAL_PIXELS' if fraction < minimum_retained_area else
                  'LOW_NATIVE_RESOLUTION' if native_short < minimum_native_short_side else 'READY')
        records[name] = {'status':status,'requested_xyxy_on_face':requested,
                         'used_xyxy_on_face':[left,top,right,bottom], 'retained_area_fraction':fraction,
                         'native_short_side_pixels':native_short,'output_size_wh':list(size)}
        if status == 'READY':
            images[name] = cv2.resize(rgb[top:bottom,left:right],size,interpolation=cv2.INTER_CUBIC)
    return {'images':images, 'regions':records, 'landmarks_on_face':mapped.tolist(),
            'real_pixel_bounds_on_face':valid, 'head_roll_degrees':angle,
            'three_regions_ready':len(images)==2, 'model_scores':None}
