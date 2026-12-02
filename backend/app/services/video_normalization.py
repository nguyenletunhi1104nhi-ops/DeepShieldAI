"""Bounded local FFmpeg conversion for MOV/MP4 uploads; no shell execution."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

from .preprocessing import MediaError, validate_file


def ffmpeg_binary(name):
    configured = os.environ.get('DEEPSHIELD_FFMPEG')
    path = Path(configured).with_name(name + '.exe' if os.name == 'nt' else name) if configured else None
    found = str(path) if path and path.is_file() else shutil.which(name)
    if not found:
        raise MediaError('FFMPEG_UNAVAILABLE', 'Chưa cấu hình FFmpeg/FFprobe trên máy chủ.', 503)
    return found


def normalize_video(source, destination):
    source = validate_file(source, {'.mp4', '.mov'}, 50*1024*1024)
    with source.open('rb') as file:
        header = file.read(32)
    if header[4:8] != b'ftyp':
        raise MediaError('CONTENT_FORMAT_MISMATCH', 'Nội dung không phải MP4/MOV.', 415)
    try:
        probe = subprocess.run([ffmpeg_binary('ffprobe'), '-v', 'error', '-show_entries',
            'format=duration:stream=codec_type,width,height', '-of', 'json', str(source)],
            capture_output=True, timeout=15, check=True)
        info = json.loads(probe.stdout)
        duration = float(info['format']['duration'])
        videos = [s for s in info['streams'] if s['codec_type'] == 'video']
        if not videos:
            raise ValueError('no video')
        stream = videos[0]
        pixels = int(stream['width']) * int(stream['height'])
        if not math.isfinite(duration) or duration <= 0 or duration > 30.001:
            raise MediaError('VIDEO_TOO_LONG', 'Video phải có thời lượng không quá 30 giây.', 422)
        if pixels <= 0 or pixels > 25_000_000:
            raise MediaError('INVALID_RESOLUTION', 'Video vượt giới hạn độ phân giải.', 413)
        subprocess.run([ffmpeg_binary('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin',
            '-threads', '2', '-filter_threads', '1',
            '-i', str(source), '-map', '0:v:0', '-map', '0:a:0?', '-t', '30', '-vf',
            "scale=w='min(720,iw)':h='min(720,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,fps=24",
            '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-threads', '2', '-movflags', '+faststart', '-n', str(destination)],
            capture_output=True, timeout=60, check=True)
    except MediaError:
        Path(destination).unlink(missing_ok=True)
        raise
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError, KeyError,
            IndexError, TypeError) as exc:
        Path(destination).unlink(missing_ok=True)
        raise MediaError('VIDEO_DECODE_ERROR', 'Không thể giải mã/chuyển đổi video này.', 422) from exc
    return {'normalization': 'h264_24fps_max720_crf20', 'source_duration_seconds': duration}
