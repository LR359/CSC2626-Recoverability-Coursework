"""Traceable browser-compatible delivery copies; native captures stay untouched."""
import json
import shutil
import subprocess
from course_successor_learning.common import read, write, sha


def prepare(source, destination, compact=False):
    source_hash = sha(source)
    mode = 'H.264 CRF 26 medium, original resolution and frame cadence' if compact else 'Unmodified native capture'
    receipt_path = destination.with_suffix('.json')
    if destination.exists() and receipt_path.exists():
        old = read(receipt_path)
        if old['source_sha256'] == source_hash and old['mode'] == mode and old['sha256'] == sha(destination):
            return old
    temporary = destination.with_name(destination.stem + '.building.mp4')
    if compact:
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(source), '-an',
                        '-c:v', 'libx264', '-preset', 'medium', '-crf', '26', '-threads', '4',
                        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temporary)], check=True)
    else:
        shutil.copy2(source, temporary)
    info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames',
        '-select_streams', 'v:0', '-show_entries',
        'stream=width,height,r_frame_rate,nb_read_frames:format=duration', '-of', 'json', str(temporary)], text=True))
    stream = info['streams'][0]
    assert (stream['width'], stream['height'], stream['r_frame_rate'], int(stream['nb_read_frames'])) == (1920, 1080, '25/1', 700)
    assert abs(float(info['format']['duration']) - 28.) < .05
    subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(temporary), '-f', 'null', '-'], check=True)
    temporary.replace(destination)
    receipt = dict(source_sha256=source_hash, sha256=sha(destination), mode=mode,
                   bytes=destination.stat().st_size, metadata=info, decode='PASS',
                   scope='Delivery encoding only; scientific traces and original native-camera verification are unchanged.')
    write(receipt_path, receipt)
    return receipt
