"""Add prospectively fixed pre/post illustrations to the original core demos."""
import argparse
import copy
import json
import os
import subprocess
import sys
from course_successor_learning.common import ROOT, read, write, sha, trace
from .core_data import BASE
from .core_execute import configure
from . import demos


def register():
    original = demos.register()
    extra = [phase + '_v2_student_cf00_' + corridor + '_equal_label_causal_seed17'
             for phase in ['pretest', 'posttest'] for corridor in ['occupied', 'open']]
    path = BASE / 'EXTENSION_DEMO_REGISTRATION.json'
    value = dict(source_sha256=sha(__file__), core_registration_sha256=sha(BASE / 'DEMO_REGISTRATION.json'),
        additional_source_tags=extra, selection='Same first registered group and seed 17, equal-label arm, both corridors, both pre/post phases.',
        role='Illustration only, excluded from scored assignments. Additional cases fixed before any pre/post TEST execution.',
        capture='Native Epic 1920x1080, three synchronized views, 25 fps, complete 28 seconds.',
        checks='Full control replay, trajectory/recovery repeat comparison and complete media decoding.')
    if path.exists():
        assert read(path) == value
    else:
        assert not list((BASE / 'runs').glob('pretest_v2_*/student_provenance.json'))
        assert not list((BASE / 'runs').glob('posttest_v2_*/student_provenance.json'))
        write(path, value)
    return original['source_tags'] + extra


def execute(source):
    assert source in register()
    if source in demos.register()['source_tags']:
        demos.execute(source)
        return
    from .physical_v2 import verify, execute as run
    from course_transfer import data as matching
    phase = source.split('_v2_')[0]
    verify(phase)
    parent = BASE / 'runs' / source
    assert (parent / 'student_provenance.json').exists()
    job = copy.deepcopy(read(parent / 'job.json')['job'])
    job.update(capture=True, tag='demo_' + source,
               demonstration=dict(source_tag=source, source_reference_sha256=sha(parent / 'reference.json'), scored=False))
    out = BASE / 'runs' / job['tag']
    if (out / 'DEMO_VERIFICATION.json').exists():
        return
    run(job)
    matching.CONFIG = ROOT / 'configs/course_successor_learning/stage2_v1.json'
    alignment = matching.match(trace(out), trace(parent), 27.98)
    reference = read(out / 'reference.json')
    original = read(parent / 'reference.json')
    media = {}
    for view in ['dashcam', 'overhead', 'conflict']:
        path = out / (view + '.mp4')
        info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height,nb_frames,r_frame_rate:format=duration', '-of', 'json', str(path)], text=True))
        stream = info['streams'][0]
        assert (stream['width'], stream['height'], int(stream['nb_frames'])) == (1920, 1080, 700)
        assert abs(float(info['format']['duration']) - 28.) < .05
        media[view] = dict(sha256=sha(path), metadata=info)
    difference = abs(reference['margin'] - original['margin'])
    write(out / 'DEMO_VERIFICATION.json', dict(source=source, alignment=alignment,
        same_status=reference['status'] == original['status'], margin_difference=difference,
        repeat_pass=bool(alignment['matched'] and reference['status'] == original['status'] and difference <= .02),
        media=media, scope='Registered illustrative rerun; excluded from scientific outcome counts.'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--register', action='store_true')
    parser.add_argument('--one')
    parser.add_argument('--runtime', choices=['start', 'stop'])
    args = parser.parse_args()
    if args.register:
        register()
        return
    runtime = configure(2)
    if args.runtime == 'stop':
        runtime.stop()
        return
    assert (BASE / 'RESULTS_V2.json').exists(), 'Wait for scored campaign completion before reusing its slots'
    if args.runtime == 'start':
        runtime.start()
        return
    if args.one:
        execute(args.one)
        return
    command = [str(ROOT / '.venv/bin/python'), '-u', '-m', __package__ + '.demos_v2']
    try:
        for source in register():
            if (BASE / 'runs' / ('demo_' + source) / 'DEMO_VERIFICATION.json').exists():
                continue
            with (BASE / 'DEMO_CAPTURE_V2.log').open('a') as log:
                for operation in ['stop', 'start']:
                    subprocess.run(command + ['--runtime', operation], stdout=log, stderr=subprocess.STDOUT, check=True)
                subprocess.run(command + ['--one', source], stdout=log, stderr=subprocess.STDOUT, check=True)
            print('CAPTURED', source, flush=True)
    finally:
        runtime.stop()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
