"""Capture registered core illustrations on an independent fifth CARLA port."""
import argparse
import os
import subprocess
import sys
from course_successor_learning.common import ROOT, read, write, sha
from .core_data import BASE
from .core_execute import configure
from .demos import register, execute


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--one')
    parser.add_argument('--runtime', choices=['start', 'stop'])
    args = parser.parse_args()
    runtime = configure(4)
    if args.runtime == 'stop':
        runtime.stop()
        return
    assert read(BASE / 'CORE_COLLECTION_COMPLETE.json')['complete']
    if args.runtime == 'start':
        runtime.start()
        return
    if args.one:
        execute(args.one)
        return
    sources = register()['source_tags']
    receipt = dict(source_sha256=sha(__file__), port=29750, slot=4,
        sources=sources, selection_sha256=sha(BASE / 'DEMO_REGISTRATION.json'),
        scope='Scheduling only. Core illustrations on a separate owned port while learner-state processing proceeds; excludes all scored assignments.')
    path = BASE / 'DEMO_SPARE_SCHEDULING.json'
    if path.exists():
        assert read(path) == receipt
    else:
        write(path, receipt)
    command = [str(ROOT / '.venv/bin/python'), '-u', '-m', __package__ + '.demos_spare']
    try:
        for source in sources:
            if (BASE / 'runs' / ('demo_' + source) / 'DEMO_VERIFICATION.json').exists():
                continue
            with (BASE / 'logs/demo_spare_capture.log').open('a') as log:
                for operation in ['stop', 'start']:
                    subprocess.run(command + ['--runtime', operation], stdout=log, stderr=subprocess.STDOUT, check=True)
                subprocess.run(command + ['--one', source], stdout=log, stderr=subprocess.STDOUT, check=True)
            print('CAPTURED', source, flush=True)
    finally:
        runtime.stop()
    assert all(read(BASE / 'runs' / ('demo_' + source) / 'DEMO_VERIFICATION.json')['repeat_pass'] for source in sources)
    print('COMPLETE six registered core demonstrations', flush=True)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
