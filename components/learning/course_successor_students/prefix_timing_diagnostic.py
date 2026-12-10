"""Audit the physical meaning of the registered early second-decision time."""
import collections
import gzip
import json
from course_successor_learning.common import read, write, sha
from .core_data import BASE


def main():
    jobs = read(BASE / 'ACQUISITION_V2_JOBS.json')
    records = []
    for job in jobs:
        path = BASE / 'runs' / job['tag']
        assert (path / 'student_provenance.json').exists()
        query = read(path / 'reference.json')['original_query_s']
        events = read(path / 'events.json')
        plan = next(e['plan'] for e in events if e['event'] == 'student_plan_commitment')
        rows = []
        with gzip.open(path / 'trace.jsonl.gz', 'rt') as handle:
            for line in handle:
                row = json.loads(line)
                if row['pre_time_s'] >= query + 1. - 1e-8:
                    break
                if row['pre_time_s'] >= query - 1e-8:
                    rows.append(row)
        assert len(rows) == 50
        active = [r['pre_time_s'] for r in rows if not r['control_info']['ego'].get('held_query_entry', False)]
        records.append(dict(tag=job['tag'], context=job['course_group']['context'], plan=plan,
            query_s=query, second_decision_s=query + 1., prefix_ticks=len(rows), held_ticks=len(rows) - len(active),
            first_tracker_update_before_second_s=active[0] if active else None,
            trace_sha256=read(path / 'student_provenance.json')['trace_sha256']))
    by_plan = {}
    for plan in sorted({r['plan'] for r in records}):
        rows = [r for r in records if r['plan'] == plan]
        by_plan[plan] = dict(episodes=len(rows), entire_prefix_held=sum(r['held_ticks'] == 50 for r in rows),
                             held_tick_counts=dict(collections.Counter(str(r['held_ticks']) for r in rows)))
    result = dict(source_sha256=sha(__file__), assigned=len(records),
        entire_query_to_second_prefix_held=sum(r['held_ticks'] == 50 for r in records), by_plan=by_plan, records=records,
        mechanism='The inherited physical runner retains the pending queue but holds the last actuator output until release. Each high-level switch resets release to switch time + 0.65 seconds. A 0.5-second planned switch therefore extends the initial hold past the 1-second second decision.',
        interpretation='These are real learner-visited public histories, but most second decisions can precede application of a new emergency tracker command. This is not evidence of repeated replanning after a fully applied first evasive manoeuvre.',
        scope='Post-hoc interpretation audit only. No timing, labels, checkpoints, assignments or success criteria changed.')
    write(BASE / 'PREFIX_TIMING_DIAGNOSTIC.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2))


if __name__ == '__main__':
    main()
