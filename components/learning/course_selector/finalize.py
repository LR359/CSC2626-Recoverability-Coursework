"""Analyze completed frozen runs while CARLA continues, then assemble results.

Only scheduling is different: cached analyses use the same frozen analyzer and
are accepted only for matching immutable jobs and raw-trace hashes.
"""

import time
from course_selector.common import ROOT, BASE, read, sha
from course_selector.run import planned
from course_selector import analyze


def main():
    assert (
        sha(ROOT / "course_selector/analyze.py")
        == read(BASE / "ANALYSIS_CONTRACT.json")["source_sha256"]
    )
    jobs = planned("test_library") + planned("test_execution")
    pending = list(jobs)
    while pending:
        ready = []
        for j in pending:
            f = BASE / "runs" / j["tag"]
            if (f / "selector_provenance.json").exists():
                if not (f / "ANALYSIS.json").exists():
                    analyze.analyze(j)
                ready.append(j)
        pending = [j for j in pending if j not in ready]
        if pending:
            time.sleep(5)

    def cached(job, validation=False):
        f = BASE / "runs" / job["tag"]
        assert read(f / "job.json")["job"] == job
        result = read(f / "ANALYSIS.json")
        assert result["trace_sha256"] == sha(f / "trace.jsonl.gz")
        return result

    analyze.analyze = cached
    analyze.test()
    print("ALL_FROZEN_EXECUTIONS_ANALYZED", len(jobs), flush=True)


if __name__ == "__main__":
    main()
