"""Causal capture before any continuation suffix; physical prefix identity gate."""
import copy,subprocess
from .common import ROOT,BASE,read,write,sha
from course_post_action.analyze import prefix_hash

def make_hook(job):
    meta=job['mission17'];done=set()
    def hook(t,packet,query,rows,physics):
        if query is None:return
        endpoint=1. if job['timing_condition']=='early' else (1.1 if meta['plan_index']==0 else 1.6)
        stage='cue' if abs(t-query)<1e-8 else ('decision' if abs(t-query-endpoint)<1e-8 else None)
        if stage is None or stage in done:return
        done.add(stage)
        current=dict(pre_time_s=t,observation=copy.deepcopy(packet))
        prefix=rows+[current]
        if stage=='decision' and meta.get('expected_prefix_sha256'):
            assert prefix_hash(prefix,t)==meta['expected_prefix_sha256'],'Fresh execution did not reach the independently checked state'
        if not meta.get('prospective_hook'):return
        assert (BASE/'CONFIRMATION_FREEZE.json').exists()
        folder=BASE/'prospective'/meta['profile'];folder.mkdir(parents=True,exist_ok=True)
        target=folder/(stage+'_input.json')
        assert not target.exists(),'Preserve prospective attempts'
        write(target,dict(job=job,rows=prefix,query=query,end=t,physics=physics,
            prospective=True,no_suffix=True,checkpoint_freeze_sha256=sha(BASE/'CONFIRMATION_FREEZE.json')))
        subprocess.run([str(ROOT/'.venv-m07/bin/python'),'-u','-m','course_post_action_learning.inference','--input',str(target),'--stage',stage],cwd=str(ROOT),check=True)
        assert (folder/(stage+'_predictions.json')).exists()
    return hook
