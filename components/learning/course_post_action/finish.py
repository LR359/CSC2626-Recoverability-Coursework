"""Close the registered pilot after its owned physical campaign finishes."""
import subprocess
import time
from .common import ROOT,BASE,read


def main():
    while not (BASE/'COMPLETE.json').exists():
        status=subprocess.check_output(['systemctl','--user','show','course-post-action-pilot.service','-p','ActiveState','--value'],text=True).strip()
        assert status in ['active','activating'],'Physical campaign stopped without completion: '+status
        time.sleep(10)
    commands=[('analyze',BASE/'RESULTS.json'),('interface',BASE/'INTERFACE_VERIFICATION.json'),('figure',BASE/'SUMMARY_FIGURE.svg')]
    for module,receipt in commands:
        if receipt.exists():continue
        subprocess.run([str(ROOT/'.venv-m07/bin/python'),'-u','-m','course_post_action.'+module],cwd=ROOT,check=True)
    assert read(BASE/'RESULTS.json')['complete'] and read(BASE/'INTERFACE_VERIFICATION.json')['pass_']
    print('PILOT AND CAUSAL INTERFACE COMPLETE',flush=True)

if __name__=='__main__':main()
