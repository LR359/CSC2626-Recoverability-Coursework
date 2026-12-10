"""Show the evidence lost to history mismatch instead of hiding it."""
import json,collections
from .common import BASE

def run():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 a=json.loads((BASE/'DEMONSTRATION_ARCHIVE/parents_all.json').read_text());p=json.loads((BASE/'registered_input_profiles.json').read_text());old=json.loads((BASE/'learning_initial_unqualified_teacher/teacher_input_alignment_audit.json').read_text());new=json.loads((BASE/'learning/teacher_input_alignment_audit.json').read_text());counts=[collections.Counter(x['physical_world_status'] for x in a['parents']),collections.Counter(x['status'] for x in a['parents']),p['counts']];fig,axes=plt.subplots(1,2,figsize=(11,4.6),constrained_layout=True);bottom=[0,0,0]
 for status,color in [('SUPPORTED','#488968'),('REFUTED','#b95555'),('UNKNOWN','#b1bac0')]:
  vals=[c.get(status,0) for c in counts];axes[0].bar(range(3),vals,bottom=bottom,label=status,color=color);bottom=[a+b for a,b in zip(bottom,vals)]
 axes[0].set(xticks=range(3),xticklabels=['Physical worlds','Own common history','Registered input'],ylabel='Controller/world parents',title='Qualification changes scope, not recorded motion');axes[0].legend(fontsize=8,loc='upper right')
 valid=[old['qualified'],new['qualified']];invalid=[old['total']-valid[0],new['total']-valid[1]];axes[1].bar([0,1],valid,label='Input-aligned targets',color='#488968');axes[1].bar([0,1],invalid,bottom=valid,label='Mismatched targets',color='#b95555');axes[1].set(xticks=[0,1],xticklabels=['Initial · superseded','Repaired · primary'],ylabel='Selected teacher targets',title='Same 64 TRAIN lineages · unchanged model settings');axes[1].legend(fontsize=8)
 for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
 fig.savefig(BASE/'figures/history_qualification.png',dpi=200);fig.savefig(BASE/'figures/history_qualification.pdf');plt.close(fig)

if __name__=='__main__':run()
