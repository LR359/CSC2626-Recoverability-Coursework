"""Portable offline results and synchronized telemetry demonstrations."""
import argparse
import base64
import html
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from course_successor_learning.common import ROOT,read,write,sha,trace
from .core_data import BASE,WORLD
from .results import build
from .delivery_media import prepare


def main(preview=False, compact_media=False):
    result=build(require_complete=not preview)
    output=BASE/('portable_preview' if preview else 'portable');output.mkdir(exist_ok=True)
    cases=[];case_sources={};deliveries=[]
    encoders=ThreadPoolExecutor(max_workers=4)
    choices=[]
    for phase in ['core','pretest','posttest']:
        for corridor in ['occupied','open']:
            names=['equal_label_causal_seed17']+(['reference_seed17','always_B'] if phase=='core' else [])
            for name in names:choices.append(phase+'_v2_student_cf00_'+corridor+'_'+name)
    for tag in choices:
        path=BASE/'runs'/tag
        if not (path/'student_provenance.json').exists():continue
        ref=read(path/'reference.json');job=read(path/'job.json')['job'];samples=[]
        case_sources[tag]=dict(reference_sha256=sha(path/'reference.json'),
                               trace_sha256=read(path/'student_provenance.json')['trace_sha256'])
        for r in trace(path)[::5]:
            actors={name:dict(s=a['s_m'],d=a['d_m'],v=a['speed_mps'],length=2*a['extent'][0],width=2*a['extent'][1],
                              yaw=a['yaw_rad']-a['road_heading_rad']) for name,a in r['actors'].items()}
            samples.append(dict(t=r['post_time_s'],actors=actors))
        case=dict(tag=tag,phase=job['student_experiment']['phase'],arm=job['student_experiment']['arm'],
            context=job['course_group']['context'],status=ref['status'],margin=ref['margin'],progress=ref['progress_m'],query=ref['original_query_s'],frames=samples)
        demo=BASE/'runs'/('demo_'+tag)
        if (demo/'DEMO_VERIFICATION.json').exists():
            media=output/'media';media.mkdir(exist_ok=True)
            videos={};delivery={}
            for view in ['dashcam','overhead','conflict']:
                destination=media/(tag+'_'+view+'.mp4')
                deliveries.append((tag,view,encoders.submit(prepare,demo/(view+'.mp4'),destination,compact_media)))
                videos[view]='media/'+destination.name
            case.update(videos=videos,video_repeat=read(demo/'DEMO_VERIFICATION.json')['repeat_pass'])
            case_sources[tag]['native_demo']=read(demo/'DEMO_VERIFICATION.json')
            case_sources[tag]['delivery_media']=delivery
            if (demo/'media_verification.json').exists():
                case_sources[tag]['native_decode']=read(demo/'media_verification.json')
        cases.append(case)
    try:
        for tag,view,future in deliveries:
            case_sources[tag]['delivery_media'][view]=future.result()
    finally:
        encoders.shutdown(wait=True)
    tables=[]
    phase_labels=dict(core='Single commitment',pretest='Before correction',posttest='After correction')
    arm_labels=dict(always_B='Always brake',equal_label_causal='Equal-label causal',full_causal='Full causal',
                    full_no_propagation='Full without propagation',reference='Reference-trained student')
    for phase in ['core','pretest','posttest']:
        for arm,r in result['tables'].get(phase,{}).items():
            p=r['pooled'];progress='—' if p['supported_progress_mean_m'] is None else '%.1f'%p['supported_progress_mean_m']
            tables.append('<tr><td>%s</td><td>%s</td><td>%d/%d</td><td>%d</td><td>%d</td><td>%d</td><td>%s</td></tr>'%
                          (phase_labels[phase],html.escape(arm_labels[arm]),p['supported'],p['completed'],p['refuted'],p['unresolved'],p['contacts'],progress))
    images=[]
    for name in ['stage2_successor_error.png','stage2_horizon_error.png','stage2_boundary_errors.png','student_support_progress.png']:
        p=BASE/'figures'/name
        if p.exists():images.append('<img class="plot" alt="'+name.replace('_',' ')+'" src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'">')
    data=json.dumps(cases,separators=(',',':')).replace('</','<\\/')
    template=Path(__file__).with_name('portable_template.html').read_text()
    template=template.replace('@@STATUS@@','PARTIAL EXECUTION SNAPSHOT' if preview else 'COMPLETED REGISTERED EXECUTION')
    finding='The matched correction evaluation is incomplete in this preview. Partial panels must not be treated as a before/after result.'
    if not preview:
        counts={phase:sum(t['pooled']['supported'] for t in result['tables'][phase].values()) for phase in ['pretest','posttest']}
        direction='reduced' if counts['posttest']<counts['pretest'] else ('increased' if counts['posttest']>counts['pretest'] else 'did not change')
        finding='The registered correction round %s observed supported recoveries: %d/108 after correction versus %d/108 before. Travel progress must be read together with support, not used as a replacement for it.'%(direction,counts['posttest'],counts['pretest'])
        fit=BASE/'STUDENT_FIT_DIAGNOSTIC.json'
        if fit.exists():
            braking=read(fit)['learner_totals'].get('B_g06')
            if braking:
                finding+=' The frozen corrected students imitate %d/%d checked braking-exception targets in TRAIN.'%(braking['correct'],braking['count'])
    template=template.replace('@@STUDENT_FINDING@@',html.escape(finding))
    template=template.replace('@@TABLE@@',''.join(tables)).replace('@@PLOTS@@',''.join(images)).replace('@@DATA@@',data)
    template=template.replace('@@ENCODING@@','Videos are smaller H.264 delivery copies at the original 1080p resolution and 25 fps; native captures are preserved.' if compact_media else 'Videos are unmodified native captures.')
    (output/'index.html').write_text(template)
    write(output/'results.json',result)
    write(output/'world_model_analysis.json',read(WORLD/'CONFIRMATION_ANALYSIS.json'))
    write(output/'provenance.json',dict(preview=preview,source_sha256=sha(__file__),template_sha256=sha(Path(__file__).with_name('portable_template.html')),
        student_result_scope='Complete registered study' if not preview else 'Incomplete; counts are only completed assignments',
        compact_media=compact_media,
        demonstration_selection='First registered group, seed 17, fixed arms. Illustrative, not a representative or best-case sample.',
        case_tags=[c['tag'] for c in cases],case_sources=case_sources,world_analysis_sha256=sha(WORLD/'CONFIRMATION_ANALYSIS.json')))
    (output/'README.txt').write_text('Open index.html in a browser. No server or internet is required. Keep the media folder beside it if present.\n'
        'The schematic uses recorded CARLA road-coordinate telemetry; native-camera reruns provide dashcam, overhead and conflict views.\n'
        'Scientific results are all-assigned. Demonstrations are fixed first-group/seed illustrations, not estimates of performance.\n')
    print(output/'index.html',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true');p.add_argument('--compact-media',action='store_true')
    args=p.parse_args();main(args.preview,args.compact_media)
