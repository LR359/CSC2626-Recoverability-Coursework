"""Twelve matched CUDA fits; select against common exhaustive validation targets."""
import copy
import time
import numpy as np
import torch
from course_successor_learning.common import ROOT, read, write, sha
from course_selector.runtime import NumpySelector
from .core_data import BASE, CONFIG, verify_design
from .core_model import Student


def freeze():
    verify_design()
    files = ['course_successor_students/' + n for n in
             ['core_data.py', 'core_model.py', 'core_train.py', 'core_execute.py', 'core_audit.py']]
    files += ['tests/test_course_successor_students_core.py']
    files += ['reports/course_successor_students_v1/' + n for n in
              ['CORE_DATASET.json', 'core_histories.npz', 'TEACHER_COMPARISON.json', 'CORE_REPLAY_GATE.json']]
    assert read(BASE / 'CORE_REPLAY_GATE.json')['pass_']
    receipt = dict(protocol_sha256=sha(CONFIG), files={p: sha(ROOT / p) for p in files})
    path = BASE / 'CORE_IMPLEMENTATION_FREEZE.json'
    if path.exists():
        assert read(path) == receipt, 'Frozen implementation/data changed'
    else:
        write(path, receipt)
    return receipt


def main():
    freeze()
    cfg = read(CONFIG)
    meta = read(BASE / 'CORE_DATASET.json')
    arrays = np.load(str(BASE / 'core_histories.npz'), allow_pickle=False)
    assert sha(BASE / 'core_histories.npz') == meta['arrays_sha256']
    for name, value in meta['inputs'].items():
        assert sha(ROOT / name) == value
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    names = [a['id'] for a in cfg['arms']] + ['reference']

    def target(r, arm, seed):
        return r['reference'] if arm == 'reference' else r['teachers']['%s_seed%d' % (arm, seed)]['selected']

    def batch(records, arm, seed):
        x = np.zeros((len(records), max(r['samples'] for r in records), 100), np.float32)
        for i, r in enumerate(records):
            x[i, :r['samples']] = arrays[r['context']]
        return (torch.tensor(x, device='cuda'),
                torch.tensor([r['samples'] for r in records], device='cuda'),
                torch.tensor([cfg['plans'].index(target(r, arm, seed)) for r in records], device='cuda'))

    for seed in cfg['seeds']:
        for arm in names:
            folder = BASE / 'models' / ('%s_seed%d' % (arm, seed))
            if (folder / 'TRAINING_SUMMARY.json').exists():
                s = read(folder / 'TRAINING_SUMMARY.json')
                assert sha(folder / 'student_numpy.npz') == s['numpy_sha256']
                assert sha(folder / 'student.pt') == s['checkpoint_sha256']
                continue
            assert not folder.exists(), 'Preserve incomplete fits'
            folder.mkdir(parents=True)
            tr = [r for r in meta['records'] if r['split'] == 'train' and target(r, arm, seed) is not None]
            va = [r for r in meta['records'] if r['split'] == 'validation' and r['reference'] is not None]
            assert tr and va
            train, val = batch(tr, arm, seed), batch(va, 'reference', seed)
            torch.manual_seed(seed); np.random.seed(seed)
            model = Student().cuda()
            optimizer = torch.optim.Adam(model.parameters(), lr=.002)
            best, state, curve = float('inf'), None, []
            started = time.time()
            for step in range(601):
                if step % 50 == 0:
                    model.eval()
                    with torch.no_grad():
                        score = float(torch.nn.functional.cross_entropy(model(*val[:2]), val[2]))
                    curve.append(dict(update=step, validation_ce=score))
                    if score < best:
                        best, best_step, state = score, step, copy.deepcopy(model.state_dict())
                if step == 600:
                    break
                model.train(); optimizer.zero_grad()
                loss = torch.nn.functional.cross_entropy(model(*train[:2]), train[2])
                assert torch.isfinite(loss)
                loss.backward(); optimizer.step()
            state = {k: v.cpu() for k, v in state.items()}
            model = Student().cpu().eval(); model.load_state_dict(state)
            torch.save(dict(state_dict=state, arm=arm, seed=seed), folder / 'student.pt')
            np.savez_compressed(str(folder / 'student_numpy.npz'), **{k: v.numpy() for k, v in state.items()})
            parity, predictions = 0., []
            for r in meta['records']:
                x = arrays[r['context']]
                with torch.no_grad():
                    p = model(torch.tensor(x[None]), torch.tensor([len(x)])).softmax(-1)[0].numpy()
                runtime = NumpySelector(folder / 'student_numpy.npz')
                for row in x:
                    n = runtime.step(row)
                parity = max(parity, float(abs(p - n).max()))
                assert int(p.argmax()) == int(n.argmax())
                predictions.append(dict(context=r['context'], split=r['split'],
                    selected=cfg['plans'][int(n.argmax())], probabilities=n.tolist(), reference=r['reference']))
            assert parity < 1e-5
            write(folder / 'TRAINING_SUMMARY.json', dict(arm=arm, seed=seed, updates=600,
                selected_update=best_step, validation_ce=best, curve=curve, train_contexts=len(tr),
                validation_contexts=len(va), predictions=predictions, export_max_abs_error=parity,
                identical_argmax=True, numpy_sha256=sha(folder / 'student_numpy.npz'),
                checkpoint_sha256=sha(folder / 'student.pt'), wall_seconds=time.time()-started,
                device=torch.cuda.get_device_name(), implementation_freeze_sha256=sha(BASE / 'CORE_IMPLEMENTATION_FREEZE.json')))
            print(arm, seed, 'selected', best_step, 'CE', best, 'export error', parity, flush=True)
    paths = sorted((BASE / 'models').glob('*/student_numpy.npz'))
    assert len(paths) == 12
    out = BASE / 'CORE_SELECTED_STUDENTS.json'
    receipt = dict(weights={str(p.relative_to(BASE)): sha(p) for p in paths},
                   protocol_sha256=sha(CONFIG), test_access=False)
    if out.exists():
        assert read(out) == receipt
    else:
        write(out, receipt)


if __name__ == '__main__':
    main()
