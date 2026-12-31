#!/usr/bin/env python3
"""Before-learning paper (2026-11-23): run one of our extractors with some models in full float32.

Usage: bl_fp32_run.py vg_gram_extract_v6.py | bl_photo_run.py <its arguments...>   (the photo scripts only)
  v2 (2026-11-30): also wraps bl_photo_run.py (Stage 2 photo run on the 803 zoo layers). It sets
  BL_FP32_RUNNER=<this version> before the script runs; bl_photo_run.py refuses a BL_FP32_MODELS model without it,
  checks itself that autocast is off and every floating tensor is float32, and writes the fp32 record into its own
  sidecars and score lines (no rewrite here). After it, this runner stops with an error if a model was loaded but
  the patch did not fire.
  trained model:  bl_fp32_run.py /bl/code/vg_gram_extract_v6.py s3d-HT100 mixed_5c ...
  twin:           bl_twin_run.py /bl/code/bl_fp32_run.py /bl/code/vg_gram_extract_v6.py twin_s3d-HT100 ...
  (with a twin this runner must come AFTER bl_twin_run.py, so its import hook is the first one on sys.meta_path)
  BL_FP32_MODELS (required): comma-separated model ids that run in float32; other ids are left as they are.

Why: S3D has no init code, so its twin keeps PyTorch's per-layer default init, under which activations shrink about
7x per block. The S3D wrapper casts model and input to fp16 (.half()) and BBScore adds fp16 autocast, so from
mixed_3c on the twin's activations fall below fp16's normal range (6e-5) and mixed_5c is all zeros. The user chose
(2026-11-23, "Go with recommended") to rerun the S3D twin AND the trained S3D in full precision, so both versions
use the same number format. The trained S3D's fp16 Stage 1 files are kept aside for a precision check.

What changes, and nothing else:
  - get_model(): the returned model is cast with .float(). The weight VALUES are the same as in the fp16 runs (the
    twin's are its banked fp16 values, widened; the trained model's are its fp16-rounded checkpoint values, widened),
    so a run differs from the fp16 one only in how the forward pass computes. TF32 is turned off for convolutions
    and matmuls (S3D's module turns it on at import), so the forward pass is true float32. After the cast, every
    floating parameter and buffer must be float32, or the run stops.
  - preprocess_fn(): a floating tensor output is cast to float32 (S3D's returns .half()). It runs in the loader's
    worker processes, so it is not counted here; an fp16 input reaching float32 weights would stop the forward pass
    with a dtype error (autocast is off), so a finished run had float32 inputs.
  - BBScore's forward-pass autocast (extractor_wrapper._autocast_setting, read at every forward): always (off,
    float32), and TF32 is switched off again at every forward. The extractor still sets BBS_AUTOCAST_DTYPE=fp16 and
    writes that into its sidecar, so after the script ends this runner rewrites the sidecar: autocast_dtype 'off',
    the asked value kept as autocast_dtype_asked_by_extractor, and an fp32_run record.
  The video script has its own switch for the same thing (bl_video_gram.py v2 --fp32), so it does not use this runner.
  - the wrapper class is replaced in the registry by a subclass with the SAME class name (BBScore wrappers name
    their weight folder after the class), so weights, preprocessing and hooks are the wrapper's own.
The patch is applied by an import hook on BBScore's `models` package, after the package (and, with a twin,
bl_twin_run.py's registration) has run. The run stops if the patch never fired.
"""
import importlib.abc
import importlib.util
import json
import os
import runpy
import socket
import sys
import time

import torch

VERSION = 'bl_fp32_run.py v2'
MODELS = [m for m in os.environ.get('BL_FP32_MODELS', '').split(',') if m]
STATE = dict(version=VERSION, models=MODELS, patched=[], get_model_calls=0, autocast_calls=0,
             host=socket.gethostname(), job=os.environ.get('SLURM_JOB_ID', ''),
             start=time.strftime('%Y-%m-%dT%H:%M:%S%z'))


def log(*a):
    print(f'[{time.strftime("%H:%M:%S")}] [fp32] ' + ' '.join(str(x) for x in a), flush=True)


def tf32_off():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')


def make_fp32(cls):
    def get_model(self, *a, **kw):
        m = cls.get_model(self, *a, **kw)
        m = m.float()
        tf32_off()
        bad = [(n, str(t.dtype)) for n, t in list(m.named_parameters()) + list(m.named_buffers())
               if t.is_floating_point() and t.dtype != torch.float32]
        if bad:
            raise SystemExit(f'[fp32] {len(bad)} floating tensors are not float32 after .float(), e.g. {bad[:3]}')
        n_float = sum(1 for t in list(m.parameters()) + list(m.buffers()) if t.is_floating_point())
        STATE['get_model_calls'] += 1
        STATE['n_float32_tensors'] = n_float
        log(f'{cls.__name__}.get_model -> .float(): {n_float} floating tensors, all float32; TF32 off')
        return m

    def preprocess_fn(self, *a, **kw):
        out = cls.preprocess_fn(self, *a, **kw)
        if torch.is_tensor(out) and out.is_floating_point():
            out = out.float()
            if out.dtype != torch.float32:
                raise SystemExit(f'[fp32] preprocess output is {out.dtype}')
        return out

    return type(cls.__name__, (cls,), {'get_model': get_model, 'preprocess_fn': preprocess_fn,
                                       '__module__': cls.__module__, '__qualname__': cls.__qualname__})


def patch_models(mod):
    reg = mod.MODEL_REGISTRY
    for m in MODELS:
        if m not in reg:
            raise SystemExit(f'[fp32] {m} is not in the registry (with a twin, run bl_twin_run.py first)')
        reg[m] = dict(reg[m], **{'class': make_fp32(reg[m]['class'])})
        STATE['patched'].append(m)
    log(f'registry: {STATE["patched"]} will run in float32')


def patch_autocast(mod):
    def _autocast_setting():
        STATE['autocast_calls'] += 1
        tf32_off()
        return False, torch.float32
    mod._autocast_setting = _autocast_setting
    log('extractor_wrapper._autocast_setting -> (off, float32)')


class _Hook(importlib.abc.MetaPathFinder):
    """On the top-level import of `models` / `extractor_wrapper`: let the other finders (bl_twin_run.py's hook among
    them) find and load it as usual, then patch it."""

    def __init__(self):
        self.todo = {'models': patch_models, 'extractor_wrapper': patch_autocast}

    def find_spec(self, fullname, path, target=None):
        if fullname not in self.todo or path is not None:
            return None
        patch = self.todo.pop(fullname)
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            if self.todo:
                sys.meta_path.insert(0, self)
        if spec is None:
            return None
        orig = spec.loader.exec_module

        def exec_module(module):
            orig(module)
            patch(module)
        spec.loader.exec_module = exec_module
        return spec


def new_output(argv):
    """vg_gram_extract_v6.py <model> <layer> [d_hint] [out_name]: its (json, npy) if this run wrote them, else None."""
    name = argv[4] if len(argv) > 4 else argv[1]
    out = os.environ.get('POOL_OUT_DIR', '/ccn2/u/thekej/claude_one_axis/grams_vg')
    js, npy = os.path.join(out, name + '.json'), os.path.join(out, name + '.npy')
    if os.path.exists(js) and os.path.exists(npy) and os.path.getmtime(js) >= START:
        return js, npy
    return None


def rewrite_photo_sidecar(js):
    """Mark the extractor's sidecar as a float32 run."""
    with open(js) as fh:
        side = json.load(fh)
    if side.get('autocast_dtype') not in ('fp16', 'bf16'):
        raise SystemExit(f'[fp32] sidecar {js} says autocast {side.get("autocast_dtype")}, expected the extractor\'s fp16 or bf16')
    side['autocast_dtype_asked_by_extractor'] = side['autocast_dtype']
    side['autocast_dtype'] = 'off'
    side['fp32_run'] = dict(STATE, end=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                            note='model and input cast to float32, autocast off, TF32 off (bl_fp32_run.py)')
    with open(js + '.tmp', 'w') as fh:
        json.dump(side, fh, indent=1)
    os.replace(js + '.tmp', js)
    log(f'sidecar {js}: autocast_dtype off, fp32_run recorded')


if __name__ == '__main__':
    if len(sys.argv) < 2 or not sys.argv[1].endswith('.py'):
        raise SystemExit(__doc__)
    if not MODELS:
        raise SystemExit('[fp32] BL_FP32_MODELS is empty')
    if 'models' in sys.modules or 'extractor_wrapper' in sys.modules:
        raise SystemExit('[fp32] BBScore was imported before this runner; it must run before the script')
    script = os.path.basename(sys.argv[1])
    if not script.startswith(('vg_gram_extract', 'bl_photo_run')):
        raise SystemExit(f'[fp32] {script}: this runner is for the photo scripts only (video: bl_video_gram.py --fp32)')
    START = time.time()
    log(VERSION, 'running', sys.argv[1], 'for', MODELS)
    sys.meta_path.insert(0, _Hook())
    sys.argv = sys.argv[1:]
    os.environ['BL_FP32_RUNNER'] = VERSION
    runpy.run_path(sys.argv[0], run_name='__main__')
    if script.startswith('bl_photo_run'):
        if STATE['get_model_calls'] and not (STATE['patched'] and STATE['autocast_calls']):
            raise SystemExit(f'[fp32] a model was loaded but the patch did not fire ({STATE})')
        log('done' if STATE['get_model_calls'] else 'no model loaded (nothing to do)', json.dumps(STATE))
        sys.exit(0)
    new = new_output(sys.argv)
    if new is None:
        log('no new output (it existed before, so the extractor skipped): nothing to mark')
    elif not (STATE['patched'] and STATE['get_model_calls'] and STATE['autocast_calls']):
        # an output made without the patch is not float32: keep it out of the standard name, and fail
        for f in new:
            os.replace(f, f + '.not_fp32')
        raise SystemExit(f'[fp32] output written but the patch did not fire ({STATE}); renamed to *.not_fp32')
    else:
        rewrite_photo_sidecar(new[0])
    log('done', json.dumps(STATE))
