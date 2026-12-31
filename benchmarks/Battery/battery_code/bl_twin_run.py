#!/usr/bin/env python3
"""Before-learning paper (2026-11-20): run one of our extractors with random twins of current models added.

Usage: bl_twin_run.py <script.py> <its arguments...>
  e.g. bl_twin_run.py /bl/code/bl_video_gram.py --model twin_dinov2_large --layers ... (as the script itself takes)

What it does: adds 'twin_<base>' for every base in BASES to BBScore's model registry, then runs the script unchanged
(runpy, sys.argv = [script, args...]). The entries are added right after the script itself imports BBScore's `models`
package (an import hook), so the script's import order, preprocessing, hooks and output are untouched; the only
difference a run sees is that 'twin_<base>' now resolves.

A twin = the same wrapper class and the same get_model() call as the trained model, with one factor swapped: the
trained weights are replaced by the architecture's own start-up weights (the authors' init code, a training run
before its first step).
  - Hugging Face models (DINOv2, V-JEPA 2, SigLIP, CLIP, Qwen2-VL): inside get_model() every
    PreTrainedModel.from_pretrained(name, ...) builds the model from that checkpoint's own config with _from_config()
    (the model's own _init_weights through post_init), in float32, then .eval() and the dtype the wrapper asked for
    (none asked: float32, as from_pretrained gives). Configs and processors are still read from the checkpoint folder,
    so the input pipeline is the trained model's. Qwen2-VL: only the vision tower is built,
    Qwen2VisionTransformerPretrainedModel._from_config(config.vision_config), which is how Qwen2VLModel builds it
    inside the full model (transformers 4.55); the wrapper keeps only .visual, so the 7B language model is not built.
  - other models (V-JEPA 1; v4: AlexNet, ConvNeXt-L, ResNeXt-101 WSL, S3D): inside get_model() torch.nn.Module.
    load_state_dict does nothing, so the network keeps what its constructor gave it (V-JEPA's trunc-normal init std
    0.02 and its fixed sin-cos position table; torchvision AlexNet's PyTorch defaults, the same network as BBScore's
    alexnet_untrained; torchvision ConvNeXt's trunc-normal std 0.02 and layer scale 1e-6; torchvision ResNet's
    kaiming-normal convs and BatchNorm 1/0; S3D has no init code, so PyTorch's per-layer defaults).
  - VideoSwin-B (v4; mmaction2 init_recognizer): the checkpoint goes through mmengine's load_checkpoint, not
    Module.load_state_dict, and init_recognizer never calls init_weights(). Inside get_model() that load_checkpoint
    instead runs mmaction's from-scratch init: the config's 2D inflation (it needs ImageNet Swin weights, which are
    training, not start-up) is switched off and model.init_weights() applies the init_cfg (Linear trunc-normal std
    0.02 bias 0, LayerNorm 1/0; the patch-embedding Conv3d keeps PyTorch's default) and the head's normal_init std
    0.01; the relative position bias tables keep their constructor trunc-normal std 0.02.
  v4 bases replace BBScore's own random models (alexnet_untrained, Random-*), which are unseeded (a new network in
  every job) and, for VideoMAE and ConvNeXt, keep some trained tensors (audit 2026-11-22; rebuild approved).
  - torch.manual_seed(42) right before, so the twin is the same network in every job (the fingerprint below shows it).
Leak check, a gate (the job stops before any feature is made when it fails): the trained model is built through the
same get_model() unpatched, on a second wrapper instance, and every state_dict tensor is compared. A twin tensor
equal to the trained one is a leak unless it is constant (e.g. a zero bias) or its name is on FIXED_OK, tensors that
are a fixed function by construction and never learned (sin-cos position tables, index buffers, our wrapper's grid
buffer). The gate also fails when the patch never fired (the twin would be the trained model), when the key sets
differ, or when a twin tensor is not finite. Everything is recorded in <BL_TWIN_DIR>/<twin>__<host>_<job>.json:
counts per kind, the names of every equal tensor, the patch calls, and md5 fingerprints of the twin and the trained
weights (every tensor's bytes in key order). When a twin with the same md5 (same base, identifier, version) already
passed the full check in an earlier record, that check is reused and the trained model is not built again (the photo
extractor builds the model once per layer); the record then names the earlier one (checked_before).

Twin bank (v3, 2026-11-22, approved by the user): the seeded build above is not bit-identical across node families
(twin_dinov2_large: AMD Milan nodes 6526b38c, Intel AVX-512 nodes 9cb02aa3; 324 of 304M weights differ by one fp16
last bit; V-JEPA 1 and both V-JEPA 2 twins split the same way). So each twin is built once (bl_twin_bank_make.py) and
saved in the bank, $BL_TWIN_BANK/twin_<base>.pt, and every job then copies the banked weights into the twin it has
just built: the same module, the same dtypes and shapes, every key (strict), then its md5 must equal the bank's. The
leak check runs on the loaded weights as before (or is reused by md5). BL_TWIN_BANK unset: the v2 seeded build, as
the bank maker needs. BL_TWIN_BANK_REQUIRE=1 (the gram and video jobs): a twin without a bank file stops the job.
Only state_dict tensors are banked; buffers outside the state_dict (e.g. rotary inv_freq) are rebuilt by the
constructor, as for the trained models.
"""
import gc
import hashlib
import importlib.abc
import importlib.machinery
import json
import os
import re
import runpy
import socket
import sys
import time

import torch

VERSION = 'bl_twin_run.py v4'
# v2 (2026-11-20) changed only how the config is read (see from_config); the leak check is the same code, so a v1
# record whose twin md5 matches (the same tensors, bit for bit) is still a valid check to reuse. v3 (2026-11-22) adds
# the twin bank; the leak check is still the same code. v4 (2026-11-22) adds six bases, the mmaction route and
# relative_position_index to FIXED_OK (no tensor of the first seven bases has that name, so their checks still hold).
REUSE_VERSIONS = {'bl_twin_run.py v1', 'bl_twin_run.py v2', 'bl_twin_run.py v3', 'bl_twin_run.py v4'}
BANK = os.environ.get('BL_TWIN_BANK', '')
BANK_REQUIRE = os.environ.get('BL_TWIN_BANK_REQUIRE', '0') == '1'
SEED = 42
BASES = ['dinov2_large', 'vjepa2_large_64', 'vjepa2_great_64', 'qwen2vl_7b', 'siglip_large_256', 'vjepa_large',
         'clip_vit_l_14',
         # v4: in place of BBScore's alexnet_untrained and Random-* twins
         'alexnet_trained', 'videomae_large', 'VideoSwin-B', 'convnext_large_imagenet_full_seed-0',
         'resnext101_32x8d_wsl', 's3d-HT100']
# relative_position_index (v4, Swin): an integer index table computed by the constructor, never learned
FIXED_OK = re.compile(r'(^|\.)(pos_embed|position_ids|_grid_thw|relative_position_index)$')
OUT = os.environ.get('BL_TWIN_DIR', '/bl/twins')


def log(*a):
    print('[twin]', *a, flush=True)


class _Holder(torch.nn.Module):
    """Stands in for Qwen2VLForConditionalGeneration: the wrapper only reads .visual."""

    def __init__(self, visual):
        super().__init__()
        self.visual = visual


class _Patched:
    """Inside: from_pretrained builds from config, load_state_dict does nothing. Records every call."""

    def __init__(self, rec):
        self.rec = rec

    def __enter__(self):
        from transformers import AutoConfig, PreTrainedModel
        self.PTM = PreTrainedModel
        self.orig_fp = PreTrainedModel.__dict__['from_pretrained']
        self.orig_lsd = torch.nn.Module.load_state_dict
        rec = self.rec

        def from_config(cls, name, *a, **kw):
            cfg = kw.pop('config', None)
            if cfg is None or isinstance(cfg, (str, os.PathLike)):
                # the class's own config class, as from_pretrained reads it (v2): CLIPVisionModel needs
                # CLIPVisionConfig, which CLIPVisionConfig.from_pretrained takes out of the full CLIP checkpoint
                # config; AutoConfig gave the full CLIPConfig (v1 failed there). Same config as v1 for the others.
                cc = getattr(cls, 'config_class', None) or AutoConfig
                cfg = cc.from_pretrained(cfg or name)
            dtype = kw.pop('torch_dtype', None)
            if dtype is None:
                dtype = kw.pop('dtype', None)
            attn = kw.pop('attn_implementation', None)
            extra = {'attn_implementation': attn} if attn else {}
            if cls.__name__ == 'Qwen2VLForConditionalGeneration':
                from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VisionTransformerPretrainedModel
                m = _Holder(Qwen2VisionTransformerPretrainedModel._from_config(
                    cfg.vision_config, torch_dtype=torch.float32, **extra))
                built = 'Qwen2VisionTransformerPretrainedModel (vision tower only)'
            else:
                m = cls._from_config(cfg, torch_dtype=torch.float32, **extra)
                built = cls.__name__
            m.eval()
            if isinstance(dtype, torch.dtype):
                m = m.to(dtype)
            rec['patch_calls'].append(dict(kind='from_pretrained', cls=cls.__name__, built=built, name=str(name),
                                           dtype=str(dtype), attn=attn, args=len(a), ignored_kwargs=sorted(kw)))
            log(f'from_pretrained({name}) -> {built}._from_config, init in float32, then {dtype}')
            return m

        def no_load(module, state_dict, *a, **kw):
            rec['patch_calls'].append(dict(kind='load_state_dict', cls=type(module).__name__,
                                           n_keys_skipped=len(state_dict)))
            log(f'load_state_dict on {type(module).__name__}: skipped ({len(state_dict)} keys)')
            return torch.nn.modules.module._IncompatibleKeys([], [])

        # v4, mmaction2 (VideoSwin): init_recognizer calls the load_checkpoint name imported into this module; the
        # wrapper module imports mmaction.apis at import time, so it is loaded before any get_model() runs
        self.mm = sys.modules.get('mmaction.apis.inference')
        self.orig_lc = getattr(self.mm, 'load_checkpoint', None) if self.mm is not None else None

        def no_ckpt(model, filename, *a, **kw):
            bb = getattr(model, 'backbone', None)
            inflate = bool(getattr(bb, 'pretrained2d', False))
            if bb is not None:
                bb.pretrained2d = False  # inflation would read ImageNet Swin weights (init_recognizer set pretrained=None)
                bb.pretrained = None
            model.init_weights()
            rec['patch_calls'].append(dict(kind='mmengine_load_checkpoint', cls=type(model).__name__,
                                           skipped=str(filename), then='init_weights()', inflation_switched_off=inflate,
                                           n_args=len(a), kwargs=sorted(kw)))
            log(f'load_checkpoint({filename}) on {type(model).__name__}: skipped, ran init_weights() '
                f'(2D inflation {"switched off" if inflate else "was off"})')
            return {}

        PreTrainedModel.from_pretrained = classmethod(from_config)
        torch.nn.Module.load_state_dict = no_load
        if self.orig_lc is not None:
            self.mm.load_checkpoint = no_ckpt
        return self

    def __exit__(self, *exc):
        self.PTM.from_pretrained = self.orig_fp
        torch.nn.Module.load_state_dict = self.orig_lsd
        if self.orig_lc is not None:
            self.mm.load_checkpoint = self.orig_lc
        return False


def tensors(m):
    m = getattr(m, '_orig_mod', m)
    return {re.sub(r'^_orig_mod\.', '', k): v.detach().cpu() for k, v in m.state_dict().items()}


def fingerprint(sd):
    h = hashlib.md5()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].reshape(-1).contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def leak_check(twin, trained, rec):
    a, b = tensors(twin), tensors(trained)
    bad = []
    if not rec['patch_calls']:
        bad.append('the patch never fired: no from_pretrained or load_state_dict call inside get_model()')
    if set(a) != set(b):
        bad.append(f'key sets differ: twin only {sorted(set(a) - set(b))[:5]}, trained only '
                   f'{sorted(set(b) - set(a))[:5]}')
    kinds = dict(differ=[], same_constant=[], same_fixed_ok=[], leak=[], nonfinite=[], shape=[])
    n_el = 0
    for k in sorted(set(a) & set(b)):
        x, y = a[k], b[k]
        n_el += x.numel()
        if x.shape != y.shape:
            kinds['shape'].append(k)
            continue
        if x.is_floating_point() and not torch.isfinite(x).all():
            kinds['nonfinite'].append(k)
        if not torch.equal(x, y):
            kinds['differ'].append(k)
        elif x.numel() <= 1 or bool((x == x.reshape(-1)[0]).all()):
            kinds['same_constant'].append(k)
        elif FIXED_OK.search(k):
            kinds['same_fixed_ok'].append(k)
        else:
            kinds['leak'].append(k)
    for kk in ('leak', 'nonfinite', 'shape'):
        if kinds[kk]:
            bad.append(f'{len(kinds[kk])} {kk} tensors, e.g. {kinds[kk][:5]}')
    rec.update(n_tensors=len(a), n_elements=n_el, counts={k: len(v) for k, v in kinds.items()},
               same_names=dict(same_constant=kinds['same_constant'], same_fixed_ok=kinds['same_fixed_ok'],
                               leak=kinds['leak']),
               twin_md5=fingerprint(a), trained_md5=fingerprint(b), gate='PASS' if not bad else 'FAIL', why=bad)
    log(f"leak check {rec['gate']}: {len(a)} tensors, {rec['counts']}; twin md5 {rec['twin_md5']}, trained md5 "
        f"{rec['trained_md5']}" + (f'; {bad}' if bad else ''))


def load_bank(base, identifier, twin, rec):
    """v3: copy the banked weights of twin_<base> into the twin just built, then check its md5 against the bank."""
    p = os.path.join(BANK, f'twin_{base}.pt') if BANK else ''
    if not p or not os.path.isfile(p):
        if BANK_REQUIRE:
            raise SystemExit(f'twin_{base}: no bank file ({p or "BL_TWIN_BANK unset"}) and BL_TWIN_BANK_REQUIRE=1')
        rec['bank'] = None
        log(f'no bank file for twin_{base}: seeded build kept')
        return
    b = torch.load(p, map_location='cpu', weights_only=True)
    meta, sd = b['meta'], b['sd']
    why = []
    if meta.get('base') != base or meta.get('identifier') != str(identifier):
        why.append(f"bank file is for {meta.get('base')} / {meta.get('identifier')}, not {base} / {identifier}")
    if fingerprint(sd) != meta.get('md5'):
        why.append('bank tensors do not match the md5 stored with them')
    own = tensors(twin)
    seed_md5 = fingerprint(own)
    if set(own) != set(sd):
        why.append(f'key sets differ: build only {sorted(set(own) - set(sd))[:5]}, bank only '
                   f'{sorted(set(sd) - set(own))[:5]}')
    else:
        bad = [k for k in sd if own[k].dtype != sd[k].dtype or own[k].shape != sd[k].shape]
        if bad:
            why.append(f'{len(bad)} tensors differ in dtype or shape, e.g. {bad[:3]}: '
                       f'{[(str(own[k].dtype), str(sd[k].dtype)) for k in bad[:3]]}')
    if why:
        raise SystemExit(f'twin_{base}: bank file {p} not used: {why}')
    # tensors() read getattr(twin, '_orig_mod', twin); its keys are that module's own state_dict keys
    getattr(twin, '_orig_mod', twin).load_state_dict(sd, strict=True)
    md5 = fingerprint(tensors(twin))
    if md5 != meta['md5']:
        raise SystemExit(f'twin_{base}: after loading the bank its md5 is {md5}, the bank says {meta["md5"]}')
    rec['bank'] = dict(file=p, md5=md5, seed_build_md5=seed_md5, seed_build_matched=seed_md5 == md5,
                       bank_host=meta.get('host'), bank_cpu=meta.get('cpu'), bank_made=meta.get('made'))
    log(f'bank {p} loaded: md5 {md5} (this node\'s seeded build {seed_md5}'
        f'{", the same" if seed_md5 == md5 else ", replaced"})')


def make_twin(base, cls):
    def get_model(self, identifier, *a, **kw):
        t0 = time.time()
        rec = dict(twin=f'twin_{base}', base=base, wrapper=cls.__module__ + '.' + cls.__name__, identifier=identifier,
                   seed=SEED, version=VERSION, host=socket.gethostname(), job=os.environ.get('SLURM_JOB_ID', ''),
                   time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), patch_calls=[])
        torch.manual_seed(SEED)
        with _Patched(rec):
            twin = cls.get_model(self, identifier, *a, **kw)
        load_bank(base, identifier, twin, rec)  # v3; outside the patch, so the real load_state_dict runs
        # the same twin (same md5) already passed the full check in an earlier job: reuse that check, do not rebuild
        # the trained model (the photo extractor builds the model once per layer)
        md5 = fingerprint(tensors(twin))
        prev = None
        for f in sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []:
            if f.startswith(f'twin_{base}__') and f.endswith('.json'):
                try:
                    with open(os.path.join(OUT, f)) as fh:
                        r = json.load(fh)
                except (OSError, ValueError):
                    continue
                if (r.get('gate') == 'PASS' and r.get('twin_md5') == md5 and r.get('version') in REUSE_VERSIONS
                        and r.get('identifier') == identifier and not r.get('checked_before')):
                    prev = (f, r)
                    break
        if prev is not None and rec['patch_calls']:
            f, r = prev
            rec.update({k: r[k] for k in ('n_tensors', 'n_elements', 'counts', 'trained_md5')}, twin_md5=md5,
                       gate='PASS', why=[], checked_before=f)
            log(f'twin md5 {md5} = the twin that passed the full check in {f}: check reused')
        else:
            trained = cls.get_model(cls(), identifier, *a, **kw)
            leak_check(twin, trained, rec)
            del trained
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        rec['build_s'] = round(time.time() - t0, 1)
        os.makedirs(OUT, exist_ok=True)
        p = os.path.join(OUT, f"twin_{base}__{rec['host'].split('.')[0]}_{rec['job'] or 'nojob'}_{os.getpid()}.json")
        with open(p + '.tmp', 'w') as fh:
            json.dump(rec, fh, indent=1)
        os.replace(p + '.tmp', p)
        log(f'record {p}')
        if rec['gate'] != 'PASS':
            raise SystemExit(f'twin_{base}: leak check failed, no features made: {rec["why"]}')
        return twin
    return type(f'Twin{cls.__name__}', (cls,), {'get_model': get_model})


def register(mod):
    reg = mod.MODEL_REGISTRY
    for base in BASES:
        if base not in reg:
            log(f'{base} is not in the registry (its import failed?): twin_{base} not added')
            continue
        reg[f'twin_{base}'] = {'class': make_twin(base, reg[base]['class']),
                               'model_id_mapping': reg[base]['model_id_mapping']}
    log(f"registry: added {[k for k in reg if k.startswith('twin_')]}")


class _Hook(importlib.abc.MetaPathFinder):
    """Fires once, on the top-level import of `models`: lets it load as usual, then registers the twins."""

    def find_spec(self, fullname, path, target=None):
        if fullname != 'models' or path is not None:
            return None
        sys.meta_path.remove(self)
        spec = importlib.machinery.PathFinder.find_spec(fullname)
        if spec is None:
            return None
        orig = spec.loader.exec_module

        def exec_module(module):
            orig(module)
            register(module)
        spec.loader.exec_module = exec_module
        return spec


if __name__ == '__main__':
    if len(sys.argv) < 2 or not sys.argv[1].endswith('.py'):
        raise SystemExit(__doc__)
    log(VERSION, 'running', sys.argv[1])
    sys.meta_path.insert(0, _Hook())
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name='__main__')
