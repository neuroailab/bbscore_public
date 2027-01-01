"""Controlled-zoo models: the 447 networks that were added to the 127 main-zoo networks for the behavioral analyses.

Two groups, one row each in controlled_zoo_models.csv (name, download address, byte size, md5, image settings and the
four layers that were scored):

  gokce__<model_id>__final   305 networks of the EPFL scaling zoo (Gokce & Schrimpf; github.com/epflneuroailab/
                             scaling-primate-vvs): ResNet-18..152, AlexNet, CORnet-S, ConvNeXt, DeiT, EfficientNet,
                             trained with different data, sizes, objectives, adversarial training and seeds.
  vz__<model_id>             142 vision transformers: AugReg ViT-B/16 (Steiner et al.), OpenCLIP, SLIP, and timm hub
                             models.

The model-building code below is copied from the two scripts that made every stored controlled-zoo result:
  gokce_gram_extract_v2.py  md5 3d9e8e49d54da13a4101d8ed61cbc377  (recipe, safe_load, build)
  vit_gram_extract.py       md5 696336865bcf8abd9218fd0c6ba7a6d3  (safe_load, strip, build)
The only changes: the CORnet-S file is found inside this repository instead of an absolute BBScore path, and the
checkpoint is located (or downloaded and checked) by fetch_checkpoint instead of a fixed lab folder.

Image preparation is BBScore's BaseModelLoader.preprocess_fn (albumentations square Resize + CenterCrop + Normalize +
ToTensorV2). The EPFL zoo uses that function unchanged (ImageNet mean/std) with resize/crop/interpolation from EPFL's
training configs (recipe()). The transformers use the same steps with each model's own mean/std from the table.
The stored runs extracted features under float16 autocast (BBS_AUTOCAST_DTYPE=fp16) and redid a layer in bfloat16
when any feature was not finite.

Checkpoints: BBS_CZ_GOKCE_CKPT and BBS_CZ_VIT_CKPT name folders that hold them at <folder>/<ckpt_relpath> (for
example a lab copy). Default: ~/.cache/bbscore/controlled_zoo/{gokce,vz}. A missing file is downloaded from the
table's address and kept only if its byte size and md5 (and sha256 where the table has one) match. Files are loaded
without running code from them (numpy allow_pickle=False, torch weights_only=True with a short allowlist,
safetensors). Set BBS_CZ_VERIFY=1 to re-check the md5 of an existing file on every load.
"""
import argparse
import csv
import datetime
import hashlib
import importlib.util
import os
import types
import urllib.request

import numpy as np
import torch

from models.scaling_models.scaling_model import (A, BaseModelLoader, Image, ToTensorV2, get_interpolation_mode,
                                                 load_image)

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE_PATH = os.path.join(HERE, 'controlled_zoo_models.csv')
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
IMNET_MEAN = (0.485, 0.456, 0.406)  # BaseModelLoader.preprocess_fn's Normalize
IMNET_STD = (0.229, 0.224, 0.225)


def _read_table():
    with open(TABLE_PATH, newline='') as f:
        rows = list(csv.DictReader(f))
    out = {r['name']: r for r in rows}
    assert len(out) == len(
        rows), 'duplicate names in controlled_zoo_models.csv'
    return out


MODELS = _read_table()
LAYERS = {name: r['layers'].split() for name, r in MODELS.items()}


# ----------------------------------------------------------------------------- checkpoints
def _hash(path, kind):
    h = hashlib.new(kind)
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def fetch_checkpoint(name):
    """Local path of the network's checkpoint; downloads and checks it when it is not there yet."""
    r = MODELS[name]
    env = 'BBS_CZ_GOKCE_CKPT' if r['zoo'] == 'gokce' else 'BBS_CZ_VIT_CKPT'
    root = os.environ.get(env) or os.path.join(os.path.expanduser('~'), '.cache', 'bbscore', 'controlled_zoo',
                                               r['zoo'])
    path = os.path.join(root, r['ckpt_relpath'])
    want_bytes = int(r['bytes'])
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        part = path + '.part'
        print(
            f'downloading {r["url"]} ({want_bytes / 1e6:.0f} MB) -> {path}', flush=True)
        urllib.request.urlretrieve(r['url'], part)
        got = os.path.getsize(part)
        if got != want_bytes:
            os.remove(part)
            raise RuntimeError(
                f'{name}: downloaded {got} bytes, want {want_bytes}')
        for kind in ('md5', 'sha256'):
            if r[kind] and _hash(part, kind) != r[kind]:
                os.remove(part)
                raise RuntimeError(
                    f'{name}: {kind} of the download does not match the table')
        os.replace(part, path)
    elif os.path.getsize(path) != want_bytes:
        raise RuntimeError(
            f'{path}: {os.path.getsize(path)} bytes, want {want_bytes}')
    elif os.environ.get('BBS_CZ_VERIFY') == '1' and _hash(path, 'md5') != r['md5']:
        raise RuntimeError(f'{path}: md5 does not match the table')
    return path


# ----------------------------------------------------------------------------- EPFL scaling zoo (gokce_gram_extract_v2.py)
RESNETS = {'resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152'}


def recipe(model_id, arch):
    """(builder, resize, crop, interpolation, prefix of backbone weights) from EPFL's training configs."""
    if arch in RESNETS:
        if model_id.startswith('simclr_'):
            return 'tv', 256, 224, 'bicubic', 'backbone.'
        if model_id.startswith('dino_'):
            return 'tv', 256, 224, 'bicubic', 'teacher_backbone.'
        return 'tv', 256, 224, 'bilinear', 'module.'
    if arch == 'alexnet':
        return 'tv', 256, 224, 'bilinear', 'module.'
    if arch == 'cornet_s':
        return 'cornet', 256, 224, 'bilinear', 'module.'
    if arch in ('convnext_tiny', 'convnext_small', 'convnext_base', 'convnext_large'):
        return 'tv', 256, 224, 'bicubic', 'module.'
    if arch in ('deit_tiny', 'deit_small', 'deit_base', 'deit_large'):
        return 'timm', 256, 224, 'bicubic', 'module.'
    if arch == 'efficientnet_b0':
        return 'tv', 256, 224, 'bicubic', 'module.'
    if arch == 'efficientnet_b1':
        return 'tv', 255, 240, 'bicubic', 'module.'
    if arch == 'efficientnet_b2':
        return 'tv', 288, 288, 'bicubic', 'module.'
    raise ValueError(f'{model_id}: no recipe for arch {arch}')


HEADS = ('fc.weight', 'classifier.6.weight', 'classifier.2.weight', 'classifier.1.weight', 'head.weight',
         'decoder.linear.weight')


def safe_load_gokce(path):
    import torch.torch_version
    # Besides weights the checkpoints hold a timedelta, small numpy arrays and a torch version string
    # (torch.serialization.get_unsafe_globals_in_checkpoint). Allow only those types.
    torch.serialization.add_safe_globals([datetime.timedelta, np.ndarray, np.dtype, np.core.multiarray._reconstruct,
                                          torch.torch_version.TorchVersion]
                                         + [getattr(np.dtypes, n) for n in dir(np.dtypes) if n.endswith('DType')])
    return torch.load(path, map_location='cpu', weights_only=True)


def build_gokce(model_id, arch, weights, ckpt_path):
    """Model with the checkpoint's weights loaded strictly, eval mode, not compiled. Returns (model, info)."""
    import torchvision
    kind, *_, prefix = recipe(model_id, arch)
    st = safe_load_gokce(ckpt_path)['state']
    src = 'model_ema_state_dict' if weights == 'ema' else 'model'
    if src not in st:
        raise KeyError(f'{model_id}: checkpoint has no {src}')
    sd = {k[len(prefix):]: v for k, v in st[src].items()
          if k.startswith(prefix)}
    if not sd:
        raise ValueError(f'{model_id}: no weights start with {prefix}')
    sd = {(k[len('module.'):] if k.startswith('module.') else k)          : v for k, v in sd.items()}
    head = [h for h in HEADS if h in sd]
    n_cls = int(sd[head[0]].shape[0]) if head else 1000
    if arch == 'alexnet':
        n_cls = int(sd['classifier.6.weight'].shape[0])
    if kind == 'tv':
        model = getattr(torchvision.models, arch)(
            weights=None, num_classes=n_cls)
    elif kind == 'timm':
        import timm
        kw = dict(embed_dim=192, num_heads=3) if arch == 'deit_tiny' else {}
        name = {'deit_tiny': 'deit3_small_patch16_224', 'deit_small': 'deit3_small_patch16_224',
                'deit_base': 'deit3_base_patch16_224', 'deit_large': 'deit3_large_patch16_224'}[arch]
        model = timm.create_model(
            name, pretrained=False, num_classes=n_cls, **kw)
    else:
        spec = importlib.util.spec_from_file_location(
            'bbs_cornet_s', os.path.join(REPO_ROOT, 'models/cornet/cornet_s.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        model = mod.CORnet_S()
        if n_cls != 1000:
            model.decoder.linear = torch.nn.Linear(512, n_cls)
    if not head and arch in RESNETS:
        model.fc = torch.nn.Identity()  # SSL backbone saved without a classifier
    model.load_state_dict(sd, strict=True)
    model.eval()
    info = {'weights_copy': src, 'weights_prefix': prefix, 'num_classes': n_cls, 'n_tensors': len(sd),
            'classifier': head[0] if head else None}
    return model, info


# ----------------------------------------------------------------------------- transformer zoo (vit_gram_extract.py)
def safe_load_vit(path):
    import torch.torch_version
    # besides weights: training settings (Namespace / SimpleNamespace), numpy numbers and arrays, a timedelta, a torch
    # version string. Only these plain data types are allowed.
    torch.serialization.add_safe_globals([argparse.Namespace, types.SimpleNamespace, datetime.timedelta, np.ndarray,
                                          np.dtype, np.core.multiarray._reconstruct,
                                          (np.core.multiarray.scalar,
                                           'numpy.core.multiarray.scalar'),
                                          torch.torch_version.TorchVersion]
                                         + [getattr(np.dtypes, n) for n in dir(np.dtypes) if n.endswith('DType')])
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except Exception as e:
        try:
            extra = torch.serialization.get_unsafe_globals_in_checkpoint(path)
        except Exception:
            extra = '?'
        raise RuntimeError(
            f'{path}: safe load refused ({str(e)[:300]}); globals in file: {extra}')


def strip(sd, prefix):
    out = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    if not out:
        raise ValueError(f'no weights start with {prefix}')
    return out


def build_vit(r, path):
    """Model with the checkpoint's weights, eval mode, not compiled. r = the network's table row. Returns (model, info)."""
    import timm
    fam, name = r['family'], r['timm_name']
    kw = {}
    if fam == 'slip' and name == 'vit_small_patch16_224':
        kw['num_heads'] = 12   # SLIP models.py vit_small_mocov3_patch16_224
    if fam == 'hub' and 'dinov2' in name:
        kw['img_size'] = 224
    if fam == 'hub':
        # timm name + pretrained tag
        name = name + '.' + r['model_id'][len('hub-'):].split('.', 1)[1]
    elif fam in ('openclip', 'slip'):
        kw['num_classes'] = 0
    info = {'family': fam, 'timm_name': name, **
            {f'kw_{k}': v for k, v in kw.items()}}

    if fam == 'augreg':
        w = np.load(path, allow_pickle=False)
        kw['num_classes'] = int(w['head/bias'].shape[0]
                                ) if 'head/bias' in w.files else 0
        n_file = int(sum(w[k].size for k in w.files))
        n_arrays = len(w.files)
        w.close()
    torch.manual_seed(0)
    init = timm.create_model(name, pretrained=False, **kw)
    torch.manual_seed(0)
    model = timm.create_model(name, pretrained=False, **kw)

    if fam == 'augreg':
        # timm _load_weights: np.load without pickle, raises on a missing array
        model.load_pretrained(path)
        n_model = int(sum(p.numel() for p in model.parameters()))
        if n_model != n_file:
            raise ValueError(
                f'{r["model_id"]}: npz holds {n_file} numbers, model has {n_model}')
        info.update(num_classes=kw['num_classes'],
                    npz_arrays=n_arrays, n_numbers=n_file)
    else:
        if fam == 'hub':
            import safetensors.torch
            sd = safetensors.torch.load_file(path, device='cpu')
            raw_keys = set(sd)
            if 'beit' in name:
                from timm.models.beit import checkpoint_filter_fn
            else:
                from timm.models.vision_transformer import checkpoint_filter_fn
            sd = checkpoint_filter_fn(sd, model)
        elif fam == 'openclip':
            from timm.models.vision_transformer import checkpoint_filter_fn
            ck = safe_load_vit(path)
            # 'module.visual.' open_clip keys -> timm keys; text tower left out
            sd = checkpoint_filter_fn(ck, model)
            # image projection into the joint space
            dropped = [k for k in sd if k.startswith('head.')]
            sd = {k: v for k, v in sd.items() if not k.startswith('head.')}
            info['dropped'] = dropped
        else:
            ck = safe_load_vit(path)
            sd = strip(ck['state_dict'], 'module.visual.')
        model.load_state_dict(sd, strict=True)
        info.update(num_classes=int(
            getattr(model, 'num_classes', -1)), n_tensors=len(sd))
    same = [n for (n, a), (_, b) in zip(init.named_parameters(),
                                        model.named_parameters()) if torch.equal(a, b)]
    # CLIP image projection in timm form: head.weight = proj, head.bias = 0, either added by timm's conversion (openai file)
    # or stored as zeros in the file (laion2b file). The starting value is 0 too. Allowed only for that one tensor, only
    # when it is all zeros; the head is not used for the block outputs.
    if fam == 'hub' and 'head.bias' in same and not bool(model.head.bias.detach().abs().sum()):
        same.remove('head.bias')
        info['zero_head_bias'] = 'added by conversion' if 'head.bias' not in raw_keys else 'zeros in file'
    if same:
        raise ValueError(
            f'{r["model_id"]}: {len(same)} parameters still at their starting value: {same[:8]}')
    info['n_params'] = int(sum(p.numel() for p in model.parameters()))
    del init
    model.eval()
    return model, info


# ----------------------------------------------------------------------------- BBScore loader
class ControlledZooModel(BaseModelLoader):
    """BBScore loader for any controlled-zoo network; the network is chosen by get_model(name)."""

    def __init__(self):  # BaseModelLoader.__init__ would look the id up in scaling_models/configs.json
        self.config = None
        self.model = None
        self.static = True
        self.info = None
        self.name = None
        self.mean, self.std = IMNET_MEAN, IMNET_STD

    def get_model(self, identifier):
        if identifier not in MODELS:
            raise ValueError(f'{identifier}: not a controlled-zoo network')
        r = MODELS[identifier]
        path = fetch_checkpoint(identifier)
        if r['zoo'] == 'gokce':
            _, resize, crop, interp, _ = recipe(r['model_id'], r['arch'])
            self.mean, self.std = IMNET_MEAN, IMNET_STD
            m, self.info = build_gokce(
                r['model_id'], r['arch'], r['weights'], path)
        else:
            resize, crop, interp = int(
                r['resize']), int(r['crop']), r['interp']
            self.mean = tuple(float(x) for x in r['mean'].split())
            self.std = tuple(float(x) for x in r['std'].split())
            assert len(self.mean) == 3 and len(self.std) == 3
            m, self.info = build_vit(r, path)
        self.name = identifier
        self.config = {'model_id': identifier, 'resize_size': resize,
                       'crop_size': crop, 'interpolation': interp}
        self.model = torch.compile(m)
        print(f"Model '{identifier}' loaded successfully.")
        return self.model

    def preprocess_fn(self, images):
        """BaseModelLoader.preprocess_fn; for the transformers with the model's own mean/std."""
        if self.config is None:
            raise RuntimeError('call get_model(name) before preprocess_fn')
        if MODELS[self.name]['zoo'] == 'gokce':
            return super().preprocess_fn(images)
        if not isinstance(images, list):
            images = [images]
        loaded = [load_image(img) if isinstance(img, str) else (
            Image.fromarray(img) if isinstance(img, np.ndarray) else img) for img in images]
        tf = A.Compose([
            A.Resize(self.config['resize_size'], self.config['resize_size'], p=1.0,
                     interpolation=get_interpolation_mode(self.config['interpolation'])),
            A.CenterCrop(self.config['crop_size'],
                         self.config['crop_size'], p=1.0),
            A.Normalize(mean=list(self.mean), std=list(self.std)),
            ToTensorV2(),
        ])
        return torch.stack([tf(image=np.array(img))['image'] for img in loaded])
