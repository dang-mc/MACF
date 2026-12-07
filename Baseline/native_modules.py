"""Isolated author modules: select definitions, never import a YOLO registry.

Arithmetic comes from the registered author files.  The adapter only changes
device construction and registers previously unregistered state.  Source files
are never edited.  Full-file and definition digests are exported for freezing.
"""
import ast
import copy
import hashlib
import math
from functools import lru_cache
from pathlib import Path

import einops
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .upstream import SOURCES, load_verified_source
C2 = SOURCES / 'C2Former-source/mmrotate/models/backbones/c2former_resnet.py'
CAL = SOURCES / 'CALNet/models/common.py'
M2 = SOURCES / 'M2D-LIF-source/ultralytics'
E2 = SOURCES / 'E2E-MFD-source/mmrotate'


class CPUCUDA:
    """Construct native modules on CPU; .to(device) is explicit afterwards."""
    @staticmethod
    def is_available():
        return False


class ConstructionTorch:
    cuda = CPUCUDA()
    def __getattr__(self, name):
        return getattr(torch, name)


class ConvModule(nn.Module):
    """The sole MMCV ConvModule configuration used by author FusionNet.

    Conv(1x1, bias=False) -> BN(eps=1e-5,momentum=.1) -> inplace ReLU.
    Native-vs-port fixtures also check this against the installed MMCV runtime.
    """
    def __init__(self, c1, c2, kernel_size, norm_cfg, act_cfg):
        super().__init__()
        assert kernel_size == 1
        assert norm_cfg == dict(type='BN', requires_grad=True)
        assert act_cfg == dict(type='ReLU')
        self.conv = nn.Conv2d(c1, c2, 1, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.activate = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.activate(self.bn(self.conv(x)))


class CPUDeviceDefaults(ast.NodeTransformer):
    """Only the hard-coded LapLoss constructor device, not tensor math."""
    def visit_Call(self, node):
        node = self.generic_visit(node)
        if (isinstance(node.func, ast.Attribute) and
                isinstance(node.func.value, ast.Name) and
                node.func.value.id == 'torch' and node.func.attr == 'device' and
                len(node.args) == 1 and isinstance(node.args[0], ast.Constant) and
                node.args[0].value == 'cuda'):
            node.args[0] = ast.copy_location(ast.Constant('cpu'), node.args[0])
        return node


def definitions(path, roots, namespace=None, cpu_defaults=False):
    """Compile transitive definition closure, retaining last global bindings.

    No imports, decorators from unrelated registries, file IO, or training code
    are executed.  Forward-referenced classes resolve in the same namespace.
    """
    text = load_verified_source(Path(path))
    tree = ast.parse(text)
    mapping = {n.name: n for n in tree.body
               if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    selected = set()
    def visit(name):
        if name not in mapping or name in selected:
            return
        selected.add(name)
        for n in ast.walk(mapping[name]):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                visit(n.id)
    for name in roots:
        assert name in mapping, (path, name)
        visit(name)
    nodes = [copy.deepcopy(mapping[n]) for n in selected]
    nodes.sort(key=lambda n: n.lineno)
    code = ast.Module(body=nodes, type_ignores=[])
    if cpu_defaults:
        code = CPUDeviceDefaults().visit(code)
    ns = dict(torch=ConstructionTorch(), nn=nn, F=F, np=np, math=math,
              einops=einops, init=nn.init, Sequential=nn.Sequential, exp=math.exp,
              Variable=torch.autograd.Variable, ConvModule=ConvModule,
              __name__='unified_native_isolated')
    if namespace:
        ns.update(namespace)
    exec(compile(ast.fix_missing_locations(code), str(path), 'exec'), ns)
    provenance = dict(path=str(path), file_sha256=hashlib.sha256(text.encode()).hexdigest(),
                      cpu_device_defaults=cpu_defaults, definitions={
        n: hashlib.sha256(ast.get_source_segment(text, mapping[n]).encode()).hexdigest()
        for n in sorted(selected)})
    return ns, provenance


@lru_cache(None)
def c2():
    return definitions(C2, ['C2Former', 'ModalityNorm'])


@lru_cache(None)
def cal():
    return definitions(CAL, ['GPT'])


@lru_cache(None)
def m2():
    conv, pc = definitions(M2/'nn/modules/conv.py', ['Conv'])
    lif, pl = definitions(M2/'nn/modules/block.py', ['LIF', 'LIFAdd'], {'Conv':conv['Conv']})
    kd, pk = definitions(M2/'engine/trainer.py', ['FeatureLoss', 'CrossAttentionLoss'])
    return dict(**{k:lif[k] for k in ['LIF', 'LIFAdd']},
                **{k:kd[k] for k in ['FeatureLoss', 'CrossAttentionLoss', 'CWDLoss', 'CADLoss']}), [pc, pl, pk]


@lru_cache(None)
def e2():
    fusion, pf = definitions(E2/'models/detectors/fusion.py', ['FusionNet'])
    ssim, ps = definitions(E2/'models/detectors/pytorch_ssim/__init__.py', ['ssim'])
    loss, pl = definitions(E2/'models/detectors/loss.py', ['DetcropPixelLoss'],
                           {'ssim':ssim['ssim']}, cpu_defaults=True)
    solver, pg = definitions(E2/'adm/optim/aligned/solver.py', ['ProcrustesSolver'])
    return dict(FusionNet=fusion['FusionNet'], DetcropPixelLoss=loss['DetcropPixelLoss'],
                ProcrustesSolver=solver['ProcrustesSolver']), [pf, ps, pl, pg]


def register_native_state(module):
    """Preserve values/formulas while making device, optimizer, EMA state visible."""
    changes = []
    for prefix, child in list(module.named_modules()):
        for name, value in list(child._buffers.items()):
            if value is not None and value.requires_grad:
                del child._buffers[name]
                child.register_parameter(name, nn.Parameter(value.detach()))
                changes.append(dict(name=prefix+'.'+name, change='trainable_buffer_to_parameter'))
        for name, value in list(vars(child).items()):
            if isinstance(value, list) and value and all(isinstance(v, nn.Module) for v in value):
                setattr(child, name, nn.ModuleList(value))
                changes.append(dict(name=prefix+'.'+name, change='module_list_registered'))
    return changes
