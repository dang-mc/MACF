"""Genuine paper mechanisms wired to a common RT-DETRv2 detector.

These are explicitly adapted interfaces, not the authors' original detectors.
No native detection head or trained native checkpoint is used.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_outputs import BackboneOutput, BaseModelOutput

from . import native_modules as native
from .registry_support import build as common_build

METHODS = ('C2Former-RTDETRv2-adapted', 'CALNet-RTDETRv2-adapted',
           'E2E-MFD-RTDETRv2-adapted', 'M2D-LIF-RTDETRv2-adapted')


class C2Stage(nn.Module):
    def __init__(self, index):
        super().__init__()
        c, d, h, g = (256,512,1024,2048)[index], (96,192,384,768)[index], (3,6,12,24)[index], (1,2,3,6)[index]
        project = lambda a,b: nn.Sequential(nn.Conv2d(a,b,1), nn.ReLU())
        self.vis_in, self.ir_in = project(c,d), project(c,d)
        self.vis_out, self.ir_out = project(d,c), project(d,c)
        self.core = native.c2()[0]['C2Former']((160//2**index,)*2,
            (160//2**index,)*2, h,d//h,g,0.,0.,3,2.,False,index)

    def forward(self, rgb, ir):
        a,b = self.core(self.vis_in(rgb), self.ir_in(ir))
        # Author cross residual direction, including feedback into next stage.
        return rgb+self.ir_out(b), ir+self.vis_out(a)


class CALStage(nn.Module):
    def __init__(self, index):
        super().__init__()
        c, d = (512,1024,2048)[index], (256,512,1024)[index]
        anchors, ratio, size = (40,20,10)[index], (4,2,1)[index], (80,40,20)[index]
        self.rgb_in, self.ir_in = nn.Conv2d(c,d,1), nn.Conv2d(c,d,1)
        self.rgb_out, self.ir_out = nn.Conv2d(d,c,1), nn.Conv2d(d,c,1)
        self.core = native.cal()[0]['GPT'](d,ratio,anchors,anchors,6,size)

    def forward(self, rgb, ir):
        a,b = self.core((self.rgb_in(rgb), self.ir_in(ir)))
        # Native GPT (NAM/CBAM/conflict maps) plus native Add2 residuals.
        # The author's shared map_rgb_2 on the IR branch is preserved.
        return rgb+self.rgb_out(a), ir+self.ir_out(b)


class PairedBackbone(nn.Module):
    def __init__(self, backbone, method):
        super().__init__()
        self.rgb = backbone
        self.ir = None if method.startswith('E2E') else copy.deepcopy(backbone)
        self.method = method
        self.out_indices = backbone.out_indices
        self.out_features = backbone.out_features
        self.channels = backbone.channels
        self.stage_names = backbone.stage_names
        self.config = copy.deepcopy(backbone.config)
        if method.startswith('C2'):
            self.mechanisms = nn.ModuleList([C2Stage(j) for j in range(4)])
        elif method.startswith('CAL'):
            self.mechanisms = nn.ModuleList([CALStage(j) for j in range(3)])
        elif method.startswith('M2D'):
            n = native.m2()[0]
            self.lif = n['LIF']()
            self.mechanisms = nn.ModuleList([n['LIFAdd'](j) for j in (3,4,5)])
        self.rgb_features = self.ir_features = ()

    def forward(self, pixel_values, **kwargs):
        assert pixel_values.shape[1] == 6
        ir_backbone = self.rgb if self.ir is None else self.ir
        a = self.rgb.embedder(pixel_values[:,:3])
        b = ir_backbone.embedder(pixel_values[:,3:])
        weight = self.lif(pixel_values[:,:3]) if self.method.startswith('M2D') else None
        outputs, ra, rb = [], [], []
        for j,(sa,sb) in enumerate(zip(self.rgb.encoder.stages,ir_backbone.encoder.stages)):
            a,b = sa(a),sb(b)
            if self.method.startswith('C2'):
                a,b = self.mechanisms[j](a,b)
            elif self.method.startswith('CAL') and j >= 1:
                a,b = self.mechanisms[j-1](a,b)
            if j >= 1:
                ra.append(a);rb.append(b)
                if self.method.startswith('M2D'):
                    outputs.append(self.mechanisms[j-1]((b,a,weight)))
                elif self.method.startswith('E2E'):
                    # Both batches enter the same Hybrid Encoder; summed there.
                    outputs.append(torch.cat((a,b),dim=0))
                else:
                    outputs.append(a+b)
        self.rgb_features, self.ir_features = tuple(ra),tuple(rb)
        return BackboneOutput(feature_maps=tuple(outputs),hidden_states=None,attentions=None)

    def clear_features(self):
        self.rgb_features = self.ir_features = ()


class E2EEncoder(nn.Module):
    """Shared Hybrid Encoder on both modalities, then native additive fusion."""
    def __init__(self, encoder):
        super().__init__()
        self.common = encoder
        self.features = ()

    def forward(self, features, **kwargs):
        # Separate calls preserve per-modality BN semantics, not a 2B batch.
        assert features[0].shape[0] % 2 == 0
        a,b = [],[]
        for feature in features:
            x,y = feature.chunk(2,dim=0);a.append(x);b.append(y)
        oa,ob = self.common(a,**kwargs),self.common(b,**kwargs)
        self.features = tuple(x+y for x,y in zip(oa.last_hidden_state,ob.last_hidden_state))
        return BaseModelOutput(last_hidden_state=self.features, hidden_states=None, attentions=None)


class E2EProjection(nn.Module):
    def __init__(self, common):
        super().__init__()
        self.common = common

    def forward(self, value):
        a,b = value.chunk(2,dim=0)
        return torch.cat((self.common(a),self.common(b)),dim=0)


class M2DDistillation(nn.Module):
    def __init__(self, channels=(512,1024,2048)):
        super().__init__()
        n = native.m2()[0]
        self.rgb = n['FeatureLoss'](channels,channels,distiller='CWD')
        self.ir = n['FeatureLoss'](channels,channels,distiller='CWD')
        self.rgb_to_ir = n['CrossAttentionLoss'](channels,channels)
        self.ir_to_rgb = n['CrossAttentionLoss'](channels,channels)
        self.state_registration = native.register_native_state(self)

    def forward(self, rgb, ir, teacher_rgb, teacher_ir, epoch, epochs=40):
        d = self.rgb(rgb,teacher_rgb)+self.ir(ir,teacher_ir)
        c = self.rgb_to_ir(ir,teacher_rgb)+self.ir_to_rgb(rgb,teacher_ir)
        # Author epoch cosine decay: 1 -> .1, common CWD weight .8.
        import math
        weight = .8*((1-math.cos(epoch*math.pi/epochs))/2*(.1-1)+1)
        return weight*(d+c),dict(cwd=d,cross_modal=c,weight=weight)


class AdaptedDetector(nn.Module):
    def __init__(self, method, seed=42):
        super().__init__()
        assert method in METHODS
        self.method = method
        # Build with RGB first: each copied stream receives all COCO tensors.
        self.common = common_build('rgb',seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            m = self.common.detector.model
            m.backbone.model = PairedBackbone(m.backbone.model,method)
            if method.startswith('E2E'):
                m.encoder_input_proj = nn.ModuleList([E2EProjection(p) for p in m.encoder_input_proj])
                m.encoder = E2EEncoder(m.encoder)
                n = native.e2()[0]
                self.fusion = n['FusionNet'](3,False)
                self.fusion_loss = n['DetcropPixelLoss']()
                self.state_registration = native.register_native_state(self.fusion)+native.register_native_state(self.fusion_loss)
            elif method.startswith('M2D'):
                self.distillation = M2DDistillation()

    @property
    def paired(self):
        return self.common.detector.model.backbone.model

    def forward(self, pixels, targets=None):
        out = self.common(pixels,targets)
        if self.method.startswith('E2E') and targets is not None:
            # Raw RGB (0..1) and first IR channel, exactly registered common input.
            ir,rgb = pixels[:,3:4].float(),pixels[:,:3].float()
            v = rgb.max(dim=1,keepdim=True).values  # HSV V for RGB in [0,1].
            features = self.common.detector.model.encoder.features
            _,weights = self.fusion((*features,features[-1]),torch.cat((ir,rgb),1))
            fused = weights[:,:1]*ir+weights[:,1:]*v
            mask = torch.zeros_like(fused)
            h,w = mask.shape[-2:]
            for batch,t in enumerate(targets):
                # Native horizontal envelope of each source oriented rectangle.
                for polygon in t['corners'].detach():
                    lo = (polygon.min(0).values*polygon.new_tensor([w,h])).long()
                    hi = (polygon.max(0).values*polygon.new_tensor([w,h])).long()
                    x0,y0 = lo.tolist();x1,y1 = hi.tolist()
                    mask[batch,:,max(y0,0):min(y1,h),max(x0,0):min(x1,w)] = 1
            s,g,p = self.fusion_loss(fused,v,ir,mask)
            out['detection_loss'] = out['loss']
            out['fusion_loss'] = 10*(s+g+p)
            out['loss'] = out['detection_loss']+out['fusion_loss']
        return out

    def clear_features(self):
        self.paired.clear_features()
        if self.method.startswith('E2E'):
            self.common.detector.model.encoder.features = ()

    def shared_parameters(self):
        m = self.common.detector.model
        return [p for module in (m.backbone,m.encoder_input_proj,m.encoder)
                for p in module.parameters() if p.requires_grad]


def e2e_backward(model, out, iteration, divisor=1., balance_state=None):
    """Author 1000-optimizer-step branch; accumulate task gradients first.

    Use author Procrustes solver and create_graph=True, explicit RT-DETR shared
    parameter list in place of the framework's wrapped backbone/neck interface.
    """
    if iteration < 1000 or iteration % 1000:
        (out['loss']/divisor).backward()
        return False
    shared = model.shared_parameters()
    losses = [out['fusion_loss']/divisor,out['detection_loss']/divisor]
    rows = []
    for loss in losses:
        g = torch.autograd.grad(loss,shared,create_graph=True,retain_graph=True,allow_unused=True)
        rows.append(torch.cat([v.flatten() if v is not None else torch.zeros_like(p).flatten()
                               for p,v in zip(shared,g)]))
    matrix=torch.stack(rows,dim=1).detach()
    if balance_state is not None:
        if 'matrix' not in balance_state:balance_state['matrix']=matrix
        else:balance_state['matrix'].add_(matrix)
        (sum(losses)).backward()
        return True
    aligned,_,_ = native.e2()[0]['ProcrustesSolver'].apply(matrix[None],'min')
    # Normal backward supplies task-specific gradients. Replace this microbatch's
    # shared contribution, keeping any earlier accumulated microbatch gradients.
    previous = [None if p.grad is None else p.grad.detach().clone() for p in shared]
    (sum(losses)).backward()
    grad = aligned[0].sum(-1).detach()
    offset = 0
    for p,old in zip(shared,previous):
        n = p.numel()
        if p.grad is not None:
            value = grad[offset:offset+n].view_as(p)
            p.grad.copy_(value if old is None else old+value)
        offset += n
    return True


def finish_e2e_balance(model, balance_state):
    """Apply author Procrustes to the accumulated logical-batch task matrix."""
    matrix=balance_state.pop('matrix',None)
    if matrix is None:return False
    aligned,_,_=native.e2()[0]['ProcrustesSolver'].apply(matrix[None],'min')
    grad=aligned[0].sum(-1);offset=0
    for param in model.shared_parameters():
        count=param.numel()
        if param.grad is not None:param.grad.copy_(grad[offset:offset+count].view_as(param))
        offset+=count
    return True
