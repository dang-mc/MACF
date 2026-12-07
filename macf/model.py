"""MACF three-way confidence routing for paired RGB and infrared detections."""

from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import RTDetrV2Config, RTDetrV2ForObjectDetection
from transformers.modeling_outputs import BackboneOutput, BaseModelOutput

from .settings import CATEGORIES, CONFIG_ROOT

DECODER_LAYERS = (4, 5)


@dataclass(frozen=True)
class FusionOptions:
    encoder: float = .75
    decoder: float = .35
    head: float = .25
    temperature: float = .50
    luminance: float = 1.50
    source_offset: float = 0.
    source_enabled: bool = True
    encoder_enabled: bool = True
    decoder_enabled: bool = True
    head_enabled: bool = True

    def __post_init__(self):
        values = (self.encoder, self.decoder, self.head, self.temperature, self.luminance, self.source_offset)
        if not all(math.isfinite(value) for value in values) or self.temperature <= 0:
            raise ValueError('Fusion settings must be finite and temperature must be positive.')


@dataclass
class PairState:
    intensity: torch.Tensor | None = None
    difference: list[torch.Tensor] = field(default_factory=list)
    memory: tuple[torch.Tensor, torch.Tensor] | None = None
    final_reads: tuple[torch.Tensor, torch.Tensor] | None = None


CURRENT_PAIR = ContextVar('macf_pair')


class PairedStem(nn.Module):
    def __init__(self, convolution):
        super().__init__()
        self.rgb = convolution
        self.ir = deepcopy(convolution)


class SeparateBackbone(nn.Module):
    """The RGB and IR streams share stage weights and occupy different batch rows."""

    def __init__(self, backbone):
        super().__init__()
        self.original = backbone

    def forward(self, pixel_values):
        rgb, ir = pixel_values.split(3, dim=1)
        CURRENT_PAIR.get().intensity = torch.stack((rgb.mean((1, 2, 3)), ir.mean((1, 2, 3))), dim=1).float()
        stem = self.original.embedder
        first, *remaining = stem.embedder
        joint = torch.cat((first.convolution.rgb(rgb), first.convolution.ir(ir)), dim=0)
        joint = first.activation(first.normalization(joint))
        for layer in remaining:
            joint = layer(joint)
        joint = stem.pooler(joint)
        pyramid = []
        for stage, name in zip(self.original.encoder.stages, self.original.stage_names[1:], strict=True):
            joint = stage(joint)
            if name in self.original.out_features:
                pyramid.append(joint)
        return BackboneOutput(feature_maps=tuple(pyramid))


def modal_gate(spatial):
    if spatial:
        return nn.Sequential(nn.Conv2d(5, 16, 1), nn.SiLU(), nn.Conv2d(16, 2, 1))
    return nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 2))


def confidence_cues(rgb, ir, luminance, gain, axis):
    def response(value):
        return value.float().abs().mean(axis, keepdim=True).log1p()

    r, t = response(rgb), response(ir)
    if axis == 1:
        light = luminance[:, :, None, None].expand(-1, -1, *r.shape[-2:])
    else:
        light = luminance[:, None, :].expand(-1, r.shape[1], -1)
    return torch.cat((r, t, (r - t).abs(), light * gain), dim=axis)


class SourceLogit(nn.Module):
    """Learn a confidence for preserving the unit-weight shared state."""

    def __init__(self, options):
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(6, 8), nn.SiLU(), nn.Linear(8, 1))
        self.luminance = options.luminance
        self.offset = options.source_offset

    def forward(self, shared, rgb, ir, intensity, axis):
        response = shared.float().abs().mean(axis, keepdim=True).log1p()
        cues = confidence_cues(rgb, ir, intensity, self.luminance, axis)
        features = torch.cat((cues, response), dim=axis)
        if axis == 1:
            features = features.movedim(1, -1).contiguous()
        probability = (self.scorer(features) + self.offset).sigmoid()
        return probability.movedim(-1, 1) if axis == 1 else probability


class SpatialFusion(nn.Module):
    def __init__(self, options):
        super().__init__()
        self.options = options
        self.gate = modal_gate(spatial=True)
        self.source_logit = SourceLogit(options)

    def forward(self, shared, rgb, ir, intensity):
        options = self.options
        contrast = rgb - ir
        if not options.encoder_enabled:
            return shared, contrast
        cues = confidence_cues(rgb, ir, intensity, options.luminance, axis=1)
        with torch.autocast(shared.device.type, enabled=False):
            rgb_weight = (self.gate(cues) / options.temperature).softmax(dim=1)[:, :1]
            factor = options.encoder * (rgb_weight - .5)
            if options.source_enabled:
                factor = factor * (1. - self.source_logit(shared, rgb, ir, intensity, axis=1))
        return shared + factor.to(contrast.dtype) * contrast, contrast


class RoutedEncoder(nn.Module):
    """Apply per-position confidence routing after AIFI and before the FPN/PAN paths."""
    def __init__(self, base, options):
        super().__init__()
        self.base = base
        self.router = nn.ModuleList(SpatialFusion(options) for _ in base.in_channels)

    def forward(self, inputs_embeds, *, output_attentions=False, output_hidden_states=False, return_dict=True):
        state = CURRENT_PAIR.get()
        rgb, ir = (list(t) for t in zip(*(f.chunk(2, dim=0) for f in inputs_embeds), strict=True))
        anchor = [r * .5 + t * .5 for r, t in zip(rgb, ir, strict=True)]
        mod = self.base
        hidden = () if output_hidden_states else None
        attn = () if output_attentions else None
        for index, level in enumerate(mod.encode_proj_layers if mod.config.encoder_layers else ()):
            if output_hidden_states:
                hidden += (anchor[level],)
            h, w = anchor[level].shape[-2:]
            flat = anchor[level].flatten(2).transpose(1, 2)
            pos = None if mod.eval_size is not None and not mod.training else (
                mod.build_2d_sincos_position_embedding(w, h, mod.encoder_hidden_dim,
                                                       mod.positional_encoding_temperature,
                                                       device=flat.device, dtype=flat.dtype))
            out = mod.encoder[index](flat, pos_embed=pos, output_attentions=output_attentions)
            anchor[level] = out[0].transpose(1, 2).reshape(-1, mod.encoder_hidden_dim, h, w).contiguous()
            if output_attentions:
                attn += (out[1],)
            if output_hidden_states:
                hidden += (anchor[level],)
        for i, (a, r, t) in enumerate(zip(anchor, rgb, ir, strict=True)):
            anchor[i], contrast = self.router[i](a, r, t, state.intensity)
            state.difference.append(contrast)

        fpn = [anchor[-1]]
        for j, (lateral, block) in enumerate(zip(mod.lateral_convs, mod.fpn_blocks, strict=True)):
            top = lateral(fpn[-1])
            fpn[-1] = top
            up = F.interpolate(top, scale_factor=2., mode='nearest')
            fpn.append(block(torch.cat((up, anchor[mod.num_fpn_stages-j-1]), dim=1)))
        fpn.reverse()
        pan = [fpn[0]]
        for j, (down, block) in enumerate(zip(mod.downsample_convs, mod.pan_blocks, strict=True)):
            pan.append(block(torch.cat((down(pan[-1]), fpn[j+1]), dim=1)))
        if not return_dict:
            return tuple(v for v in (pan, hidden, attn) if v is not None)
        return BaseModelOutput(last_hidden_state=pan, hidden_states=hidden, attentions=attn)


class QueryFusion(nn.Module):
    """Route two attention reads that use the same query and reference points."""

    def __init__(self, base, layer, options):
        super().__init__()
        self.base = base
        self.layer = layer
        self.options = options
        self.gate = modal_gate(spatial=False)
        self.source_logit = SourceLogit(options)

    def forward(self, *, hidden_states, encoder_hidden_states, **kwargs):
        state = CURRENT_PAIR.get()
        for key in ('position_embeddings', 'reference_points'):
            if kwargs[key] is not None:
                kwargs[key] = torch.cat((kwargs[key], kwargs[key]), dim=0)
        mixed, attention = self.base(hidden_states=torch.cat((hidden_states, hidden_states)),
                                     encoder_hidden_states=torch.cat(state.memory), **kwargs)
        rgb, ir = mixed.chunk(2, dim=0)
        if self.layer == DECODER_LAYERS[-1]:
            state.final_reads = (rgb, ir)
        options = self.options
        weights = None if attention is None else attention.chunk(2, dim=0)[0]
        if not options.decoder_enabled:
            shared = (rgb.float() + ir.float()) * .5
            return shared.to(rgb.dtype), weights
        cues = confidence_cues(rgb, ir, state.intensity, options.luminance, axis=-1)
        with torch.autocast(rgb.device.type, enabled=False):
            rgb_weight = (self.gate(cues) / options.temperature).softmax(dim=-1)[..., :1]
            if options.source_enabled:
                shared = (rgb.float() + ir.float()) * .5
                source_weight = self.source_logit(shared, rgb, ir, state.intensity, axis=-1)
        # Preserve the native BF16 interpolation used in the test checkpoint.
        fused = torch.lerp(ir, rgb, rgb_weight.to(rgb.dtype))
        if options.source_enabled:
            fused = torch.lerp(fused.float(), shared, source_weight).to(fused.dtype)
        return fused, weights


class RoutedDecoder(nn.Module):
    def __init__(self, base, input_projection, options):
        super().__init__()
        self.base = base
        self.memory_scale = options.decoder
        # The native detector owns these layers. Do not register a second copy.
        object.__setattr__(self, 'projection', input_projection)
        for layer in DECODER_LAYERS:
            cell = base.layers[layer]
            cell.encoder_attn = QueryFusion(cell.encoder_attn, layer, options)

    def forward(self, *args, encoder_hidden_states, **kwargs):
        state = CURRENT_PAIR.get()
        levels = []
        for v, projection in zip(state.difference, self.projection, strict=True):
            # Apply the linear part of Conv + eval BatchNorm to R-I; subtracting
            # two projected maps cancels the bias and running mean exactly.
            conv, norm = projection
            contrast = F.conv2d(v, conv.weight, None, conv.stride, conv.padding, conv.dilation, conv.groups)
            bn_scale = (norm.weight * (norm.running_var + norm.eps).rsqrt()).to(contrast.dtype)
            levels.append((contrast * bn_scale[None, :, None, None]).flatten(2).transpose(1, 2))
        delta = self.memory_scale * torch.cat(levels, dim=1).to(encoder_hidden_states.dtype)
        state.memory = (encoder_hidden_states + delta, encoder_hidden_states - delta)
        return self.base(*args, encoder_hidden_states=encoder_hidden_states, **kwargs)


class ConfidenceHead(nn.Module):
    def __init__(self, options):
        super().__init__()
        self.options = options
        self.gate = modal_gate(spatial=False)
        self.source_logit = SourceLogit(options)

    def forward(self, query, rgb_read, ir_read, intensity):
        options = self.options
        if not options.head_enabled:
            return query
        contrast = (rgb_read.float() - ir_read.float()) * (options.head / 2)
        rgb, ir = query.float() + contrast, query.float() - contrast
        cues = confidence_cues(rgb, ir, intensity, options.luminance, axis=-1)
        with torch.autocast(query.device.type, enabled=False):
            rgb_weight = (self.gate(cues) / options.temperature).softmax(dim=-1)[..., :1]
        factor = 2 * rgb_weight - 1
        if options.source_enabled:
            # The Source MLP sees its own views, preserving the training gradient path.
            contrast = (rgb_read.float() - ir_read.float()) * (options.head / 2)
            sr, si = query.float() + contrast, query.float() - contrast
            with torch.autocast(query.device.type, enabled=False):
                keep = 1. - self.source_logit(query, sr, si, intensity, axis=-1)
            factor = factor * keep
        return query + (factor * contrast).to(query.dtype)


def fuse_before_heads(layer, args, result):
    state = CURRENT_PAIR.get()
    merged = layer.head_confidence(result[0], *state.final_reads, state.intensity)
    return (merged, *result[1:])


def corners(box, angle):
    u = torch.stack((angle.cos(), angle.sin()), -1) * box[..., 2:3] / 2
    v = torch.stack((-angle.sin(), angle.cos()), -1) * box[..., 3:4] / 2
    return box[..., :2].unsqueeze(-2) + torch.stack((u + v, u - v, -u - v, -u + v), -2)


class MACF(nn.Module):
    """Use one shared RT-DETRv2 detector and six three-way confidence routers."""

    def __init__(self, options=FusionOptions()):
        super().__init__()
        config = RTDetrV2Config.from_json_file(str(CONFIG_ROOT/'rtdetrv2-r50vd.json'))
        config.id2label = dict(enumerate(CATEGORIES))
        config.label2id = {name: index for index, name in config.id2label.items()}
        config.num_denoising = 0
        self.detector = RTDetrV2ForObjectDetection(config)
        net = self.detector.model
        stem = net.backbone.model.embedder
        stem.embedder[0].convolution = PairedStem(stem.embedder[0].convolution)
        stem.num_channels = 6
        net.backbone.model = SeparateBackbone(net.backbone.model)
        net.encoder = RoutedEncoder(net.encoder, options)
        net.decoder = RoutedDecoder(net.decoder, net.decoder_input_proj, options)
        final = net.decoder.base.layers[-1]
        final.head_confidence = ConfidenceHead(options)
        final.register_forward_hook(fuse_before_heads)
        self.oriented = nn.ModuleList(nn.Linear(config.d_model, 6) for _ in range(config.decoder_layers))

    def native(self, pixels):
        token = CURRENT_PAIR.set(PairState())
        try:
            return self.detector(pixel_values=pixels, labels=None, return_dict=True)
        finally:
            CURRENT_PAIR.reset(token)

    def forward(self, pixels):
        result = self.native(pixels)
        offset = self.oriented[-1](result.intermediate_hidden_states[:, -1]).float()
        reference = result.intermediate_reference_points[:, -1].float().clamp(1e-6, 1-1e-6)
        box = (reference.logit() + offset[..., :4]).sigmoid()
        angle = .5 * torch.atan2(offset[..., 4], offset[..., 5])
        return dict(logits=result.logits, polygons=corners(box, angle))
