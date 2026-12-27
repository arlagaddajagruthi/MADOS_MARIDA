"""
SegFormer-B0 from the HuggingFace transformers library (SegformerForSemanticSegmentation), for multispectral input.

The library's default SegformerConfig is the B0 model of Xie et al. (2021), "SegFormer: Simple and Efficient Design
for Semantic Segmentation with Transformers", NeurIPS: MiT-B0 encoder (embed dims 32 / 64 / 160 / 256, depths 2 x 4,
heads 1 / 2 / 5 / 8, spatial-reduction ratios 8 / 4 / 2 / 1) and the all-MLP decoder (256 channels).
Only two settings are changed: num_channels (11 or 19 input bands instead of RGB) and num_labels (the classes).

  * Trained from scratch (random initialisation, no ImageNet weights): the pretrained MiT weights expect 3 RGB
    channels, and MariNeXt is also trained from scratch on MADOS / MARIDA, so both models learn from the same data.
  * attn_implementation='eager': plain softmax(q k^T / sqrt(d)) v. The default fused SDPA kernels can be
    non-deterministic in the backward pass and cannot return the attention maps saved by the test stage.
  * The wrapper returns raw logits at 1/4 of the input resolution, as MariNeXt, so the training / test engine
    (a copy of the MariNeXt engine) is used unchanged. The library's own loss (labels=...) is not used.
"""
import torch.nn as nn
from transformers import SegformerConfig, SegformerForSemanticSegmentation

MODEL_NAME = 'SegFormer-B0 (HuggingFace transformers)'


class SegFormer(nn.Module):
    def __init__(self, in_chans, num_classes):
        super().__init__()
        cfg = SegformerConfig(num_channels=in_chans, num_labels=num_classes)          # defaults = B0
        self.net = SegformerForSemanticSegmentation._from_config(cfg, attn_implementation='eager')

    def forward(self, x, return_intermediate=False):
        if not return_intermediate:
            return self.net(pixel_values=x).logits
        o = self.net(pixel_values=x, output_hidden_states=True, output_attentions=True)
        inter = {f'encoder_stage{i + 1}': h for i, h in enumerate(o.hidden_states)}
        inter['logits_quarter_res'] = o.logits
        attns = {f'stage{i // 2 + 1}_block{i % 2 + 1}': a for i, a in enumerate(o.attentions)}   # 2 blocks per stage (B0)
        return o.logits, inter, attns


def build_model(in_chans, num_classes):
    return SegFormer(in_chans, num_classes)


def count_parameters(model):
    net = model.net
    rows = [('encoder (MiT-B0)', sum(p.numel() for p in net.segformer.parameters())),
            ('decode_head (all-MLP)', sum(p.numel() for p in net.decode_head.parameters()))]
    return rows, sum(p.numel() for p in model.parameters())
