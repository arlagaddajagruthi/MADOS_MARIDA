# Copyright (c) OpenMMLab. All rights reserved.
# Trimmed for MariNeXt: only the modules MariNeXt uses are kept.
from .base import BaseSegmentor
from .encoder_decoder import EncoderDecoder

__all__ = ['BaseSegmentor', 'EncoderDecoder']
