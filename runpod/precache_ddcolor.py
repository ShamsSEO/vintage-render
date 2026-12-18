#!/usr/bin/env python3
# Pre-download the DDColor model so it is baked into the Docker image (no runtime download).
import sys, os
sys.path.insert(0, "/opt/vintage/pipeline/runpod/ddcolor")
from ddcolor import DDColor
from huggingface_hub import PyTorchModelHubMixin
class DDColorHF(DDColor, PyTorchModelHubMixin):
    def __init__(self, config=None, **kw):
        if isinstance(config, dict): kw = {**config, **kw}
        super().__init__(**kw)
m = DDColorHF.from_pretrained("piddnad/ddcolor_modelscope")
print("DDColor model cached OK")
