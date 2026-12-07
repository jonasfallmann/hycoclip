"""
conformance_adapter.py for hycoclip (reference example for other repos).

Copy to the repo root as `conformance_adapter.py`. Imported only by the shared
`dtype_checker.py`; training never imports it. It mirrors the forward call in
`scripts/train.py:162-176` exactly, minus the autocast context (the checker opens
the training autocast) and minus data loading (random images, fixed captions).
"""
from __future__ import annotations

import os

import torch

from hycoclip.config import LazyConfig, LazyFactory
from hycoclip.models import HyCoCLIP
from hycoclip.tokenizer import Tokenizer

REPO = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = "configs/train_hycoclip_vit_s.py"

# Fixed, moderate-length captions and phrases. One box (parent) per image, as the
# training mapper draws one random box per image (webdataset_mapper.py:124-130).
CAPTIONS = [
    "a brown dog running across a green park on a sunny afternoon",
    "two people riding bicycles along a river path in the city",
    "a plate of pasta with tomato sauce and fresh basil leaves",
    "a red car parked in front of an old brick building",
    "a cat sleeping on a wooden chair next to the window",
    "children playing football on a sandy beach at sunset",
    "a bowl of fruit with apples bananas and oranges on a table",
    "a tall lighthouse standing on rocks above the stormy sea",
    "a woman reading a book on a bench under a large tree",
    "a bus driving down a busy street full of shops",
    "snow covered mountains reflected in a calm blue lake",
    "a man cooking vegetables in a small restaurant kitchen",
    "a group of ducks swimming in a pond near tall grass",
]
PHRASES = [
    "a brown dog", "two people", "a plate of pasta", "a red car", "a cat",
    "children", "a bowl of fruit", "a tall lighthouse", "a woman", "a bus",
    "snow covered mountains", "a man", "a group of ducks",
]


def build(device: torch.device, batch_size: int, config: str | None = None):
    cfg = LazyConfig.load(os.path.join(REPO, config or DEFAULT_CONFIG))
    # Pass the device explicitly: build_model otherwise calls torch.cuda.current_device().
    model = LazyFactory.build_model(cfg, device)  # world size 1 -> no DDP wrapper, as on 1 GPU
    model.train()
    tokenizer = Tokenizer()

    def pick(items: list[str]) -> list[str]:
        return [items[i % len(items)] for i in range(batch_size)]

    def run():
        images = torch.rand(batch_size, 3, 224, 224, device=device)  # pixels in [0, 1], like ToTensor
        tokens = tokenizer(pick(CAPTIONS))
        if isinstance(model, HyCoCLIP):
            box_images = torch.rand(batch_size, 3, 224, 224, device=device)
            box_tokens = tokenizer(pick(PHRASES))
            return model(images, box_images, tokens, box_tokens)
        return model(images, tokens)

    return run
