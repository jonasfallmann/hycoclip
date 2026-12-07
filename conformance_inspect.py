"""
CPU inspection for CONFORMANCE.md (REPRO_CHECKLIST.md, instruction 3).

Training never imports this file. It builds each training config's model and
optimizer exactly as scripts/train.py:129-132 does (LazyFactory), on the CPU, and
prints: parameter groups with weight decay and names, learnable scalars with the
value the forward pass uses, the LR at selected optimizer steps (scheduler stepped
as in scripts/train.py:179-189), pixel normalisation buffers, encoder facts and
init statistics. It also checks config inheritance and overrides (seed, shards,
amp_dtype, smoke-run schedule), the train.py:166 dispatch on a DDP-wrapped model,
and a checkpoint save/resume round trip (6.1).

    conda run -n hvlm python conformance_inspect.py > conformance_inspect.txt
"""
from __future__ import annotations

import math
import os
import sys
import warnings

import torch
from torch import nn

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
os.chdir(REPO)

import timm  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from hycoclip.config import LazyConfig, LazyFactory  # noqa: E402
from hycoclip.models import HyCoCLIP, MERU  # noqa: E402

CONFIGS = [
    "configs/train_clip_vit_s.py",
    "configs/train_clip_vit_b.py",
    "configs/train_meru_vit_s.py",
    "configs/train_meru_vit_b.py",
    "configs/train_hycoclip_vit_s.py",
    "configs/train_hycoclip_vit_b.py",
]
LR_STEPS = [1, 2, 4000, 4001, 250000, 500000]
SHARDS = "/restricteddata/hypeme/grit/grit-processed-031226/coyo_*/*.tar"
DEVICE = torch.device("cpu")


def tf32_state() -> dict:
    m = torch.backends.cuda.matmul
    return {
        "cuda.matmul.allow_tf32": m.allow_tf32,
        "cuda.matmul.fp32_precision": getattr(m, "fp32_precision", None),
        "cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn.conv.fp32_precision": getattr(getattr(torch.backends.cudnn, "conv", None), "fp32_precision", None),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def section(title: str) -> None:
    print(f"\n---- {title}")


def stat(t: torch.Tensor) -> str:
    t = t.detach().float()
    return f"mean {t.mean().item():+.5f} std {t.std().item():.5f}" if t.numel() > 1 else f"value {t.item():.6f}"


def inspect_config(path: str) -> None:
    print("\n" + "=" * 100 + f"\n{path}\n" + "=" * 100)
    cfg = LazyConfig.load(path)
    torch.manual_seed(0)
    model = LazyFactory.build_model(cfg, DEVICE)  # device passed explicitly; world size 1 -> no DDP
    model.train()

    section("resolved config (model, optim, train)")
    print(OmegaConf.to_yaml(OmegaConf.create({k: cfg[k] for k in ("model", "optim", "train")}), resolve=True))

    section("model class and pixel normalisation buffers (1.3)")
    print(f"class {type(model).__name__}")
    print(f"pixel_mean {model.pixel_mean.flatten().tolist()}  pixel_std {model.pixel_std.flatten().tolist()}")

    section("image encoder (2.1)")
    v = model.visual
    print(f"type {type(v).__module__}.{type(v).__name__}  embed_dim {v.embed_dim}  depth {len(v.blocks)}  "
          f"heads {v.blocks[0].attn.num_heads}  patch {v.patch_embed.patch_size}  global_pool {v.global_pool!r}  "
          f"cls_token {v.cls_token is not None}  reg_tokens {getattr(v, 'num_reg_tokens', 0)}  "
          f"num_classes {v.num_classes}  head {type(v.head).__name__}")
    print(f"pos_embed shape {tuple(v.pos_embed.shape)} requires_grad {v.pos_embed.requires_grad}  "
          f"cls row all zero {bool((v.pos_embed[0, 0] == 0).all())}")
    norms = sorted({(type(m).__module__ + '.' + type(m).__name__, getattr(m, 'eps', None))
                    for m in v.modules() if 'norm' in type(m).__name__.lower()})
    print(f"norm layers {norms}")
    drops = sorted({(n.split('.')[-1], m.p) for n, m in v.named_modules() if isinstance(m, nn.Dropout)})
    dpath = sorted({type(m).__name__ for n, m in v.named_modules() if 'drop_path' in n})
    print(f"dropout modules {drops}  drop_path modules {dpath}  ls1 {type(v.blocks[0].ls1).__name__}  "
          f"qkv bias {v.blocks[0].attn.qkv.bias is not None}  act {type(v.blocks[0].mlp.act).__name__}")
    print(f"pretrained_cfg {getattr(v, 'pretrained_cfg', {}).get('architecture', None)!r}")

    section("text encoder (2.2)")
    t = model.textual
    blk = t.resblocks[0]
    print(f"layers {t.layers}  width {t.width}  heads {blk.attn.num_heads}  mlp {blk.mlp.c_fc.out_features}  "
          f"gelu approximate {blk.mlp.gelu.approximate!r}  attn dropout {blk.attn.dropout}  "
          f"context {t.context_length}  vocab {t.vocab_size}  posit_embed learnable {t.posit_embed.requires_grad}")
    print(f"ln eps {sorted({m.eps for m in t.modules() if isinstance(m, nn.LayerNorm)})}  "
          f"ln_final {type(t.ln_final).__name__}  causal mask = strict upper triangle: "
          f"{bool(torch.equal(t.attn_mask, torch.ones_like(t.attn_mask).triu(1)))}")

    section("projections (2.3)")
    print(f"visual_proj {tuple(model.visual_proj.weight.shape)} bias {model.visual_proj.bias}  "
          f"textual_proj {tuple(model.textual_proj.weight.shape)} bias {model.textual_proj.bias}")

    section("init statistics (2.6)")
    W, L = t.width, t.layers
    checks = [
        ("textual.token_embed.weight", 0.02),
        ("textual.posit_embed", 0.01),
        ("textual.resblocks.0.attn.in_proj_weight", W ** -0.5),
        ("textual.resblocks.0.attn.out_proj.weight", (2 * W * L) ** -0.5),
        ("textual.resblocks.0.mlp.c_fc.weight", (2 * W) ** -0.5),
        ("textual.resblocks.0.mlp.c_proj.weight", (2 * W * L) ** -0.5),
        ("textual.resblocks.0.attn.in_proj_bias", 0.0),
        ("textual.resblocks.0.mlp.c_fc.bias", None),
        ("visual_proj.weight", v.embed_dim ** -0.5),
        ("textual_proj.weight", W ** -0.5),
        ("visual.cls_token", 1e-6),
        ("visual.patch_embed.proj.weight", None),
        ("visual.blocks.0.attn.qkv.weight", 0.02),  # timm trunc_normal_(std=.02) cuts at +-2 absolute: std .02
        ("visual.blocks.0.attn.qkv.bias", 0.0),
        ("visual.blocks.0.mlp.fc1.weight", 0.02),
        ("visual.blocks.0.norm1.weight", None),
    ]
    params = dict(model.named_parameters())
    for name, target in checks:
        if name in params:
            tgt = "" if target is None else f"  (target std {target:.5f})"
            print(f"  {name:45s} {stat(params[name])}{tgt}")

    section("learnable scalars (2.5): raw value -> value used by forward")
    for name, p in model.named_parameters():
        if p.numel() == 1:
            print(f"  {name:15s} raw {p.item():+.6f}  exp {math.exp(p.item()):.6f}  requires_grad {p.requires_grad}")
    if isinstance(model, MERU):
        print(f"  curv clamp (log) {model._curv_minmax} -> [{math.exp(model._curv_minmax['min']):.3f}, "
              f"{math.exp(model._curv_minmax['max']):.3f}]  entail_weight {model.entail_weight}")
    print(f"  logit_scale clamp max 4.6052 -> {math.exp(4.6052):.4f}; alphas clamp max 0 -> 1.0 (MERU family)")

    section("optimizer and parameter groups (3.1-3.4)")
    optimizer = LazyFactory.build_optimizer(cfg, model)
    print(f"{type(optimizer).__name__}  defaults lr {optimizer.defaults['lr']} betas {optimizer.defaults['betas']} "
          f"eps {optimizer.defaults['eps']} wd {optimizer.defaults['weight_decay']} amsgrad {optimizer.defaults['amsgrad']}")
    names = {id(p): n for n, p in model.named_parameters()}
    seen = []
    for i, g in enumerate(optimizer.param_groups):
        gnames = [names[id(p)] for p in g["params"]]
        seen += gnames
        print(f"  group {i}: weight_decay {g['weight_decay']}  lr {g['lr']}  betas {g['betas']}  eps {g['eps']}  "
              f"{len(gnames)} params, {sum(p.numel() for p in g['params']):,} elements")
        for n in gnames:
            print(f"      {n}")
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    print(f"  every trainable param in exactly one group: {sorted(seen) == sorted(trainable)}; "
          f"not trained (requires_grad=False): {frozen}")

    section("LR at optimizer.step() k (3.5); scheduler stepped once per iteration as in train.py:189")
    scheduler = LazyFactory.build_lr_scheduler(cfg, optimizer)
    print(f"{type(scheduler).__name__} total_steps {scheduler.tsteps} warmup_steps {scheduler.wsteps}")
    optimizer.step()  # no grads -> no update; only marks the optimizer as stepped, as at iteration 1
    lrs = {}
    for k in range(1, max(LR_STEPS) + 1):
        if k in LR_STEPS:  # the LR this iteration's optimizer.step() uses
            lrs[k] = sorted({g["lr"] for g in optimizer.param_groups})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scheduler.step()
    for k, v_ in lrs.items():
        print(f"  step {k:>6d}: lr {', '.join(f'{x:.6g}' for x in v_)}  (distinct across groups: {len(v_)})")


def check_dataset_and_overrides() -> None:
    print("\n" + "=" * 100 + "\ndataset config, overrides and seed propagation (1.1-1.4, 1.6, 5.1)\n" + "=" * 100)
    for path in CONFIGS:
        cfg = LazyConfig.load(path)
        print(f"{path}: dataset == hycoclip's: "
              f"{OmegaConf.to_yaml(cfg.dataset) == OmegaConf.to_yaml(LazyConfig.load(CONFIGS[-1]).dataset)}  "
              f"train == hycoclip's: {OmegaConf.to_yaml(cfg.train) == OmegaConf.to_yaml(LazyConfig.load(CONFIGS[-1]).train)}")
    cfg = LazyConfig.load(CONFIGS[-2])
    overrides = [f"dataset.tarfiles=[{SHARDS}]", "train.seed=7", "train.ddp_fp16_compression=False"]
    cfg = LazyConfig.apply_overrides(cfg, overrides)
    print(f"overrides {overrides}")
    print(f"  dataset.tarfiles -> {list(cfg.dataset.tarfiles)}  dataset.seed -> {cfg.dataset.seed}  "
          f"train.seed -> {cfg.train.seed}  ddp_fp16_compression -> {cfg.train.ddp_fp16_compression}")
    from hydra.utils import instantiate

    ds = instantiate(cfg.dataset)  # globs the shard pattern (no shards on this machine); reads no data
    print(f"  instantiated {type(ds).__name__}: seed {ds.seed}  buffer_size {ds.buffer_size}  "
          f"infinite_stream {ds.infinite_stream}  tars found here {len(ds.tarfiles)}")
    print(f"  mapper transform: {ds.mapper.image_transform}")
    print(f"  num_workers {cfg.train.num_workers}  total_batch_size {cfg.train.total_batch_size}  "
          f"amp {cfg.train.amp}  cudnn benchmark/deterministic {cfg.train.cudnn_benchmark}/{cfg.train.cudnn_deterministic}")

    # 4.1 switch: default and override, per config.
    for path in CONFIGS:
        print(f"{path}: train.amp_dtype -> {LazyConfig.load(path).train.amp_dtype}")
    cfg = LazyConfig.apply_overrides(LazyConfig.load("configs/train_meru_vit_s.py"), ["train.amp_dtype=float16"])
    print(f"override train.amp_dtype=float16 -> {cfg.train.amp_dtype!r}; "
          f"scaler enabled as in train.py:133: {cfg.train.amp and cfg.train.amp_dtype == 'float16'}")

    # Smoke run (6.5): stop after 50 steps but keep the grid's LR schedule.
    smoke = ["train.num_iterations=50", "optim.lr_scheduler.total_steps=500000"]
    cfg = LazyConfig.apply_overrides(LazyConfig.load("configs/train_meru_vit_s.py"), smoke)
    model = LazyFactory.build_model(cfg, DEVICE)
    sched = LazyFactory.build_lr_scheduler(cfg, LazyFactory.build_optimizer(cfg, model))
    print(f"smoke overrides {smoke} -> num_iterations {cfg.train.num_iterations}, "
          f"scheduler total_steps {sched.tsteps} warmup_steps {sched.wsteps}")


def check_ddp_dispatch() -> None:
    print("\n" + "=" * 100 + "\nscripts/train.py:166 dispatch under DDP (world size > 1 wraps the model)\n" + "=" * 100)
    import re

    import torch.distributed as tdist
    from torch.nn.parallel import DistributedDataParallel

    from hycoclip.tokenizer import Tokenizer

    src = open("scripts/train.py").read().splitlines()
    line_no, cond = next((i + 1, m.group(1)) for i, l in enumerate(src)
                         if (m := re.match(r"\s*if (.*HyCoCLIP.*):\s*$", l)))
    print(f"dispatch condition, scripts/train.py:{line_no}: {cond}")
    tokenizer = Tokenizer()
    tdist.init_process_group("gloo", init_method="tcp://127.0.0.1:29533", rank=0, world_size=1)
    try:
        for path in ["configs/train_clip_vit_s.py", "configs/train_meru_vit_s.py", "configs/train_hycoclip_vit_s.py"]:
            cfg = LazyConfig.load(path)
            model = LazyFactory.build_model(cfg, DEVICE)
            wrapped = DistributedDataParallel(model)  # what LazyFactory.build_model returns for world size > 1
            picks = {name: eval(cond, {"HyCoCLIP": HyCoCLIP}, {"model": m})
                     for name, m in [("unwrapped", model), ("DDP-wrapped", wrapped)]}
            images = torch.rand(2, 3, 224, 224)
            tokens = tokenizer(["a dog on a sofa", "two cats"])
            try:
                if picks["DDP-wrapped"]:  # train.py:167-172
                    out = wrapped(images, torch.rand(2, 3, 224, 224), tokens, tokenizer(["a dog", "cats"]))
                else:  # train.py:174-175
                    out = wrapped(images, tokens)
                result = f"forward OK, loss {out['loss'].item():.4f}"
            except TypeError as e:
                result = f"TypeError: {e}"
            print(f"  {path}: condition {picks}; DDP-wrapped training forward -> {result}")
    finally:
        tdist.destroy_process_group()


def check_resume_roundtrip() -> None:
    print("\n" + "=" * 100 + "\ncheckpoint save/resume round trip (6.1), bf16 config, scaler as in train.py:133\n" + "=" * 100)
    import tempfile

    import torch.distributed as tdist

    from hycoclip.utils.checkpointing import CheckpointManager

    # The forward's gather calls torch.distributed.get_world_size() (utils/distributed.py:153),
    # so a 1-process group is needed, as on the GPU server.
    tdist.init_process_group("gloo", init_method="tcp://127.0.0.1:29534", rank=0, world_size=1)

    def build(seed: int):
        torch.manual_seed(seed)
        cfg = LazyConfig.load("configs/train_hycoclip_vit_s.py")
        model = LazyFactory.build_model(cfg, DEVICE)
        optimizer = LazyFactory.build_optimizer(cfg, model)
        scheduler = LazyFactory.build_lr_scheduler(cfg, optimizer)
        scaler = torch.amp.GradScaler("cuda", enabled=cfg.train.amp and cfg.train.amp_dtype == "float16")
        return model, optimizer, scheduler, scaler

    model, optimizer, scheduler, scaler = build(0)
    model(torch.rand(2, 3, 224, 224), torch.rand(2, 3, 224, 224),
          *[[torch.tensor([49406, 320 + i, 49407]) for i in range(2)]] * 2)["loss"].backward()
    optimizer.step()  # gives AdamW a state to save
    for _ in range(7):
        scheduler.step()
    with tempfile.TemporaryDirectory() as d, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        CheckpointManager(d, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler).step(10000)
        m2, o2, s2, sc2 = build(1)
        it = CheckpointManager(d, model=m2, optimizer=o2, scheduler=s2, scaler=sc2).resume()
    same_model = all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), m2.state_dict().values()))
    same_opt = all(torch.equal(a["exp_avg"], b["exp_avg"]) for a, b in
                   zip(optimizer.state_dict()["state"].values(), o2.state_dict()["state"].values()))
    print(f"resumed iteration {it}; scaler enabled {sc2.is_enabled()} scale {sc2.get_scale()}; "
          f"model state equal {same_model}; AdamW exp_avg equal {same_opt}; "
          f"scheduler last_epoch {scheduler.last_epoch} -> {s2.last_epoch}, lr {s2.get_last_lr()[0]:.6g}; "
          f"pixel_mean {m2.pixel_mean.flatten().tolist()}")
    tdist.destroy_process_group()


if __name__ == "__main__":
    print(f"python {sys.version.split()[0]}  torch {torch.__version__}  timm {timm.__version__}  "
          f"TIMM_USE_NAFLEXVIT={os.environ.get('TIMM_USE_NAFLEXVIT')!r}")
    print(f"TF32 state after importing hycoclip/timm (4.3): {tf32_state()}")
    for c in CONFIGS:
        inspect_config(c)
    check_dataset_and_overrides()
    check_ddp_dispatch()
    check_resume_roundtrip()
    print(f"\nTF32 state at the end (4.3): {tf32_state()}")
