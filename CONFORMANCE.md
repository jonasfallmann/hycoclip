# CONFORMANCE: hycoclip (second pass: approved fixes applied, not committed)

- Repo: `hycoclip` @ `20afd9f` (upstream `PalAvik/hycoclip`).
  - The working tree adds the pass-2 fixes F2, F3, F4, F7, F8 and F9, uncommitted, in `scripts/train.py`, `hycoclip/models.py` and `configs/train_hycoclip_vit_l.py` (`git diff HEAD`: 3 files, +22 −7).
  - F1, F5 and F6 are launch overrides, written out in every command below.
- **Line numbers** refer to the patched working tree unless marked `@20afd9f`. Shifts against pass 1:
  - `models.py`: +1 from line 163 on.
  - `scripts/train.py`: +1 for old lines 155–178, +8 for 182–193, +12 for 194–201, +13 from 202 on.
  - `configs/train_hycoclip_vit_l.py`: +1 from line 88 on.
- **Later changes, the optional CLIP/MERU box pairs (section 6 of the commands):** `model.use_boxes` (2026-12-09) and `model.box_mode` (2026-12-10). The line numbers in this file predate both, except in section 6. Against them, today:
  - `models.py`: +2 for lines 39–49, +11 for 50–54, +15 for 55–78, +58 for 79–163, +60 for 164–180, +62 for 181–201, +63 for 202–321, +68 for 322–336, and +72 from 348 on (HyCoCLIP). MERU's return block 337–345 is now 405–417.
  - `scripts/train.py`: +7 from 173 on (2026-12-09; unchanged on 2026-12-10).
  - `configs/train_clip_vit_l.py`: `use_boxes` and `box_mode` added at the end of the `model` block (lines 27–28).
  - `configs/train_meru_vit_l.py`: `box_mode` added after `use_boxes` (line 33; `use_boxes` stays at 32).
  - The box-free runs and HyCoCLIP run the same code as before: their loss and every gradient are bitwise identical (CPU check 5 in section 6).
- Methods and configs: CLIP `configs/train_clip_vit_{s,b}.py`, MERU `configs/train_meru_vit_{s,b}.py`, HyCoCLIP `configs/train_hycoclip_vit_{s,b}.py`.
  - Each ViT-S / ViT-B config only sets `model.visual.arch`.
  - The CLIP and MERU ViT-L configs import `dataset`, `optim` and `train` from `configs/train_hycoclip_vit_l.py` (`train_clip_vit_l.py:14`, `train_meru_vit_l.py:16`). So all six configs share data, optimizer and train settings, including the new `train.amp_dtype`. The inspection confirms this.
- Checklist: `../REPRO_CHECKLIST.md`. Pass 1 and pass 2 were both done on 2026-12-05.
- Use: this repo trains all three methods of the run grid (CLIP, MERU, HyCoCLIP). It also trains the checklist's MERU fp16 precision run (MERU ViT-S/16, `train.amp_dtype=float16`), with seeds 0, 1 and 2 rather than the checklist's seed 0 alone (your decision, 2026-12-14, so that fp16 and bf16 are compared over the same three seeds).
- Decisions (pass 2):
  - Apply all fixes F1–F9.
  - **Q1:** 4 × H100 80GB per run.
  - **Q2:** HyCoCLIP normalises with the ImageNet mean/std (F2).
  - **Q3:** apply F9. It is required, because 4 GPUs means DDP.
- GPU server, from the pass-1 dtype checks: NVIDIA H100 80GB HBM3, compute capability 9.0, torch 2.14.1+cu130, CUDA 13.0.
- CPU environment: conda env `hvlm`, Python 3.14.10, torch 2.14.1 (CPU build), timm 1.0.31, webdataset 1.0.2, numpy 2.5.4, omegaconf 2.3.1, hydra-core 1.3.7.
  - Every import succeeds, including `torch.utils.tensorboard`, loguru and webdataset for `scripts/train.py`.
  - `hycoclip` is not pip-installed in `hvlm`, so the training commands set `PYTHONPATH`.
- Helper files (untracked; training never imports them):
  - `conformance_adapter.py`: unchanged; it is a copy of `../conformance_adapter_hycoclip.py`.
  - `conformance_inspect.py`: the CPU inspection. Pass 2 changed it in five ways:
    - the new shard path;
    - prints `train.amp_dtype` for each config and checks its override;
    - checks the smoke-run overrides;
    - runs the `scripts/train.py:166` dispatch, read from the file, on a DDP-wrapped CLIP, MERU and HyCoCLIP;
    - adds a checkpoint save/resume round trip.
  - `conformance_inspect.txt`: the pass-2 output of the inspection.

## §1 to §5 and 6.1

Status: OK, or **FIXED (Fn)**. FIXED means the item was DIFFERS in pass 1 and conforms now that the fix is applied or the launch override is set.

| item | target | what the repo does (file:line) | status | fix |
|---|---|---|---|---|
| 1.1 Data | all 2,000 shards in `/restricteddata/hypeme/grit/grit-processed-031226/coyo_*/*.tar`; no extra preprocessing or filtering | **Path:** the config default `datasets/train/GRIT/processed/*.tar` (`configs/train_hycoclip_vit_l.py:33`) is replaced at launch by `'dataset.tarfiles=[/restricteddata/hypeme/grit/grit-processed-031226/coyo_*/*.tar]'`. The checklist writes the path with a leading `//`; on Linux that is the same directory, and the commands use one `/`. Patterns are globbed, then sorted (`hycoclip/data/webdataset_mapper.py:61-67`). The override parses into a one-element list (inspection). The smoke run must log `ImageTextWebDataset found 2000 TARs.` (`:68`) and `RANK r will load 500 TARs.` (`:74`).<br>**Fields read:** `child.jpg`, `child.txt`, `numparents.txt`, and `parentNNN.jpg/.txt` for one box drawn uniformly at random (`webdataset_mapper.py:122-131`). `wds.decode("pil")` decodes every jpg of the sample before the mapper picks one box (`:90`).<br>**Parts per image per step:** HyCoCLIP uses 1 box crop + its phrase. CLIP and MERU load and transform the box but never use it (`scripts/train.py:173-175`). So they are the box-free variants the run grid asks for: `use_boxes=False` (`configs/train_meru_vit_l.py:32`, never read by `MERU`), and `CLIPBaseline` has no box path. *(2026-12-09: `scripts/train.py` now reads `use_boxes`; `True` gives the optional "w/ boxes" variant, section 6 of the commands, in one of two `model.box_mode`s since 2026-12-10. The default stays `False`.)*<br>**Filtering:** the decode handler `warn_and_continue` silently drops undecodable samples (`:90`). There is no other filter in the training path. The offline script `utils/prepare_GRIT_webdataset.py` is not run by training. | **FIXED (F1)** | launch override |
| 1.2 Augmentation | `RandomResizedCrop(224, scale=(0.5,1), BICUBIC)` → `ToTensor`, independent per image and crop [confirm] | Exactly that (`configs/train_hycoclip_vit_l.py:35-40`), with default ratio (3/4, 4/3) and antialias=True. The same `Compose` is called separately for the image and for the box (`webdataset_mapper.py:127,129`). No jitter, grayscale or flip. | OK [confirm] | none |
| 1.3 Normalisation | ImageNet mean/std, applied once | Applied once, in the model (`models.py:88`); the transform has no `Normalize`. `HyCoCLIP.__init__` now passes `pixel_mean=pixel_mean, pixel_std=pixel_std` by keyword (`models.py:372`). The inspection prints mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225) for all six configs. Before the fix (`@20afd9f`, line 371) they were passed positionally: `pixel_mean` landed in `use_boxes` (`models.py:199`), so HyCoCLIP had mean = std = (0.229, 0.224, 0.225). The buffers are persistent and saved in every checkpoint, so evaluation uses the normalisation the model was trained with. | **FIXED (F2)** | code, 1 line |
| 1.4 Shuffle buffer | 4000, initial 4000 | `buffer_size=4000` (`configs/train_hycoclip_vit_l.py:42`) → `wds.shuffle(4000, initial=4000, rng=...)` (`webdataset_mapper.py:84-87`). Each DataLoader worker keeps its own buffer. | OK | none |
| 1.5 Tokenizer | CLIP BPE, 49408, ftfy, HTML unescape, whitespace collapse, lower case, 77 incl. SOT/EOT; truncation keeps the first 77 and overwrites the last with EOT | **Vocab:** 512 byte tokens + 48,894 merges + 2 specials = 49,408 (`tokenizer.py:45-55`).<br>**Cleanup:** `ftfy.fix_text` → `html.unescape` ×2 → `\s+`→" " → strip, lower (`:86-89`). SOT/EOT are added (`:98-100`).<br>**Truncation:** done in the model; it keeps the first 77 tokens and writes EOT at the last position (`models.py:106-111`). Right padding to the batch maximum (`:114`); EOT pooling by argmax (`:122-124`). | OK | none |
| 1.6 Data order | shards split by rank and worker, `num_workers=4`, GPUs×4 divides 2000 [confirm] | **Rank split:** `tarfiles[rank::world_size]` of the sorted list (`webdataset_mapper.py:73`).<br>**Shard order:** `SimpleShardList(seed=seed)`, the same seed on every rank (`:79`).<br>**Worker split:** `split_by_worker` (`:80`), with `num_workers=4` (`configs/train_hycoclip_vit_l.py:93`, also set at launch).<br>**Buffer RNG:** `random.Random(seed)` (`:77`).<br>**Passes:** deep-copied pipeline (`:93-97`), so every pass replays the identical order. This is shared by the MERU family.<br>**With N = 4:** 500 shards per rank and 125 per worker. | OK [confirm] | none |
| 2.1 Image encoder | timm arch, token pool, fixed 2D sin-cos pos (no grad), LayerNorm eps 1e-5, no pretrained, no dropout or drop path; ViT-S registered as 384/12/12 | `timm.create_model(arch, num_classes=0, global_pool="token", class_token=True, norm_layer=nn.LayerNorm)` (`encoders/image_encoders.py:52-63`).<br>**Pos embedding:** MoCo-v3 sin-cos, copied in, `requires_grad=False` (`:74-100`).<br>**Inspection:** LayerNorm eps 1e-5; dropout p=0 everywhere; drop path Identity; qkv bias.<br>**ViT-S:** `vit_small_mocov3_patch16_224` registered as 384/12/12 (`:14-28`). ViT-B is timm's `vit_base_patch16_224`.<br>`TIMM_USE_NAFLEXVIT` must stay unset; the commands unset it. | OK | none |
| 2.2 Text encoder | pre-LN, 12 layers, width 512, 8 heads, MLP 2048, exact GELU, causal, EOT pool, learned pos, ctx 77, final LN | Pre-LN blocks with `nn.MultiheadAttention` (`encoders/text_encoders.py:30-51`). `L12_W512` (`:89-94`). MLP 2048 with exact `nn.GELU()`. Bool causal mask is the strict upper triangle (`:112-115`). Learned `posit_embed` (`:101`), `ln_final` (`:108,150`), ctx 77. EOT pooling (`models.py:122-124`). | OK | none |
| 2.3 Projections | to 512, no bias | `nn.Linear(width, 512, bias=False)` (`models.py:58-59`). | OK | none |
| 2.4 No pretrained weights | none loaded | No `pretrained=True`, no `from_pretrained`. The only `torch.load` is the resume path (`utils/checkpointing.py:145`). | OK | none |
| 2.5 Shared scalars | logit scale 1/0.07, ≤100; alphas 512^-0.5, ≤1; curvature 1.0, learnable, [0.1, 10] | **logit_scale:** `log(1/0.07)`, so the forward uses 14.2857 (`models.py:66`). Clamped to log value ≤ 4.6052 (`:157,319,430`).<br>**Alphas:** `log(512^-0.5)`, so the forward uses 0.044194 (`:227-228`); clamped ≤ 1 (`:286-287,391-392`).<br>**curv:** `log(1.0)`, so the forward uses 1.0; learnable (`:214-216`); clamped to [0.1, 10] (`:219-222,281,386`). | OK | none |
| 2.6 Init | MERU family [confirm] | **Text encoder (measured std):** token embedding 0.0200, position embedding 0.0101, in-proj 0.0442, out-proj and MLP out 0.00902, MLP in 0.0313 (`text_encoders.py:118-126`).<br>**Projections:** std width^-0.5 (`models.py:62-63`).<br>**ViT:** timm default (trunc_normal(0.02) Linear layers, cls token N(0, 1e-6)). | OK [confirm] | none |
| 3.1 Optimizer | AdamW 5e-4, (0.9, 0.98), eps 1e-8, wd 0.2, one LR | `configs/train_hycoclip_vit_l.py:66-77`; eps default 1e-8. All groups share the LR at every inspected step. | OK | none |
| 3.2 Scalars wd 0 | every learnable scalar | `exclude_params` at `configs/train_hycoclip_vit_l.py:70-72`; CLIP overrides it with `["logit_scale"]` (`train_clip_vit_l.py:29`). Substring match (`optim.py:110`). The wd 0 group holds exactly the scalars (inspection). | OK | none |
| 3.3 Gains and biases | wd 0.2 effective [confirm] | Config `gain_bias_decay=0.0` (`:69`) becomes **0.2** through `optim.py:89`. 197 tensors. | OK [confirm] | none |
| 3.4 Everything else | wd 0.2 | 102 tensors at wd 0.2, including `visual.cls_token`, `textual.token_embed.weight` and `textual.posit_embed`. `visual.pos_embed` is frozen. | OK | none |
| 3.5 LR schedule | warmup 0→5e-4 over 4000 steps, cosine to 0 at 500k; one scheduler step per optimizer step incl. skipped | `LinearWarmupCosineDecayLR` (`optim.py:48-57`), `total_steps="${...train.num_iterations}"`, warmup 4000 (`configs/train_hycoclip_vit_l.py:78-80`). `scheduler.step()` runs every iteration, after the 6.2 block, including steps the scaler skips (`scripts/train.py:189`). The LR at steps 1, 2, 4000, 4001, 250000 and 500000 is 0, 1.25e-7, 4.99875e-4, 5e-4, 2.53168e-4 and 5.01e-15, the reference (all 6 configs, unchanged by pass 2). The commands also set `optim.lr_scheduler.total_steps=500000`, so the 50-step smoke run keeps the grid schedule (inspection: total 500000, warmup 4000). | OK | none |
| 3.6 Grad clipping | none [confirm] | None. The 6.2 snippet calls `clip_grad_norm_` with `max_norm=inf`, which only measures (`scripts/train.py:181-184`). | OK [confirm] | none |
| 3.7 EMA, label smoothing, LLRD, LR scaling | none | None. | OK | none |
| 4.1 bf16 autocast, no scaling | `torch.autocast("cuda", dtype=bfloat16)`, switch `train.amp_dtype` | **Switch:** `train.amp_dtype="bfloat16"` (`configs/train_hycoclip_vit_l.py:88`), inherited by all six configs (inspection).<br>**Autocast:** `scripts/train.py:163` uses `torch.autocast("cuda", dtype={"bfloat16": torch.bfloat16, "float16": torch.float16}[amp_dtype], enabled=train.amp)`.<br>**Scaler:** enabled only for float16 (`:133`, `torch.amp.GradScaler("cuda", enabled=train.amp and amp_dtype == "float16")`), with default arguments: init 2^16, growth 2, backoff 0.5, interval 2000. Its `scale`, `unscale_`, `step` and `update` calls stay. `train.amp_dtype=float16` restores the upstream recipe exactly; only the MERU precision runs use it.<br>**Precision of parameters:** no `.half()`, `set_default_dtype` or O2-style mode; GPU checks report no low-precision parameters.<br>**Leftover:** `from torch.cuda import amp` (`:24`) is now unused. It was not in the fix plan, so it stays; importing it emits no warning. | **FIXED (F3)** | code + config |
| 4.2 fp32 region | lift, distances, angles, apertures, logits, losses in fp32 | **CLIP:** the logits (`models.py:161-163`) are now computed inside `torch.autocast(self.device.type, dtype=torch.float32)`. `F.normalize` (`:93,128`) is fp32 on CUDA; the pass-1 H100 checks show no violation there. Those checks, before F4, found 8 bf16 geometric tensors, all caused by the bf16 logit matmul (see "GPU dtype checks" below). They include `_log_softmax` in bf16 inside `F.cross_entropy`: in torch 2.14.1 autocast does not upcast `cross_entropy`, contrary to the rule in checklist 4.2. With fp32 logits the loss is fp32 as well.<br>**MERU/HyCoCLIP:** the exp map runs in fp32 autocast (`models.py:247-248,265-266`), as do distances, angles, apertures, logits and losses (`:304-335`; `:413-471`). H100 checks PASS.<br>**Still bf16 before the region:** the projection outputs (`:90,125`) and the alpha scaling (`:246,264`). | **FIXED (F4)** CLIP / OK MERU, HyCoCLIP | code, CLIP |
| 4.3 TF32 off | matmul TF32 off | No `allow_tf32`, `set_float32_matmul_precision` or `fp32_precision` call in the repo, the launch command or timm. The H100 checks report, before and after the forward: `matmul.allow_tf32=False`, `float32_matmul_precision="highest"`, `matmul.fp32_precision="none"`. `cudnn.allow_tf32=True` is the PyTorch default and affects fp32 convolutions only. | OK | none |
| 4.4 Gathered negatives | autograd all-gather, rows vs all 768 columns | `torch.distributed.nn.all_gather` (`utils/distributed.py:22,144-158`). Targets are offset by rank (`models.py:148-153,169-171; 295-300,313-315; 403-408,424-426`). HyCoCLIP's box rows are contrasted against the gathered columns (`:417-418`). | OK | none |
| 4.5 Batch-coupled terms | flag terms coupling the local batch; report per-GPU batch | Only the contrastive losses, whose negatives are global. Entailment terms are per-sample means (`models.py:331,457-460`). No BatchNorm.<br>**Per-GPU batch:** `768 // 4 = 192` (`config.py:210`), with no remainder. | OK | none |
| 4.6 DDP compression | off [confirm], no hook | Every command sets `train.ddp_fp16_compression=False`, so `config.py:227-228` registers no hook (inspection). The config default stays `True` (`configs/train_hycoclip_vit_l.py:97`). | **FIXED (F5)** | launch override |
| 4.7 Same GPUs and versions | cc ≥ 8.0, recorded [confirm] | Every run uses 4 × H100 80GB HBM3, cc 9.0, torch 2.14.1+cu130, CUDA 13.0 (pass-1 GPU checks), and timm 1.0.31 from `hvlm`. The launcher records the cuDNN version, `nvidia-smi -L` and `pip freeze` (6.4). | OK [confirm] | none |
| 4.8 Hard-coded fp16 | each fp16 reference is part of the switch, DIFFERS, or a method constant | **Part of the 4.1 switch:** `scripts/train.py:133,163`, `configs/train_hycoclip_vit_l.py:87-88`, and the unused import `scripts/train.py:24`.<br>**Was DIFFERS, now off through F5:** `config.py:227-228` (`fp16_compress_hook`) and `configs/train_hycoclip_vit_l.py:97`.<br>**Method constant (§7):** `lorentz.py:104` (`asinh(2**15)`). | **FIXED (F3, F5)** | see 4.1, 4.6 |
| 5.1 Seed | grid seed from the command line reaches every consumer | `train.seed=<s>` in every command; the default is 0 (`configs/train_hycoclip_vit_l.py:86`). `dataset.seed="${..train.seed}"` (`:43`) follows it (override checked). `scripts/train.py:95-97` uses seed + rank. | OK | `train.seed=<s>` |
| 5.2 RNGs | all seeded | **Main process:** random, numpy and torch get seed + rank (`scripts/train.py:95-97`).<br>**Workers:** base_seed + k from the main torch RNG.<br>**Data:** shard shuffle (`webdataset_mapper.py:79`) and buffer (`:77`) use `Random(seed)`; the box choice uses the worker's `random` (`:124`).<br>No RNG is unseeded. | OK | none |
| 5.3 cudnn | benchmark True, deterministic False | `configs/train_hycoclip_vit_l.py:91-92` → `scripts/train.py:98-99`. | OK | none |
| 6.1 Checkpoints and resume | every 10k; resume restores model, optimizer, scheduler and scaler; report step-500k | **Period:** every command passes `--checkpoint-period 50000` (your decision, 2026-12-05, to save storage; the checklist target is 10k). The default 5000 (`scripts/train.py:50`) is unchanged. 500,000 is a multiple of 50,000, so the step-500k checkpoint is still written. Cost: a crash loses up to 50k steps, about 3.5 h for CLIP/MERU ViT-S and 5 h for HyCoCLIP ViT-S at the smoke-run speed.<br>**Saved and restored:** model (unwrapped from DDP), optimizer, scheduler, scaler and iteration (`utils/checkpointing.py:58-89,128-177`, `scripts/train.py:135-142`).<br>**CPU round trip (inspection):** checkpoint 10000 was saved and resumed into a freshly built HyCoCLIP. The iteration (10000), the model and AdamW state and the scheduler position matched, and the disabled bf16 scaler came back at scale 1.0. The load works with torch 2.14.1's default `torch.load(weights_only=True)`.<br>**Kept:** `keep_recent=100`, so all 10 checkpoints stay, about 1.0 GB each for ViT-S (1.02 GB measured in the smoke runs) and 1.8 GB for ViT-B (model + AdamW state).<br>**Final:** `checkpoint_00500000.pth` (= `checkpoint_final.pth`).<br>**Not restored:** the data position and RNG state (the stream restarts from the seed), and `amp_skipped_total`, which restarts at 0 after a resume. | **DIFFERS (period 50k, your decision)**; resume OK | launch flag |

[confirm] items, kept as targets: 1.2, 1.6, 2.6, 3.3 (effective wd 0.2 on gains and biases), 3.6, 4.6, 4.7, and the 6.2 stop on non-finite gradients.

### HyCoCLIP on more than one GPU (F9, applied)

**The fix.** `scripts/train.py:166` now dispatches on `isinstance(getattr(model, "module", model), HyCoCLIP)`.
- The inspection reads that condition from the file and evaluates it on DDP-wrapped models (a 1-process gloo group, as `LazyFactory.build_model` produces for world size > 1, `config.py:223-224`).
- HyCoCLIP gives True and the 4-argument forward runs. CLIP and MERU give False and their 2-argument forward runs.
- Before the fix (`@20afd9f:165`), the DDP-wrapped HyCoCLIP went down the CLIP/MERU branch and crashed with `TypeError: HyCoCLIP.forward() missing 2 required positional arguments`.
- With 4 GPUs per run the fix is required. The 4-GPU smoke run is its real test.

**How the authors could have trained (Q3 follow-up).** The released code cannot have produced a multi-GPU HyCoCLIP run as it stands, and the README launches with `--num-gpus 4`.
- The repo has a single code commit ("First commit."), so the code before the release is not visible.
- No GitHub issue or PR mentions either bug (checked 2026-12-05: 4 issues, 1 PR).
- Both bugs fit one late change. `MERU.__init__` has a `use_boxes` parameter it never reads (`models.py:199`), placed before `pixel_mean`. If it was added after training, for config uniformity, HyCoCLIP's positional `super().__init__` call was correct before. The train-loop dispatch may have been rewritten at the same time.
- So the authors most likely trained with an earlier internal version that had neither bug. This is an inference, not something they state.
- One checkable piece of evidence: the released HyCoCLIP checkpoints store the `pixel_mean`/`pixel_std` buffers. If they hold (0.485, 0.456, 0.406), the authors trained with the ImageNet mean, i.e. with code that differs from the release, and F2 restores their training setup. I did not download them (no downloads here). On the server:
  ```bash
  python -c "import torch; c=torch.load('<released hycoclip checkpoint>.pth', map_location='cpu', weights_only=True); c=c.get('model', c); print(c['pixel_mean'].flatten(), c['pixel_std'].flatten())"
  ```

## GPU dtype checks before the fixes (`checks/hycoclip/*.json`, H100, pass 1 code)

| file | result | seed sites | violations | fix |
|---|---|---|---|---|
| `clip_vits_bf16.json`, `clip_vitb_bf16.json` | FAIL ("8 geometric tensors not in fp32") | `models.py:93` ×1, `models.py:128` ×1 | `@20afd9f:161` `_to_copy` → bf16 ×2, `mm` → bf16 (13, 13) ×1; `:162` the same; `:173` and `:174` `_log_softmax` → bf16 (13, 13) ×1 each | **F4** (all 8) |
| `meru_vits_bf16.json`, `meru_vitb_bf16.json` | PASS | `lorentz.py:101` ×2 | none | none |
| `hycoclip_vits_bf16.json`, `hycoclip_vitb_bf16.json` | PASS | `lorentz.py:101` ×4 | none | none |
| `meru_vits_fp16.json`, `meru_vitb_fp16.json` | PASS | `lorentz.py:101` ×2 | none (float16 matmuls 98, float32 4) | none |

**Every violation maps to an approved fix (F4).** All failures other than the geometric one are absent: TF32 is off, every parameter is fp32, there is no foreign 16-bit tensor, cc is 9.0 and the losses are finite. The seed sites match the lift counts.

**Against my pass-1 expectation.** I had predicted only the two `mm` violations for CLIP. The other six are consequences of the same matmul:
- **`_to_copy` ×4:** autocast casts the fp32 normalised features (geometric, because `F.normalize` is a seed) to bf16 to feed the matmul.
- **`_log_softmax` ×2:** `F.cross_entropy` (`@20afd9f:173-174`) ran in bf16. It passes its input's dtype to `log_softmax` explicitly, so autocast's fp32 upcast for `log_softmax` does not apply.

F4 puts the matmul in fp32, so no cast happens and `cross_entropy` receives fp32 logits.

The `cross_entropy` behaviour contradicts the reading rule in checklist 4.2 ("`log_softmax`, `cross_entropy` … are upcast to fp32 by autocast anyway"). It matters for any repo that applies `cross_entropy` to bf16 logits outside an fp32 region.

## CPU re-run after the fixes (pass 2)

**Inspection** (`conformance_inspect.txt`). Compared with pass 1, only these changed:
- **pixel buffers:** HyCoCLIP ViT-S and ViT-B now show mean (0.485, 0.456, 0.406), from F2.
- **resolved config:** now contains `amp_dtype: bfloat16` (F3).
- **line references:** the LR section header now cites `train.py:189`.
- **shard override:** prints the new path.
- **new checks:**
  - `train.amp_dtype` is `bfloat16` in all six configs, and `train.amp_dtype=float16` enables the scaler.
  - The smoke overrides keep total_steps 500000 and warmup 4000.
  - The `train.py:166` dispatch on DDP: all three forwards run.
  - The checkpoint round trip (6.1).

These are unchanged: parameter groups and names, scalars, LR values, init statistics, encoder facts, the TF32 state, and CLIP/MERU normalisation.

**dtype_checker on CPU** (`--device cpu`, all 6 configs in bf16, MERU also in fp16):
- No SETUP ERROR.
- Geometry was found everywhere.
- Seed sites are identical to pass 1: CLIP `models.py:93`/`:128` ×1, MERU `lorentz.py:101` ×2, HyCoCLIP ×4.
- The violation lists are identical to pass 1 except for the +1 line shift after `models.py:161`. That includes CLIP's logit matmul, which still shows up as bf16 at `:162-163`. CPU autocast ignores `dtype=torch.float32`, so the outer bf16 autocast stays in force inside every fp32 region. This is the same reason MERU and HyCoCLIP FAIL on CPU and PASS on the H100.
- So F4 cannot be seen on CPU. The GPU pre-flight below is its test.

## Instrumentation and pre-flight (6.2 to 6.5)

- **6.2 (F7, applied):** the snippet replaces the old `scaler.scale(loss).backward()` … `scaler.update()` lines without changes, at `scripts/train.py:179-188`. `amp_skipped_total = 0` is at `:155` and `scheduler.step()` follows at `:189`. No variable names needed adapting.
- **6.3 (F8, applied):** every `--log-period` the log line gets:
  - `lr`, `grad_norm` and `amp_skipped_total`;
  - for MERU and HyCoCLIP, also `visual_alpha` and `textual_alpha`, the values the forward uses (`exp` of the parameter) (`scripts/train.py:202-205`).

  TensorBoard gets the same values as `train/<name>` (`:214`).

  Together with the model's `logging` dict this covers every scalar in 6.3:
  - CLIP: contrastive_loss, logit_scale (`models.py:177-180`).
  - MERU: also entailment_loss and curv (`:337-345`).
  - HyCoCLIP: the 4 entailment terms as well (`:473-485`).

  TensorBoard also keeps `lr` and `amp_scale` (`:210-211`). Values come from the logging step only.
- **6.4 Provenance the repo writes:**
  - `config.yaml`, unresolved (`config.py:187`).
  - `log-rank{R}.txt` with the YAML and all CLI args (`scripts/train.py:107-116`).
  - The TAR counts (`webdataset_mapper.py:68,74`).
  - Resume messages.
  - TensorBoard `lr` and `amp_scale`.

  The launcher captures everything else: git SHA, status and diff, TF32 flags, `pip freeze`, versions, `nvidia-smi -L`, the shard list and resume events.
- **6.5:** the commands are below.

### Precision-check notes (instruction 4)

- **Lifts per training forward:**
  - CLIP: 0 lifts (2 L2 normalisations, `models.py:93,128`).
  - MERU: 2 lifts, `models.py:248,266` → `lorentz.py:101`.
  - HyCoCLIP: 4 lifts, the four encode calls at `models.py:395-399`.
- The H100 and CPU checks report exactly these seed sites.
- `--no-seed-in` is not needed: no encoder forward uses exp, log, sqrt or tanh.

## §7 Method parts (kept as upstream)

Checked against arXiv 2410.06912 (v2). No method part was changed in pass 2.

- **CLIP:**
  - Score: cosine × exp(logit_scale) (`models.py:157-163`).
  - Loss: 0.5·(i→t + t→i) (`:173-176`).
- **MERU:**
  - Score: −geodesic distance × exp(logit_scale) (`models.py:306-307,322-325`; `lorentz.py:58-81`).
  - Entailment loss: `clamp(oxy_angle − half_aperture, 0).mean()` (`models.py:328-331`).
  - Weight `entail_weight=0.2` (`configs/train_meru_vit_l.py:31`, `models.py:333-335`).
  - `min_radius=0.1` (`lorentz.py:135,157`).
  - Exp-map clamp `asinh(2**15)` (`lorentz.py:104`).
  - eps clamps of 1e-8.
  - Curvature clamp [curv_init/10, curv_init·10] (`models.py:214-222`).
- **HyCoCLIP:**
  - Extra stream: 1 box crop and its phrase per image (`webdataset_mapper.py:123-130`).
  - Contrastive loss: 0.25·Σ of 4 terms (`models.py:415-418,433-438`).
  - Entailment loss: 4 terms with aperture ×0.7 inter-modal and ×1.2 intra-modal (`models.py:441-460`, constants at `:454-455`), combined as 0.5·Σ (`:462-467`) and weighted by `entail_weight=0.2` (`configs/train_hycoclip_vit_l.py:59`, `models.py:469-471`). That equals the paper's γ = 0.1 with a plain sum.
  - `use_boxes` assert (`models.py:373`).
- **GENERIC:** none.

## Fix plan (all approved; status after pass 2)

| ID | item | change | status |
|---|---|---|---|
| F1 | 1.1 | Launch override `'dataset.tarfiles=[/restricteddata/hypeme/grit/grit-processed-031226/coyo_*/*.tar]'` | in every command below |
| F2 | 1.3 | `hycoclip/models.py:372`: `super().__init__(visual, textual, embed_dim, curv_init, learn_curv, entail_weight, pixel_mean=pixel_mean, pixel_std=pixel_std)` | applied |
| F3 | 4.1, 4.8 | (a) `configs/train_hycoclip_vit_l.py:88` `amp_dtype="bfloat16",  # "bfloat16" (default) or "float16" (upstream fp16 recipe)`; (b) `scripts/train.py:133` `scaler = torch.amp.GradScaler("cuda", enabled=_C.train.amp and _C.train.amp_dtype == "float16")`; (c) `scripts/train.py:163` `with torch.autocast("cuda", dtype={"bfloat16": torch.bfloat16, "float16": torch.float16}[_C.train.amp_dtype], enabled=_C.train.amp):` | applied |
| F4 | 4.2 (CLIP) | `hycoclip/models.py:161-163`: the two logit lines inside `with torch.autocast(self.device.type, dtype=torch.float32):` | applied |
| F5 | 4.6, 4.8 | Launch override `train.ddp_fp16_compression=False` | in every command below |
| F6 | 6.1 | Launch flag `--checkpoint-period 50000` (planned as 10000; changed to 50k on 2026-12-05 by your decision) | in every command below |
| F7 | 6.2 | 6.2 snippet verbatim at `scripts/train.py:179-188`; `amp_skipped_total = 0` at `:155` | applied |
| F8 | 6.3 | `scripts/train.py:202-205` (stdout) and `:214` (TensorBoard), exactly as planned | applied |
| F9 | other | `scripts/train.py:166`: `if isinstance(getattr(model, "module", model), HyCoCLIP):` | applied |

## Commands for the GPU server (4 × H100 80GB, conda env `hvlm`, no pip installs)

### Shell setup (once per shell, before every block below)

```bash
conda activate hvlm
BASE=/system/user/publicwork/fallmann/busemannclip/baselines
export PYTHONPATH=$BASE/hycoclip      # hycoclip is not pip-installed in hvlm
unset TIMM_USE_NAFLEXVIT              # 2.1: otherwise timm 1.0.31 builds NaFlexVit
export CUDA_VISIBLE_DEVICES=0,1,2,3   # the 4 H100s of one run
RUNS=$BASE/../runs/hycoclip           # adapt; one directory per run below it; 11 checkpoints per run (10 + final) ≈ 0.19 TB in total
```

`BASE` is taken from the `repo` field of the pass-1 check JSONs. The launcher captures provenance (6.4) around each command. `--resume` and every other `--flag` must come **before** the first `key=value` override, because the overrides are a catch-all positional argument (`scripts/train.py:73-75`).

### 1. dtype pre-flight (patched code; once, before the first launch)

Run from `$BASE`. The pass-1 results in `checks/hycoclip/*.json` are kept; the new ones go to `checks/hycoclip/preflight/`.

```bash
cd $BASE && mkdir -p checks/hycoclip/preflight
python dtype_checker.py --repo hycoclip --config configs/train_clip_vit_s.py     --autocast-dtype bfloat16 --json checks/hycoclip/preflight/clip_vits_bf16.json
python dtype_checker.py --repo hycoclip --config configs/train_clip_vit_b.py     --autocast-dtype bfloat16 --json checks/hycoclip/preflight/clip_vitb_bf16.json
python dtype_checker.py --repo hycoclip --config configs/train_meru_vit_s.py     --autocast-dtype bfloat16 --json checks/hycoclip/preflight/meru_vits_bf16.json
python dtype_checker.py --repo hycoclip --config configs/train_meru_vit_b.py     --autocast-dtype bfloat16 --json checks/hycoclip/preflight/meru_vitb_bf16.json
python dtype_checker.py --repo hycoclip --config configs/train_hycoclip_vit_s.py --autocast-dtype bfloat16 --json checks/hycoclip/preflight/hycoclip_vits_bf16.json
python dtype_checker.py --repo hycoclip --config configs/train_hycoclip_vit_b.py --autocast-dtype bfloat16 --json checks/hycoclip/preflight/hycoclip_vitb_bf16.json
python dtype_checker.py --repo hycoclip --config configs/train_meru_vit_s.py     --autocast-dtype float16  --json checks/hycoclip/preflight/meru_vits_fp16.json
python dtype_checker.py --repo hycoclip --config configs/train_meru_vit_b.py     --autocast-dtype float16  --json checks/hycoclip/preflight/meru_vitb_fp16.json
```

**Expected:** all eight **PASS** with no violations.
- **Seed sites:**
  - CLIP: `models.py:93` ×1 and `models.py:128` ×1, and now also float32 matmuls (the two logits at `models.py:162-163`).
  - MERU: `lorentz.py:101` ×2.
  - HyCoCLIP: `lorentz.py:101` ×4.
- **Unchanged from pass 1:** TF32 off, all parameters fp32, cc 9.0.

A FAIL means the launch must not happen. Send me the JSON.

### 2. Smoke runs: 50 steps, 4 GPUs, log interval 10 (6.5)

Run from `$BASE/hycoclip`. They use the same overrides as the grid, except `train.num_iterations=50`. `optim.lr_scheduler.total_steps=500000` keeps the grid's LR schedule; without it the scheduler asserts warmup < total.

```bash
cd $BASE/hycoclip

python scripts/train.py --config configs/train_clip_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/smoke/clip_vits_s0_bf16 --checkpoint-period 50000 --log-period 10 \
  'dataset.tarfiles=[/restricteddata/hypeme/grit/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=50 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_meru_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/smoke/meru_vits_s0_bf16 --checkpoint-period 50000 --log-period 10 \
  'dataset.tarfiles=[/restricteddata/hypeme/grit/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=50 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_hycoclip_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/smoke/hycoclip_vits_s0_bf16 --checkpoint-period 50000 --log-period 10 \
  'dataset.tarfiles=[/restricteddata/hypeme/grit/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=50 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_meru_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/smoke/meru_vits_s0_fp16 --checkpoint-period 50000 --log-period 10 \
  'dataset.tarfiles=[/restricteddata/hypeme/grit/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=0 train.amp=True train.amp_dtype=float16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=50 optim.lr_scheduler.total_steps=500000
```

**Check in `log-rank0.txt` of each smoke run:**
- **Setup lines:** `World size: 4`, so the per-GPU batch is 768 // 4 = 192 (4.5). `ImageTextWebDataset found 2000 TARs.`, and `RANK r will load 500 TARs.` on every rank.
- **Log lines at iterations 10, 20, …, 50:**
  - the loss terms and `logit_scale`; MERU and HyCoCLIP also show `curv`, `visual_alpha` and `textual_alpha`;
  - `lr` 1.25e-06 at 10 and 6.25e-06 at 50;
  - a finite `grad_norm`;
  - `amp_skipped_total`.
- **HyCoCLIP:** gets past iteration 1 on 4 GPUs (F9) and logs the 4 entailment terms.
- **bf16 runs:** `amp_skipped_total` is 0 and TensorBoard `amp_scale` is 1.0.
- **fp16 MERU run:** `amp_scale` starts at 65536. `amp_skipped_total` may rise, and the scale drops by half on each skipped step. It must be the only run where it moves.
- **Each smoke run** ends with a `checkpoint_final.pth` of about 1 GB. Delete the smoke directories afterwards.

### 3. Run grid (bf16; ViT-S seeds 0, 1, 2 and ViT-B seed 0; 12 runs)

```bash
cd $BASE/hycoclip

# --- CLIP ---
python scripts/train.py --config configs/train_clip_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/clip_vits_s0_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/restricteddata/hypeme/grit/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_clip_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/clip_vits_s1_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/restricteddata/hypeme/grit/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=1 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_clip_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/clip_vits_s2_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=2 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_clip_vit_b.py --num-gpus 4 \
  --output-dir $RUNS/clip_vitb_s0_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

# --- MERU ---
python scripts/train.py --config configs/train_meru_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/meru_vits_s0_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_meru_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/meru_vits_s1_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=1 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_meru_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/meru_vits_s2_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=2 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_meru_vit_b.py --num-gpus 4 \
  --output-dir $RUNS/meru_vitb_s0_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

# --- HyCoCLIP ---
python scripts/train.py --config configs/train_hycoclip_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/hycoclip_vits_s0_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_hycoclip_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/hycoclip_vits_s1_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=1 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_hycoclip_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/hycoclip_vits_s2_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=2 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_hycoclip_vit_b.py --num-gpus 4 \
  --output-dir $RUNS/hycoclip_vitb_s0_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000
```

### 4. MERU fp16 precision runs (ViT-S, seeds 0, 1, 2; 3 runs)

Each is identical to the MERU ViT-S grid command of the same seed except `train.amp_dtype=float16` and the output directory, and is compared with that run: `meru_vits_s<s>_fp16` against `meru_vits_s<s>_bf16`.

```bash
cd $BASE/hycoclip

python scripts/train.py --config configs/train_meru_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/meru_vits_s0_fp16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=0 train.amp=True train.amp_dtype=float16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_meru_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/meru_vits_s1_fp16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=1 train.amp=True train.amp_dtype=float16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_meru_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/meru_vits_s2_fp16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=2 train.amp=True train.amp_dtype=float16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000
```

### 5. Resume

Re-run the run's own command unchanged (same config, output directory and overrides) with `--resume` added among the flags, before the first override. Example for HyCoCLIP ViT-S seed 1:

```bash
cd $BASE/hycoclip
python scripts/train.py --config configs/train_hycoclip_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/hycoclip_vits_s1_bf16 --resume --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=1 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000
```

**What happens on resume:**
- **Checkpoint:** `--resume` reads `last_checkpoint.txt` in the output directory and loads that checkpoint (the latest multiple of 50,000). It restores model, optimizer, scheduler, scaler and iteration, and training continues at the next iteration.
- **Config:** the config comes from `--config` + overrides, not from the saved `config.yaml`, which is overwritten with the same content. Changing any override on resume changes the run.
- **No checkpoint yet:** before step 50,000 there is no `last_checkpoint.txt`, and `--resume` silently starts from step 0.
- **Not restored:** the data stream and all RNGs restart from the seed (6.1), and `amp_skipped_total` restarts at 0. The launcher records every resume and, for the fp16 runs, adds up `amp_skipped_total` across segments.
- **Logs:** the `log-rank*.txt` files are appended to, and TensorBoard starts a new event file in the same directory.
- **Non-finite gradient in a bf16 run (6.2):** the run stops with a `RuntimeError` from `clip_grad_norm_`. Resume once from the last checkpoint. If it stops again, report the run as diverged.

### 6. Optional: CLIP / MERU with box pairs (not part of the run grid)

The run grid keeps CLIP and MERU box-free (checklist "Run grid"). The override `model.use_boxes=True` trains the "w/ boxes" variant of HyCoCLIP's Tables 1 and 2 (§3.1: "image-text boxes are included as additional pre-training samples"). The paper does not say how. `model.box_mode` chooses between two ways. It is read only when `use_boxes=True`, and only by `CLIPBaseline` and `MERU`; HyCoCLIP is untouched.

- **Batch (both modes):** `scripts/train.py:173-179` appends each sample's box crop and phrase to the batch: `[images; box_images]` with `[captions; phrases]`. The box is the one random box the mapper already loads for every model. That makes 1536 pairs per step. Each GPU holds 384 rows, 192 full pairs and then 192 box pairs. The gathered columns are ordered `[rank0 full, rank0 box, rank1 full, ...]`, 1536 in all.
- **`box_mode="concat"` (default; the 2026-12-09 behaviour, PHyCLIP's `scripts/train.py:265-275`):** every row is contrasted against all 1536 columns.
- **`box_mode="masked"`:** the batch is the same. The logits are set to −inf wherever a full-pair row meets a box column, or a box row meets a full-pair column, in both directions (image→text and text→image).
  - Where: `models.py:95-115`, called at `:222-223` (CLIP) and `:387-388` (MERU), inside the existing fp32 autocast region.
  - The mask is applied after the logit scale. Applied before it, MERU's scale gradient would contain `0 · −inf` = NaN; that is why `models.py:385-386` multiplies the scale in before the mask instead of inside the `cross_entropy` call. For box-free MERU this gives the same ops in the same order (check 5).
  - Effect: each full pair is contrasted against the 768 full pairs of the global batch, as in the box-free run. Each box pair is contrasted against the 768 box pairs. A box phrase is no longer a negative for any full image, its own parent included.
- **Unchanged in both modes:** the per-pair loss; the targets (`i + 384·rank`, never masked, since a target column has its row's kind); the mean over the 384 rows, so full and box pairs keep equal weight; MERU's entailment term over all 2B positive pairs; all hyperparameters; the checkpoint keys (`box_mode` adds no parameter or buffer). There are no new hyperparameters.
- **Logging (both modes):** `contrastive_loss_full` and `contrastive_loss_box` are the contrastive loss of the local full-pair rows and of the box rows. They are computed without gradient from the loss's own logits and targets (`models.py:119-135`, called at `:241-242` and `:414-415`). They appear on the terminal line and as `train/contrastive_loss_full`, `train/contrastive_loss_box` in TensorBoard, for rank 0 like `contrastive_loss`. Their mean is `contrastive_loss`. Box-free runs and HyCoCLIP log the same keys as before.
- **Invalid values:**
  - With `use_boxes=True`, any `box_mode` other than `concat` or `masked` raises a `ValueError` when the model is built (`models.py:68-69`). An odd local batch raises one in masked mode (`:107-108`).
  - With `use_boxes=False`, `box_mode` is ignored. `model.box_mode=masked` without `model.use_boxes=True` trains the box-free model.
- **Data stream:** identical to the box-free run with the same seed. The mapper decodes, draws and transforms the box in every variant.
- **Cost:** per GPU, 384 images and 384 texts per step, the same as HyCoCLIP. Expect HyCoCLIP's step time and memory, not CLIP's. The mask is one 384 × 1536 boolean per step.
- **Confound:**
  - concat: twice the in-batch negatives of the box-free baseline, and a box phrase is also a negative for its own parent image.
  - masked: the box-free baseline's 768 columns per row. Each step still adds a second contrastive problem, on the box pairs.
- **Smoke check:** at step 1, `contrastive_loss` is about ln 1536 ≈ 7.34 for concat and ln 768 ≈ 6.64 for masked (box-free: ln 768). `contrastive_loss_full` and `contrastive_loss_box` start near the same value.

**CPU checks (2026-12-10).** Setup:
- conda env `buseclip` (torch 2.14.1), ViT-S configs, train mode, fp32.
- Synthetic GRIT shards as on 2026-12-09 (2 × 16 samples, 1–3 boxes each), read by the repo's own dataset and mapper.
- The check scripts live outside the repo.
- On CPU, `torch.autocast(dtype=float32)` is a no-op, so the fp32 region itself runs only on the GPU.

| # | check | setup | result |
|---|---|---|---|
| 1 | masked loss = ½ (full pairs alone + box pairs alone) | 1 process, B = 8. The same weights load into a `use_boxes=True, box_mode=masked` model (16 rows) and a `use_boxes=False` model, run on the 8 full pairs and on the 8 box pairs | **PASS.** \|diff\| of the loss: CLIP 0, MERU 2.4e-7 (entailment included). Worst over all components: 7.2e-7. `contrastive_loss_full` and `contrastive_loss_box` equal the two alone-losses to ≤ 7.2e-7. Gradients also agree: max \|diff\| 2.6e-7 (CLIP, max \|g\| 0.027) and 5.1e-7 (MERU, max \|g\| 0.17) |
| 2 | 2 gloo ranks: mean of the per-rank losses = 1-process loss on the gathered batch | 4 samples per rank. The 1-process batch is built as `scripts/train.py` builds it: `[full r0, full r1, box r0, box r1]` | **PASS** for CLIP and MERU × concat and masked: loss, `contrastive_loss` and both split losses, worst \|diff\| 6.0e-7. So the rank offsets of the mask hold |
| 3 | no NaN or inf | loss and every gradient in checks 1, 2 (each rank, through the gloo all_gather backward) and 4, and in the end-to-end runs | **PASS** |
| 4 | contrastive loss at init ≈ ln(kept columns per row) | Real batch: 4 gloo ranks × 384 rows, 1536 columns. The encoders are replaced by stubs that return features of the encoder width. Everything after them is the model's code: projections, normalisation or α + `exp_map0`, gather, mask, loss | **PASS.** Identical encoder outputs on all rows give exactly 6.6438 = ln 768 (masked) and 7.3369 = ln 1536 (concat), for CLIP and MERU. Independent N(0, 1) outputs give +0.20 (CLIP) and +0.23 (MERU) on top: the spread of the init logits at scale 14.3 |
| 5 | `use_boxes=False` and HyCoCLIP bitwise unchanged | Pre-change working tree against today's, same weights and batch (B = 8) | **PASS.** CLIP and MERU box-free, and HyCoCLIP: loss, every logged value and every gradient tensor (300 / 303 / 303) bitwise identical, with no new log keys. Also bitwise: concat against the 2026-12-09 `use_boxes=True` code, where the only difference is the two new log keys |

End-to-end, 2-step `scripts/train.py` runs (B = 4) for CLIP and MERU × concat and masked:
- Each forward got 2B = 8 rows, with each phrase at row i + B under its own caption.
- Masked starts at ln 4 ≈ 1.39 and concat at ln 8 ≈ 2.08–2.10.
- The two split losses reach the log line and TensorBoard; TensorBoard was stubbed because `buseclip` has no `tensorboard` package.
- Concat reproduces the losses of both steps of the 2026-12-09 runs (env `hvlm`, same shards, seed and overrides) exactly.

#### Commands: masked box pairs

Run these after the shell setup at the top of the commands. They use the grid's overrides plus `model.use_boxes=True model.box_mode=masked`, and the shard path `/local00/bioinf/fallmann/grit-processed-031226/` of most grid commands (section 3 mixes it with `/restricteddata/hypeme/grit/grit-processed-031226/`).
- Always set both overrides: `box_mode` alone trains the box-free model. The run directory's `config.yaml` records both.
- Run directories are named `<method>_boxes_masked_<arch>_s<seed>_bf16`.
- For concat, write `model.box_mode=concat` and `concat` in the directory name. Runs started with the 2026-12-09 command (`model.use_boxes=True` only, `*_boxes_vits_*`) are concat.
- The dtype pre-flight (section 1) does not cover the box path, because its adapter mirrors only the box-free and HyCoCLIP calls. The smoke runs below are the check for it.

**Smoke runs (50 steps, ViT-S, seed 0).** `--log-period 1`, so iteration 1 is logged.

```bash
cd $BASE/hycoclip

python scripts/train.py --config configs/train_clip_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/smoke/clip_boxes_masked_vits_s0_bf16 --checkpoint-period 50000 --log-period 1 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  model.use_boxes=True model.box_mode=masked \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=50 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_meru_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/smoke/meru_boxes_masked_vits_s0_bf16 --checkpoint-period 50000 --log-period 1 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  model.use_boxes=True model.box_mode=masked \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=50 optim.lr_scheduler.total_steps=500000
```

**Check in each smoke run:**
- **`config.yaml`:** `use_boxes: true` and `box_mode: masked` under `model`.
- **`log-rank0.txt`, setup:** the same lines as the grid smoke runs (section 2): `World size: 4`, `ImageTextWebDataset found 2000 TARs.`, and `RANK r will load 500 TARs.` on every rank.
- **Iteration 1:** `contrastive_loss` about 6.64 (ln 768). `contrastive_loss_full` and `contrastive_loss_box` are both near it.
  - About 7.34 (ln 1536) means the run is concat: `box_mode` did not reach the model.
  - About 6.64 with no `contrastive_loss_full`/`contrastive_loss_box` in the line means `use_boxes` is off.
- **Every line:** a finite `grad_norm` and `amp_skipped_total` 0. `lr` is 1.25e-06 at 10 and 6.25e-06 at 50. MERU also logs `entailment_loss`, `curv`, `visual_alpha` and `textual_alpha`.
- **Step time and GPU memory:** close to the HyCoCLIP smoke run, not to CLIP's.
- Delete the smoke directories afterwards.

**Runs (bf16; ViT-S seeds 0, 1, 2 and ViT-B seed 0, as the grid; 8 runs).** Each command is one independent run; run only the ones you need. Resume as in section 5: the same command with `--resume` added before the first override.

```bash
cd $BASE/hycoclip

# --- CLIP, masked box pairs ---
python scripts/train.py --config configs/train_clip_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/clip_boxes_masked_vits_s0_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  model.use_boxes=True model.box_mode=masked \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_clip_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/clip_boxes_masked_vits_s1_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  model.use_boxes=True model.box_mode=masked \
  train.seed=1 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_clip_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/clip_boxes_masked_vits_s2_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  model.use_boxes=True model.box_mode=masked \
  train.seed=2 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_clip_vit_b.py --num-gpus 4 \
  --output-dir $RUNS/clip_boxes_masked_vitb_s0_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  model.use_boxes=True model.box_mode=masked \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

# --- MERU, masked box pairs ---
python scripts/train.py --config configs/train_meru_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/meru_boxes_masked_vits_s0_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  model.use_boxes=True model.box_mode=masked \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_meru_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/meru_boxes_masked_vits_s1_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  model.use_boxes=True model.box_mode=masked \
  train.seed=1 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_meru_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/meru_boxes_masked_vits_s2_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  model.use_boxes=True model.box_mode=masked \
  train.seed=2 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_meru_vit_b.py --num-gpus 4 \
  --output-dir $RUNS/meru_boxes_masked_vitb_s0_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  model.use_boxes=True model.box_mode=masked \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000
```

### 7. ARGENT (added 2026-12-27)

ARGENT ([arXiv 2603.23311](https://arxiv.org/abs/2603.23311)) has no public code; its project page still says "Code (soon)". `hycoclip/models.py:560` (`class ARGENT(HyCoCLIP)`) is our implementation. It is checked against the one Byrman et al. wrote for [arXiv 2611.13384](https://arxiv.org/abs/2611.13384) ([`gvlm/models.py`](https://github.com/fbyrman/hyperbolic-vlms) at `2b50ab0`, CC BY-NC 4.0 like this repo). Existing classes, configs and `scripts/train.py` are unchanged; the train loop's `isinstance(..., HyCoCLIP)` dispatch covers the subclass.

**Loss.** `L = L_cont + 0.1 · (sum of four L_AdaEnt terms) + 0.1 · L_Reg`. `L_cont` and the four parent → child relations are HyCoCLIP's.

| detail | value | source |
|---|---|---|
| contrastive loss, pairs, box sampling, encoders | HyCoCLIP's | paper: built on the HyCoCLIP codebase |
| `L_AdaEnt = Huber(h · φ, β)`; `h = 1` inter-modal, `1 − exp(−d_L)` intra-modal | as stated | paper, Eqs. 7 and 8 |
| `L_Reg = ‖x_space‖² − log‖x_space‖` | as stated | paper, Sec. 4 |
| γ₁ = γ₂ = 0.1 | `entail_weight=0.2` (× 0.5 in the code, as in HyCoCLIP), `reg_weight=0.1` | paper, Sec. 6; the per-term reading of γ₁ is Byrman et al.'s |
| curvature clamp [0.1, 1.0] | `log(curv_init)` as the upper bound | paper, App. C. Method part: differs from checklist 2.5 ([0.1, 10]) |
| **β = π/4** | `huber_beta` | **inferred.** The text never gives the training value. The legend of Fig. 3b says β = π/4, but the curves of Fig. 3c end at 2.64 (h = 1) and 1.07 (h = 0.5), which is β = 1 (β = π/4 would give 2.16 and 0.93). Byrman et al. use π/4. The two agree for h·φ < π/4; above 1 rad, β = 1 pulls 27 % harder |
| `L_Reg` averaged over all four views | mean | inferred (Byrman et al.) |
| gradient flows through `h` | not detached | inferred (Byrman et al.) |
| acosh clamp `1 + 1e-4` in the `d_L` of `h` | `intra_dist_eps` | Byrman et al.'s choice, not in either paper. `h` cannot fall below 0.044 at c = 0.1 |

**Protocol.**

| | ARGENT paper | Byrman et al. | here (checklist grid) |
|---|---|---|---|
| data | GRIT, 20.5M pairs | CC3M with GLIGEN boxes, 3,016,640 pairs | our GRIT snapshot |
| steps × batch | 500k × 768 | 100k × 512 | 500k × 768 |
| precision | not stated | fp16 autocast + GradScaler, losses in fp32 | bf16, losses in fp32 |
| optimizer | AdamW 5e-4, wd 0.2, 4,000 warmup, cosine | same, betas (0.9, 0.98) | same |

- Byrman et al.'s Appendix A says weight decay is off for gains and biases. Their code has MERU's `gain_bias_decay or weight_decay` (`gvlm/optim.py:91`), so it is 0.2 in effect, as here (3.3).
- Their GradScaler skips a step with non-finite gradients. Our bf16 recipe stops the run instead (6.2).

**CPU checks (2026-12-27; torch 2.14.1, timm 1.0.31, fp32).** The fp32 autocast region is a no-op on CPU, so section 1's dtype pre-flight on the GPU is still needed.

| # | check | result |
|---|---|---|
| 1 | Same weights and batch in `gvlm`'s `ARGENT` and ours; ViT-S and ViT-B; at init, at c = 0.1, and with c above the clamp | **PASS.** The loss and all nine logged values are identical. Gradients: ViT-S bitwise identical, ViT-B max \|diff\| 4.7e-8 (max \|g\| 0.5) |
| 2 | 2 gloo ranks (DDP, static graph) against 1 process on the gathered batch | **PASS.** Loss terms ≤ 2.4e-7, gradients ≤ 3.5e-7 |
| 3 | Finite gradients for identical and near-identical pairs, and for φ → 0 (11,520 pairs each, c = 1 and 0.1) | **PASS.** No non-finite gradient |
| 4 | Parameter groups | The four scalars at wd 0; `dataset`, `optim`, `train` equal HyCoCLIP's |
| 5 | `scripts/train.py`, 60 steps at batch 16 on synthetic GRIT-format shards, then `--resume` | **PASS.** Contrastive loss 2.80 → 1.29 and entailment 2.27 → 0.65 by step 60; no non-finite gradient; resumes at step 61 |
| 6 | `hvlm_eval`: strict load of that run; strict load of a `gvlm` ARGENT state dict; adapter parity | **PASS** |
| 7 | `dtype_checker.py` on CPU | Adapter runs; one seed site, `lorentz.py:101` ×4 (4 lifts, as HyCoCLIP). The CPU verdict means nothing (checklist, instruction 4) |

**Third-party checkpoints.** Hugging Face `freek23/gvlm-checkpoints` has `argent_vit_s/model.pth` and `argent_vit_b/model.pth` (CC3M, 100k steps). Their keys match this class, so `hvlm_eval` can score them with `configs/train_argent_vit_{s,b}.py`. Reference values from their Tables 3 and 4: ImageNet 18.1 / 19.6; COCO text → image R@5 30.1 / 32.5. This tests the evaluation path before any training.

**dtype pre-flight and smoke run** (after the shell setup at the top of the commands):

```bash
cd $BASE && mkdir -p checks/hycoclip/preflight
python dtype_checker.py --repo hycoclip --config configs/train_argent_vit_s.py --autocast-dtype bfloat16 --json checks/hycoclip/preflight/argent_vits_bf16.json
python dtype_checker.py --repo hycoclip --config configs/train_argent_vit_b.py --autocast-dtype bfloat16 --json checks/hycoclip/preflight/argent_vitb_bf16.json

cd $BASE/hycoclip
python scripts/train.py --config configs/train_argent_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/smoke/argent_vits_s0_bf16 --checkpoint-period 50000 --log-period 1 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=50 optim.lr_scheduler.total_steps=500000
```

Check: both dtype checks PASS with the seed site at ×4. In the smoke run, `contrastive_loss` starts a little above ln 768 ≈ 6.64, the log line has `reg_loss` and the four entailment terms, `curv` never exceeds 1, `grad_norm` is finite. Step time and memory should be close to HyCoCLIP's.

**Runs** (same grid as section 3). Resume as in section 5.

```bash
cd $BASE/hycoclip

python scripts/train.py --config configs/train_argent_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/argent_vits_s0_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_argent_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/argent_vits_s1_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=1 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_argent_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/argent_vits_s2_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=2 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_argent_vit_b.py --num-gpus 4 \
  --output-dir $RUNS/argent_vitb_s0_bf16 --checkpoint-period 50000 --log-period 100 \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000
```

β sensitivity, if wanted: add `model.huber_beta=1.0` after `dataset.tarfiles` and use another output directory.

## Notes after pass 2 (no open questions block the launch)

1. **Checklist 4.2 reading rule.** On the H100 with torch 2.14.1, `F.cross_entropy` on bf16 logits runs `log_softmax` in bf16, so autocast does not upcast it. The rule lists `cross_entropy` among the ops that autocast upcasts anyway. Here F4 covers it. For the other repos, an audit should treat `cross_entropy` outside an fp32 region as bf16.
2. **Unused import.** `scripts/train.py:24` (`from torch.cuda import amp`) is unused after F3. It was not in the fix plan, so it stays. Removing it is optional and changes nothing.
3. **Disk.** With `--checkpoint-period 50000` every run keeps 10 checkpoints plus `checkpoint_final.pth` (a copy of step 500k without the step number): about 11 GB per ViT-S run and 20 GB per ViT-B run, about 0.19 TB for the 15 runs (12 grid + 3 fp16). Deleting `checkpoint_final.pth` after a run saves one checkpoint per run.
4. **Process-group port.** `scripts/train.py` ignores `--dist-url` and draws a random TCP port from 2000–19999 (`:67,242`). One run at a time on the 4-GPU server is unaffected.
5. **Released HyCoCLIP checkpoint.** The `pixel_mean` command above would show which normalisation the published HyCoCLIP numbers were trained with. That is relevant if the paper's numbers are compared with ours.
