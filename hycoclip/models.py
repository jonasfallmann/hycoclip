#---------------------------------------
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#---------------------------------------

# Modified from github.com/facebookresearch/meru

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

import hycoclip.utils.distributed as dist
from hycoclip import lorentz as L
from hycoclip.encoders.text_encoders import TransformerTextEncoder


class CLIPBaseline(nn.Module):
    """
    Re-implementation of the CLIP model that uses an image-text contrastive
    loss as a training objective and embeds images and text in a Euclidean space.

    Reference: CLIP paper (https://arxiv.org/abs/2103.00020)
    """

    def __init__(
        self,
        visual: nn.Module,
        textual: TransformerTextEncoder,
        embed_dim: int,
        pixel_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        pixel_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        use_boxes: bool = False,
        box_mode: str = "concat",
    ):
        """
        Args:
            visual: ConvNet or ViT image encoder to compute image features.
            textual: Transformer-based encoder to compute text features.
            embed_dim: Size of the visual and textual embedding vectors for
                computing pairwise similarity matrix.
            pixel_mean: Normalize input images by this color mean. Default value
                is of ImageNet color, set to `(0, 0, 0)` for no normalization.
            pixel_std: Normalize input images by this color std. Default value
                is of ImageNet color, set to `(1, 1, 1)` for no normalization.
            use_boxes: If True, `scripts/train.py` appends each sample's box crop
                and box phrase to the batch as an extra image-text pair (2x the
                pairs per step), and `forward` takes the first half of its local
                rows as full pairs and the second half as box pairs. Pass it by
                keyword.
            box_mode: Read only if `use_boxes` is True. "concat": every row is
                contrasted against all gathered columns. "masked": full-pair rows
                see only full-pair columns and box rows only box columns (logits
                set to -inf across the two kinds). Pass it by keyword.
        """
        super().__init__()
        self.visual = visual
        self.textual = textual
        self.embed_dim = embed_dim
        self.use_boxes = use_boxes
        self.box_mode = box_mode
        if use_boxes and box_mode not in ("concat", "masked"):
            raise ValueError(f"box_mode must be 'concat' or 'masked', got {box_mode!r}")

        # Linear layers to project image and text features such that they have
        # same size before computing dot-product similarity.
        self.visual_proj = nn.Linear(visual.width, embed_dim, bias=False)
        self.textual_proj = nn.Linear(textual.width, embed_dim, bias=False)

        # CLIP-style initialization of projection layers.
        nn.init.normal_(self.visual_proj.weight, std=visual.width**-0.5)
        nn.init.normal_(self.textual_proj.weight, std=textual.width**-0.5)

        # Initialize a learnable logit scale parameter.
        self.logit_scale = nn.Parameter(torch.tensor(1 / 0.07).log())

        # Color mean/std to normalize image.
        self.register_buffer("pixel_mean", torch.tensor(pixel_mean).view(-1, 1, 1))
        self.register_buffer("pixel_std", torch.tensor(pixel_std).view(-1, 1, 1))

        # Get rank of current GPU process for gathering features.
        self._rank = dist.get_rank()

    @property
    def device(self) -> torch.device:
        return self.logit_scale.device

    @staticmethod
    def _mask_box_logits(
        image_logits: torch.Tensor, text_logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        `box_mode="masked"`: set the logits to -inf wherever a full-pair row meets
        a box column or a box row meets a full-pair column, in both directions.
        Local rows are `[full; box]` halves; the gathered columns are `[rank0 full,
        rank0 box, rank1 full, ...]`, one block of local-row size per rank. The
        target column `i + rows * rank` has the same kind as row `i`, so it is
        never masked. Apply after the logit scale: `0 * -inf` in its gradient is NaN.
        """
        rows, cols = image_logits.shape
        if rows % 2:
            raise ValueError(f"use_boxes needs an even local batch, got {rows} rows")
        row_is_box = torch.arange(rows, device=image_logits.device) >= rows // 2
        col_is_box = torch.arange(cols, device=image_logits.device) % rows >= rows // 2
        mask = row_is_box[:, None] != col_is_box[None, :]
        return (
            image_logits.masked_fill(mask, float("-inf")),
            text_logits.masked_fill(mask, float("-inf")),
        )

    @staticmethod
    @torch.no_grad()
    def _box_split_losses(
        image_logits: torch.Tensor, text_logits: torch.Tensor, targets: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """
        For logging only (`use_boxes=True`, both modes): the contrastive loss of
        the local full-pair rows (first half) and of the box rows (second half),
        from the same logits and targets as the loss. Their mean is the loss.
        """
        per_row = 0.5 * (
            F.cross_entropy(image_logits, targets, reduction="none")
            + F.cross_entropy(text_logits, targets, reduction="none")
        )
        half = per_row.shape[0] // 2
        return {
            "contrastive_loss_full": per_row[:half].mean(),
            "contrastive_loss_box": per_row[half:].mean(),
        }

    def encode_image(self, images: torch.Tensor, project: bool):
        """
        Args:
            images: Image batch in BCHW format, with pixel values in `[0, 1]`.
            project: Project features to a unit hypersphere through L2 normalization.

        Returns:
            Batch of image features of shape `(B, visual.width)`.
        """
        images = (images - self.pixel_mean) / self.pixel_std
        image_feats = self.visual(images)
        image_feats = self.visual_proj(image_feats)

        if project:
            image_feats = F.normalize(image_feats, dim=-1)

        return image_feats

    def encode_text(self, tokens: list[torch.Tensor], project: bool):
        """
        Args:
            tokens: List of tensors, each containing text tokens. Tensors may have
                variable length (they will be padded internally).
            project: Project features to a unit hypersphere through L2 normalization.
        """

        # Truncate tokens that are longer than context_length:
        for idx, inst_tokens in enumerate(tokens):
            if len(inst_tokens) > self.textual.context_length:
                eot_token = inst_tokens[-1]
                inst_tokens = inst_tokens[: self.textual.context_length]
                inst_tokens[-1] = eot_token
                tokens[idx] = inst_tokens

        # Pad all tokens on the right.
        tokens = torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True)
        tokens = tokens.to(self.device)

        # shape: (batch_size, context_length, textual.width)
        text_feats = self.textual(tokens)

        # Get features for [EOS] position and apply projection. `[EOS]` token ID
        # is the largest number in the vocabulary of tokenizer.
        _eos_indices = tokens.argmax(dim=-1)
        batch_idxs = torch.arange(text_feats.shape[0])
        text_feats = text_feats[batch_idxs, _eos_indices]
        text_feats = self.textual_proj(text_feats)

        if project:
            text_feats = F.normalize(text_feats, dim=-1)

        return text_feats

    def forward(
        self, images: torch.Tensor, tokens: list[torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            images: Image batch in BCHW format, with pixel values in `[0, 1]`.
            tokens: List of tensors, each containing text tokens. Tensors may have
                variable length (they will be padded internally).
        """

        # shape: (batch_size, embed_dim)
        image_feats = self.encode_image(images, project=True)
        text_feats = self.encode_text(tokens, project=True)

        # Get features from all GPUs to increase negatives for contrastive loss.
        # These will be lists of tensors with length = world size.
        all_image_feats = dist.gather_across_processes(image_feats)
        all_text_feats = dist.gather_across_processes(text_feats)

        # shape: (batch_size * world_size, embed_dim)
        all_image_feats = torch.cat(all_image_feats, dim=0)
        all_text_feats = torch.cat(all_text_feats, dim=0)

        # Clamp temperature such that logits are not scaled more than 100x.
        # ln(100) = ~4.6052
        self.logit_scale.data = torch.clamp(self.logit_scale.data, max=4.6052)
        _scale = self.logit_scale.exp()

        # Compute logits for image-text contrastive loss: cosine similarity.
        with torch.autocast(self.device.type, dtype=torch.float32):
            image_logits = _scale * image_feats @ all_text_feats.T
            text_logits = _scale * text_feats @ all_image_feats.T
            if self.use_boxes and self.box_mode == "masked":
                image_logits, text_logits = self._mask_box_logits(image_logits, text_logits)

        # Compute cross entropy loss: we compute log probabilities and take the
        # diagonal elements as targets: image[i] should match text[i] in batch.
        # Shift the targets according to rank of GPU process (we assume that all
        # GPU processes have the same local batch size).
        batch_size = image_feats.shape[0]
        targets = torch.arange(batch_size, device=image_logits.device)
        targets = targets + batch_size * self._rank

        loss = 0.5 * (
            F.cross_entropy(image_logits, targets)
            + F.cross_entropy(text_logits, targets)
        )
        output_dict = {
            "loss": loss,
            "logging": {"contrastive_loss": loss, "logit_scale": _scale},
        }
        if self.use_boxes:
            output_dict["logging"].update(self._box_split_losses(image_logits, text_logits, targets))
        return output_dict


class MERU(CLIPBaseline):
    """
    Implementation of MERU model that embeds images and text in a hyperbolic space.

    Reference: MERU paper (https://arxiv.org/abs/2304.09172)
    """

    def __init__(
        self,
        visual: nn.Module,
        textual: TransformerTextEncoder,
        embed_dim: int,
        curv_init: float = 1.0,
        learn_curv: bool = True,
        entail_weight: float = 0.0,
        use_boxes: bool = False,
        pixel_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        pixel_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        box_mode: str = "concat",
    ):
        """
        Un-documented args are same as `CLIPBaseline`.

        Args:
            curv_init: Positive scalar that denotes negative Hyperboloid curvature.
            learn_curv: Whether to learn the curvature parameter during training.
            entail_weight: Weight for the entailment loss component.
        """
        super().__init__(visual, textual, embed_dim, pixel_mean, pixel_std, use_boxes=use_boxes, box_mode=box_mode)

        # Initialize curvature parameter. Hyperboloid curvature will be `-curv`.
        self.curv = nn.Parameter(
            torch.tensor(curv_init).log(), requires_grad=learn_curv
        )
        # When learning the curvature parameter, restrict it in this interval to
        # prevent training instability.
        self._curv_minmax = {
            "max": math.log(curv_init * 10),
            "min": math.log(curv_init / 10),
        }
        self.entail_weight = entail_weight

        # Learnable scalars to ensure that image/text features have an expected
        # unit norm before exponential map (at initialization).
        self.visual_alpha = nn.Parameter(torch.tensor(embed_dim**-0.5).log())
        self.textual_alpha = nn.Parameter(torch.tensor(embed_dim**-0.5).log())

    def encode_image(self, images: torch.Tensor, project: bool):
        """
        Args:
            images: Image batch in BCHW format, with pixel values in `[0, 1]`.
            project: Lift features from the encoder onto the Hyperboloid.

        Returns:
            Batch of image features of shape `(B, visual.width)`.
        """

        # Get Euclidean features from the encoder (without L2 normalization).
        image_feats = super().encode_image(images, project=False)

        # These features are space components of embeddings in the tangent
        # space of the Hyperboloid origin (which is Euclidean). Apply projection.
        if project:
            image_feats = image_feats * self.visual_alpha.exp()
            with torch.autocast(self.device.type, dtype=torch.float32):
                image_feats = L.exp_map0(image_feats, self.curv.exp())

        return image_feats

    def encode_text(self, tokens: list[torch.Tensor], project: bool):
        """
        Args:
            tokens: List of tensors, each containing text tokens. Tensors may have
                variable length (they will be padded internally).
            project: Lift features from the encoder onto the Hyperboloid.
        """

        # Get Euclidean features from the encoder (without L2 normalization).
        text_feats = super().encode_text(tokens, project=False)

        if project:
            text_feats = text_feats * self.textual_alpha.exp()
            with torch.autocast(self.device.type, dtype=torch.float32):
                text_feats = L.exp_map0(text_feats, self.curv.exp())

        return text_feats

    def forward(
        self, images: torch.Tensor,
        tokens: list[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            images: Image batch in BCHW format, with pixel values in `[0, 1]`.
            tokens: List of tensors, each containing text tokens. Tensors may have
                variable length (they will be padded internally).
        """

        self.curv.data = torch.clamp(self.curv.data, **self._curv_minmax)
        _curv = self.curv.exp()

        # Clamp scaling factors such that they do not up-scale the feature norms.
        # Once `exp(scale) = 1`, they can simply be removed during inference.
        self.visual_alpha.data = torch.clamp(self.visual_alpha.data, max=0.0)
        self.textual_alpha.data = torch.clamp(self.textual_alpha.data, max=0.0)

        # shape: (batch_size, embed_dim)
        image_feats = self.encode_image(images, project=True)
        text_feats = self.encode_text(tokens, project=True)

        # Get features from all GPUs to increase negatives for contrastive loss.
        # These will be lists of tensors with length = world size.
        all_image_feats = dist.gather_across_processes(image_feats)
        all_text_feats = dist.gather_across_processes(text_feats)

        # shape: (batch_size * world_size, embed_dim)
        all_image_feats = torch.cat(all_image_feats, dim=0)
        all_text_feats = torch.cat(all_text_feats, dim=0)

        # Compute all necessary loss components. We enclose the entire block with
        # autocast to force a higher floating point precision.
        with torch.autocast(self.device.type, dtype=torch.float32):
            # Compute logits for contrastive loss.
            image_logits = -L.pairwise_dist(image_feats, all_text_feats, _curv)
            text_logits = -L.pairwise_dist(text_feats, all_image_feats, _curv)

            # Compute cross entropy loss: we compute log probabilities and take the
            # diagonal elements as targets: image[i] should match text[i] in batch.
            # Shift the targets according to rank of GPU process (we assume that all
            # GPU processes have the same local batch size).
            batch_size = image_feats.shape[0]
            targets = torch.arange(batch_size, device=image_logits.device)
            targets = targets + batch_size * self._rank

            # Clamp temperature such that logits are not scaled more than 100x.
            # ln(100) = ~4.6052
            self.logit_scale.data = torch.clamp(self.logit_scale.data, max=4.6052)
            _scale = self.logit_scale.exp()

            image_logits = _scale * image_logits
            text_logits = _scale * text_logits
            if self.use_boxes and self.box_mode == "masked":
                image_logits, text_logits = self._mask_box_logits(image_logits, text_logits)

            contrastive_loss = 0.5 * (
                nn.functional.cross_entropy(image_logits, targets)
                + nn.functional.cross_entropy(text_logits, targets)
            )

            # Hyperbolic entailment loss: text should entail matching image.
            _angle = L.oxy_angle(text_feats, image_feats, _curv)
            _aperture = L.half_aperture(text_feats, _curv)

            entailment_loss = torch.clamp(_angle - _aperture, min=0).mean()

            loss = contrastive_loss
            if self.entail_weight > 0:
                loss = loss + self.entail_weight * entailment_loss

            output_dict = {
                "loss": loss,
                "logging": {
                    "contrastive_loss": contrastive_loss,
                    "entailment_loss": entailment_loss,
                    "logit_scale": _scale,
                    "curv": _curv,
                },
            }
            if self.use_boxes:
                output_dict["logging"].update(self._box_split_losses(image_logits, text_logits, targets))

        return output_dict


class HyCoCLIP(MERU):
    """
    Our HyCoCLIP model, that modifies MERU and CLIP to embed images, texts and their localized box 
    information hierarchically in a hyperbolic space.
    """

    def __init__(
        self,
        visual: nn.Module,
        textual: TransformerTextEncoder,
        embed_dim: int,
        curv_init: float = 1.0,
        learn_curv: bool = True,
        entail_weight: float = 0.0,
        use_boxes: bool = True,
        pixel_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        pixel_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        eta_inter: float = 0.7,
        eta_intra: float = 1.2,
    ):
        """
        Un-documented args are same as `MERU`.

        Args:
            use_boxes: Whether to use box images and texts for training.
        """
        super().__init__(visual, textual, embed_dim, curv_init, learn_curv, entail_weight, use_boxes=use_boxes, pixel_mean=pixel_mean, pixel_std=pixel_std)
        self.eta_inter, self.eta_intra = eta_inter, eta_intra  # aperture scales
        assert use_boxes, "HyCoCLIP requires box images and texts to function."

    def forward(
        self, images: torch.Tensor, box_images: torch.Tensor,
        tokens: list[torch.Tensor], box_tokens: list[torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            images: Image batch in BCHW format, with pixel values in `[0, 1]`.
            tokens: List of tensors, each containing text tokens. Tensors may have
                variable length (they will be padded internally).
        """

        self.curv.data = torch.clamp(self.curv.data, **self._curv_minmax)
        _curv = self.curv.exp()

        # Clamp scaling factors such that they do not up-scale the feature norms.
        # Once `exp(scale) = 1`, they can simply be removed during inference.
        self.visual_alpha.data = torch.clamp(self.visual_alpha.data, max=0.0)
        self.textual_alpha.data = torch.clamp(self.textual_alpha.data, max=0.0)

        # shape: (batch_size, embed_dim)
        image_feats = self.encode_image(images, project=True)
        text_feats = self.encode_text(tokens, project=True)

        box_image_feats = self.encode_image(box_images, project=True)
        box_text_feats = self.encode_text(box_tokens, project=True)

        # Get features from all GPUs to increase negatives for contrastive loss.
        # These will be lists of tensors with length = world size.
        all_image_feats = dist.gather_across_processes(image_feats)
        all_text_feats = dist.gather_across_processes(text_feats)

        # shape: (batch_size * world_size, embed_dim)
        all_image_feats = torch.cat(all_image_feats, dim=0)
        all_text_feats = torch.cat(all_text_feats, dim=0)


        # Compute all necessary loss components. We enclose the entire block with
        # autocast to force a higher floating point precision.
        with torch.autocast(self.device.type, dtype=torch.float32):
            # Compute logits for contrastive loss.
            image_logits = -L.pairwise_dist(image_feats, all_text_feats, _curv)
            text_logits = -L.pairwise_dist(text_feats, all_image_feats, _curv)
            box_image_logits = -L.pairwise_dist(box_image_feats, all_text_feats, _curv)
            box_text_logits = -L.pairwise_dist(box_text_feats, all_image_feats, _curv)

            # Compute cross entropy loss: we compute log probabilities and take the
            # diagonal elements as targets: image[i] should match text[i] in batch.
            # Shift the targets according to rank of GPU process (we assume that all
            # GPU processes have the same local batch size).
            batch_size = image_feats.shape[0]
            targets = torch.arange(batch_size, device=image_logits.device)
            targets = targets + batch_size * self._rank

            # Clamp temperature such that logits are not scaled more than 100x.
            # ln(100) = ~4.6052
            self.logit_scale.data = torch.clamp(self.logit_scale.data, max=4.6052)
            _scale = self.logit_scale.exp()

            contrastive_loss = 0.25 * (
                nn.functional.cross_entropy(_scale * image_logits, targets)
                + nn.functional.cross_entropy(_scale * text_logits, targets)
                + nn.functional.cross_entropy(_scale * box_image_logits, targets)
                + nn.functional.cross_entropy(_scale * box_text_logits, targets)
            )

            # Hyperbolic entailment loss: text should entail matching image.
            _angle = L.oxy_angle(text_feats, image_feats, _curv)
            _aperture = L.half_aperture(text_feats, _curv)

            _box_angle = L.oxy_angle(box_text_feats, box_image_feats, _curv)
            _box_aperture = L.half_aperture(box_text_feats, _curv)

            _cross_image_angle = L.oxy_angle(box_image_feats, image_feats, _curv)
            _box_image_aperture = L.half_aperture(box_image_feats, _curv)

            _cross_text_angle = L.oxy_angle(box_text_feats, text_feats, _curv)
            _box_text_aperture = L.half_aperture(box_text_feats, _curv)

            # Hyperparameters for apertures
            _global_aperture_thresh = self.eta_inter   # inter-modal
            _local_aperture_thresh = self.eta_intra    # intra-modal

            text_image_entailment_loss = torch.clamp(_angle - _global_aperture_thresh * _aperture, min=0).mean()
            box_text_image_entailment_loss = torch.clamp(_box_angle - _global_aperture_thresh * _box_aperture, min=0).mean()
            cross_image_entailment_loss = torch.clamp(_cross_image_angle - _local_aperture_thresh * _box_image_aperture, min=0).mean()
            cross_text_entailment_loss = torch.clamp(_cross_text_angle - _local_aperture_thresh * _box_text_aperture, min=0).mean()
            
            entailment_loss = 0.5 * (
                text_image_entailment_loss 
                + box_text_image_entailment_loss 
                + cross_image_entailment_loss 
                + cross_text_entailment_loss
            )

            loss = contrastive_loss
            if self.entail_weight > 0:
                loss = loss + self.entail_weight * entailment_loss

        return {
            "loss": loss,
            "logging": {
                "contrastive_loss": contrastive_loss,
                "text_image_entailment_loss": text_image_entailment_loss,
                "box_text_image_entailment_loss": box_text_image_entailment_loss,
                "cross_image_entailment_loss": cross_image_entailment_loss,
                "cross_text_entailment_loss": cross_text_entailment_loss,
                "entailment_loss": entailment_loss,
                "logit_scale": _scale,
                "curv": _curv,
            },
        }


class ARGENT(HyCoCLIP):
    """
    ARGENT (https://arxiv.org/abs/2603.23311): HyCoCLIP's contrastive loss, with an
    adaptive entailment loss and a norm regularizer in place of the entailment cones.

    With `phi(p, c)` the exterior angle at the parent `p` towards its child `c`:

        L_AdaEnt(p, c) = Huber(h(p, c) * phi(p, c), beta)
            h = 1                       inter-modal: text -> image, box text -> box image
            h = 1 - exp(-d_L(p, c))     intra-modal: box image -> image, box text -> text
        L_Reg(x) = ||x_space||^2 - log ||x_space||      (minimum at 1 / sqrt(2))

    The authors have not released code. Where the paper leaves a detail open, this
    class follows the reimplementation of Byrman et al. (arXiv 2611.13384,
    github.com/fbyrman/hyperbolic-vlms, `gvlm/models.py`). CONFORMANCE.md, section 7
    of the commands, lists which details come from the paper and which are inferred.
    """

    def __init__(
        self,
        visual: nn.Module,
        textual: TransformerTextEncoder,
        embed_dim: int,
        curv_init: float = 1.0,
        learn_curv: bool = True,
        entail_weight: float = 0.2,
        reg_weight: float = 0.1,
        huber_beta: float = math.pi / 4,
        intra_dist_eps: float = 1e-4,
        use_boxes: bool = True,
        pixel_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        pixel_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ):
        """
        Un-documented args are same as `HyCoCLIP`.

        Args:
            entail_weight: Multiplies 0.5 * (sum of the four entailment terms), as in
                HyCoCLIP. The paper's gamma_1 = 0.1 per term is therefore 0.2 here.
            reg_weight: Weight of the norm regularizer (gamma_2 in the paper).
            huber_beta: Transition point of the Huber loss, in radians.
            intra_dist_eps: `d_L` in the intra-modal weight is computed with its acosh
                argument clamped to at least `1 + intra_dist_eps`. Not in the paper; the
                default is Byrman et al.'s. It keeps `h` from falling below
                1 - exp(-0.0141 / sqrt(curv)), i.e. 0.044 at curvature 0.1.
        """
        super().__init__(visual, textual, embed_dim, curv_init, learn_curv, entail_weight, use_boxes=use_boxes, pixel_mean=pixel_mean, pixel_std=pixel_std)
        self.reg_weight = reg_weight
        self.huber_beta = huber_beta
        self.intra_dist_eps = intra_dist_eps

        # The paper clamps the curvature to [0.1, 1.0], not to MERU's [0.1, 10].
        self._curv_minmax["max"] = math.log(curv_init)

    def _adaptive_entailment_loss(
        self, parents: torch.Tensor, children: torch.Tensor, curv: torch.Tensor, intra_modal: bool
    ) -> torch.Tensor:
        """Mean of L_AdaEnt over the local batch; row `i` of `parents` entails row `i` of `children`."""
        angle = L.oxy_angle(parents, children, curv)
        if intra_modal:
            dist_to_child = L.pairwise_dist(parents, children, curv, eps=self.intra_dist_eps).diagonal()
            angle = (1.0 - torch.exp(-dist_to_child)) * angle
        return F.huber_loss(angle, torch.zeros_like(angle), delta=self.huber_beta)

    def forward(
        self, images: torch.Tensor, box_images: torch.Tensor,
        tokens: list[torch.Tensor], box_tokens: list[torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """
        Args: same as `HyCoCLIP`.
        """

        self.curv.data = torch.clamp(self.curv.data, **self._curv_minmax)
        _curv = self.curv.exp()

        # Clamp scaling factors such that they do not up-scale the feature norms.
        self.visual_alpha.data = torch.clamp(self.visual_alpha.data, max=0.0)
        self.textual_alpha.data = torch.clamp(self.textual_alpha.data, max=0.0)

        # shape: (batch_size, embed_dim)
        image_feats = self.encode_image(images, project=True)
        text_feats = self.encode_text(tokens, project=True)
        box_image_feats = self.encode_image(box_images, project=True)
        box_text_feats = self.encode_text(box_tokens, project=True)

        # Get features from all GPUs to increase negatives for contrastive loss.
        # shape: (batch_size * world_size, embed_dim)
        all_image_feats = torch.cat(dist.gather_across_processes(image_feats), dim=0)
        all_text_feats = torch.cat(dist.gather_across_processes(text_feats), dim=0)

        # Compute all loss components in fp32, as in HyCoCLIP.
        with torch.autocast(self.device.type, dtype=torch.float32):
            # Contrastive loss, identical to HyCoCLIP's.
            image_logits = -L.pairwise_dist(image_feats, all_text_feats, _curv)
            text_logits = -L.pairwise_dist(text_feats, all_image_feats, _curv)
            box_image_logits = -L.pairwise_dist(box_image_feats, all_text_feats, _curv)
            box_text_logits = -L.pairwise_dist(box_text_feats, all_image_feats, _curv)

            batch_size = image_feats.shape[0]
            targets = torch.arange(batch_size, device=image_logits.device)
            targets = targets + batch_size * self._rank

            # Clamp temperature such that logits are not scaled more than 100x.
            # ln(100) = ~4.6052
            self.logit_scale.data = torch.clamp(self.logit_scale.data, max=4.6052)
            _scale = self.logit_scale.exp()

            contrastive_loss = 0.25 * (
                F.cross_entropy(_scale * image_logits, targets)
                + F.cross_entropy(_scale * text_logits, targets)
                + F.cross_entropy(_scale * box_image_logits, targets)
                + F.cross_entropy(_scale * box_text_logits, targets)
            )

            # Adaptive entailment loss on HyCoCLIP's four parent -> child relations.
            text_image_entailment_loss = self._adaptive_entailment_loss(text_feats, image_feats, _curv, intra_modal=False)
            box_text_image_entailment_loss = self._adaptive_entailment_loss(box_text_feats, box_image_feats, _curv, intra_modal=False)
            cross_image_entailment_loss = self._adaptive_entailment_loss(box_image_feats, image_feats, _curv, intra_modal=True)
            cross_text_entailment_loss = self._adaptive_entailment_loss(box_text_feats, text_feats, _curv, intra_modal=True)

            entailment_loss = 0.5 * (
                text_image_entailment_loss
                + box_text_image_entailment_loss
                + cross_image_entailment_loss
                + cross_text_entailment_loss
            )

            # Norm regularizer, averaged over the local embeddings of all four views.
            space_norms = torch.cat([image_feats, text_feats, box_image_feats, box_text_feats]).norm(dim=-1).clamp(min=1e-8)
            reg_loss = (space_norms**2 - space_norms.log()).mean()

            loss = contrastive_loss
            if self.entail_weight > 0:
                loss = loss + self.entail_weight * entailment_loss
            if self.reg_weight > 0:
                loss = loss + self.reg_weight * reg_loss

        return {
            "loss": loss,
            "logging": {
                "contrastive_loss": contrastive_loss,
                "text_image_entailment_loss": text_image_entailment_loss,
                "box_text_image_entailment_loss": box_text_image_entailment_loss,
                "cross_image_entailment_loss": cross_image_entailment_loss,
                "cross_text_entailment_loss": cross_text_entailment_loss,
                "entailment_loss": entailment_loss,
                "reg_loss": reg_loss,
                "logit_scale": _scale,
                "curv": _curv,
            },
        }
