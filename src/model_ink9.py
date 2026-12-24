"""Native ~9 um 3D ink + writing-surface model.

Backbone: the public stos residual 3D U-Net (ScrollPrize/villa, MIT), optionally initialised from the
public stos checkpoint (trained on six non-Grand-Prize scrolls). Its spacing-conditioned FiLM norms get a
per-sample voxel size (in units of the 2.4 um training pitch), so 8-9 um input is told its scale.
Optionally fused (run9+) with a frozen pretrained DINOVOL v2 3D ViT backbone (e.g.
scrollprize/dinovol_v2_ps8_with_paris4_352500, MIT) via a zero-initialized lightweight 3D residual
adapter over the 16^3 patch-token grid.
Output: a dense feature field; two 1x1 conv heads give per-voxel logits for
  - ink      (ink on the writing surface)
  - surface  (supervised writing-surface / papyrus-surface voxel)
The field is trilinearly upsampled to voxel resolution (align_corners convention of stos sample_field).
"""
from __future__ import annotations
import sys
from pathlib import Path
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]


def _villa_src() -> Path:
    for p in (ROOT / "repos" / "villa" / "vesuvius" / "src", ROOT / "villa" / "vesuvius" / "src"):
        if p.exists():
            return p
    raise FileNotFoundError("villa vesuvius/src not found")


sys.path.insert(0, str(_villa_src()))
from vesuvius.ink_detection.stos.model import stos, config_from_settings, stos_config  # noqa: E402

_DINO_CACHE: dict[str, "FrozenDinoVol"] = {}


class LoRADelta(nn.Module):
    """run13: low-rank update (LoRA) added to one frozen DINOVOL linear layer: scale * B(A(x)).
    B starts at zero, so at the start the backbone output is exactly the pretrained one."""

    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float):
        super().__init__()
        self.a = nn.Linear(in_features, rank, bias=False)
        self.b = nn.Linear(rank, out_features, bias=False)
        nn.init.kaiming_uniform_(self.a.weight, a=5 ** 0.5)
        nn.init.zeros_(self.b.weight)
        self.scale = float(alpha) / float(rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(self.a(x.float())) * self.scale


class DinoLoRABank(nn.Module):
    """run13: LoRA updates for the attention qkv and proj layers of selected DINOVOL blocks."""

    def __init__(self, blocks, dim: int, rank: int, alpha: float):
        super().__init__()
        self.blocks = tuple(int(i) for i in blocks)
        self.rank = int(rank)
        for i in self.blocks:
            self.add_module(f"qkv_{i}", LoRADelta(dim, 3 * dim, rank, alpha))
            self.add_module(f"proj_{i}", LoRADelta(dim, dim, rank, alpha))


class FrozenDinoVol:
    """Shared frozen DINOVOL v2 3D backbone (kept outside nn.Module so EMA/soup/checkpoints do not duplicate it)."""

    def __init__(self, ckpt_path: str | Path, tile_batch: int = 8):
        from vesuvius.models.build.pretrained_backbones.dinovol_2_builder import build_dinovol_2_backbone

        self.ckpt_path = str(Path(ckpt_path).resolve())
        self.tile_batch = max(1, int(tile_batch))
        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        mcfg = ck["config"]["model"]
        self.embed_dim = int(mcfg["embed_dim"])
        ps = mcfg["patch_size"]
        self.patch_size = int(ps[0]) if isinstance(ps, (list, tuple)) else int(ps)
        backbone = build_dinovol_2_backbone(mcfg)
        state = {k.removeprefix("backbone."): v for k, v in ck["teacher"].items() if k.startswith("backbone.")}
        backbone.load_state_dict(state, strict=True)
        self.backbone = backbone.cuda().to(torch.bfloat16).eval()
        self.num_prefix_tokens = int(getattr(backbone, "num_prefix_tokens", 1))
        self.mid_layers: tuple[int, ...] = ()
        self._mid_out: dict[int, list] = {}
        # run13 LoRA state (shared backbone; the bank of the model currently running the forward is set by that model)
        self.lora_blocks: tuple[int, ...] = ()
        self.active_lora: "DinoLoRABank | None" = None
        self._lora_hooks_installed = False
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def set_mid_layers(self, layers) -> None:
        """run11: also capture the outputs of these DINOVOL blocks (0-based) during extract()."""
        layers = tuple(int(i) for i in layers)
        if layers == self.mid_layers:
            return
        depth = len(self.backbone.blocks)
        for i in layers:
            if not 0 <= i < depth - 1:
                raise ValueError(f"mid layer {i} out of range for depth {depth}")
            self.backbone.blocks[i].register_forward_hook(self._make_mid_hook(i))
        self.mid_layers = layers

    def _make_mid_hook(self, i: int):
        def hook(module, inputs, output):
            self._mid_out.setdefault(i, []).append(output[0] if isinstance(output, tuple) else output)
        return hook

    def enable_lora(self, blocks) -> None:
        """run13: install forward hooks that add the active model's LoRA updates to qkv/proj of these blocks."""
        blocks = tuple(int(i) for i in blocks)
        depth = len(self.backbone.blocks)
        for i in blocks:
            if not 0 <= i < depth:
                raise ValueError(f"LoRA block {i} out of range for depth {depth}")
        if self.lora_blocks and self.lora_blocks != blocks:
            raise ValueError(f"DINOVOL LoRA already enabled for blocks {self.lora_blocks}, asked for {blocks}")
        if not self._lora_hooks_installed:
            for i in blocks:
                attn = self.backbone.blocks[i].attn
                if attn.qkv is None:
                    raise RuntimeError("LoRA expects a fused qkv projection")
                if attn.q_bias is not None and not attn.qkv_bias_separate:
                    # this attention computes qkv with F.linear (bypassing the qkv module), so switch to the
                    # equivalent module call + separate bias add, which lets the qkv forward hook see it
                    attn.qkv_bias_separate = True
                attn.qkv.register_forward_hook(self._make_lora_hook(f"qkv_{i}"))
                attn.proj.register_forward_hook(self._make_lora_hook(f"proj_{i}"))
            self._lora_hooks_installed = True
        self.lora_blocks = blocks

    def _make_lora_hook(self, name: str):
        def hook(module, inputs, output):
            bank = self.active_lora
            if bank is None:
                return output
            delta = getattr(bank, name)(inputs[0])
            return output + delta.to(output.dtype)
        return hook

    def _forward_blocks(self, tiles: torch.Tensor, lora_grad: bool) -> torch.Tensor:
        """run13: same computation as backbone.forward_features(tiles)["x_norm_patchtokens"], but when LoRA is
        trained, the blocks before the first LoRA block run without gradients (their outputs do not depend on
        any LoRA weight), which saves graphics memory."""
        bb = self.backbone
        if not lora_grad:
            with torch.no_grad():
                o = bb.forward_features(tiles, masks=None)
                return o["x_norm_patchtokens"] if isinstance(o, dict) else o
        first = min(self.lora_blocks)
        with torch.no_grad():
            x, rot, rope_shape = bb.prepare_tokens_with_masks(tiles, None, view_kind="global")
            for bi in range(first):
                x = bb.blocks[bi](x, rope=rot, rope_shape=rope_shape)
        x = x.detach()
        for bi in range(first, len(bb.blocks)):
            # gradient checkpointing: recompute this block in backward instead of storing its activations (fits 8 GB)
            x = checkpoint(bb.blocks[bi], x, rope=rot, rope_shape=rope_shape, use_reentrant=False)
        x = bb.norm(x)
        return x[:, self.num_prefix_tokens:]

    def _tokens_to_grid(self, tok: torch.Tensor, B: int) -> torch.Tensor:
        return tok.view(B, 2, 2, 2, 8, 8, 8, self.embed_dim).permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(B, self.embed_dim, 16, 16, 16)

    def extract(self, ct_BDHW: torch.Tensor, with_mid: bool = False):
        """Extract dense 3D patch features for (B, 128, 128, 128) CT via 2x2x2 64^3 native-res tiling -> (B, C, 16, 16, 16)."""
        B, D, H, W = ct_BDHW.shape
        if (D, H, W) != (128, 128, 128) or self.patch_size != 8:
            raise ValueError(f"FrozenDinoVol expects 128^3 input with patch_size=8, got {(D, H, W)} ps={self.patch_size}")
        mean = ct_BDHW.mean(dim=(1, 2, 3), keepdim=True)
        std = ct_BDHW.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
        x = ((ct_BDHW - mean) / std).to(torch.bfloat16)
        tiles = x.view(B, 2, 64, 2, 64, 2, 64).permute(0, 1, 3, 5, 2, 4, 6).reshape(B * 8, 1, 64, 64, 64)
        outs = []
        self._mid_out.clear()
        lora_grad = bool(self.lora_blocks) and self.active_lora is not None and torch.is_grad_enabled()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, B * 8, self.tile_batch):
                outs.append(self._forward_blocks(tiles[i:i + self.tile_batch], lora_grad))
        tok = torch.cat(outs, dim=0)  # (B*8, 512, C)
        feat = self._tokens_to_grid(tok, B)
        if not with_mid:
            return feat
        mids = []
        for i in self.mid_layers:
            mt = torch.cat(self._mid_out.pop(i), dim=0)[:, self.num_prefix_tokens:]  # all tile chunks, cls/register tokens dropped
            mids.append(self._tokens_to_grid(mt, B))
        return feat, mids


def get_frozen_dinovol(ckpt_path: str | Path, tile_batch: int = 8) -> FrozenDinoVol:
    key = str(Path(ckpt_path).resolve())
    if key not in _DINO_CACHE:
        _DINO_CACHE[key] = FrozenDinoVol(key, tile_batch=tile_batch)
    else:
        _DINO_CACHE[key].tile_batch = max(1, int(tile_batch))
    return _DINO_CACHE[key]


class InkSurfaceNet(nn.Module):
    def __init__(self, config: stos_config, field_stride_out: int | None = None,
                 dinovol_ckpt: str | Path | None = None, dino_tile_batch: int = 8,
                 dino_mid_layers=(), dino_lora_blocks=(), dino_lora_rank: int = 8, dino_lora_alpha: float = 8.0):
        super().__init__()
        self.backbone = stos(config)
        fw = config.field_width
        self.ink_head = nn.Conv3d(fw, 1, 1)
        self.surface_head = nn.Conv3d(fw, 1, 1)
        self.field_stride = config.field_stride
        self.dinovol_ckpt = str(dinovol_ckpt) if dinovol_ckpt else ""
        self.dino_tile_batch = int(dino_tile_batch)
        if self.dinovol_ckpt:
            dino = get_frozen_dinovol(self.dinovol_ckpt, tile_batch=self.dino_tile_batch)
            ng = 8 if fw % 8 == 0 else 4 if fw % 4 == 0 else 1
            self.dino_adapter = nn.Sequential(
                nn.Conv3d(dino.embed_dim, fw, 1, bias=False),
                nn.GroupNorm(ng, fw),
                nn.GELU(),
                nn.Conv3d(fw, fw, 3, padding=1, bias=True),
            )
            nn.init.zeros_(self.dino_adapter[-1].weight)
            nn.init.zeros_(self.dino_adapter[-1].bias)
            self.dino_mid_layers = tuple(int(i) for i in (dino_mid_layers or ()))
            if self.dino_mid_layers:
                # run11 multi-scale adapter: features from earlier DINOVOL blocks, each normalized by a learned
                # LayerNorm, projected 1x1, averaged, then a zero-initialized 3x3 conv adds them to the field.
                # Zero init means the model starts exactly as the run9/run10 single-scale model.
                dino.set_mid_layers(self.dino_mid_layers)
                self.dino_mid_norms = nn.ModuleList([nn.LayerNorm(dino.embed_dim) for _ in self.dino_mid_layers])
                self.dino_mid_projs = nn.ModuleList([nn.Conv3d(dino.embed_dim, fw, 1) for _ in self.dino_mid_layers])
                self.dino_mid_out = nn.Conv3d(fw, fw, 3, padding=1)
                nn.init.zeros_(self.dino_mid_out.weight)
                nn.init.zeros_(self.dino_mid_out.bias)
            self.dino_lora_blocks = tuple(int(i) for i in (dino_lora_blocks or ()))
            if self.dino_lora_blocks:
                # run13: LoRA adapters let the frozen pretrained DINOVOL backbone adapt slightly to ink detection.
                dino.enable_lora(self.dino_lora_blocks)
                self.dino_lora = DinoLoRABank(self.dino_lora_blocks, dino.embed_dim, dino_lora_rank, dino_lora_alpha)
        else:
            self.dino_mid_layers = ()
            self.dino_lora_blocks = ()
            self.dino_adapter = None

    @classmethod
    def from_stos_checkpoint(cls, path: str | Path, field_stride: int = 1,
                             dinovol_ckpt: str | Path | None = None, dino_tile_batch: int = 8,
                             dino_mid_layers=(), dino_lora_blocks=(), dino_lora_rank: int = 8,
                             dino_lora_alpha: float = 8.0):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        settings = dict(ck["settings"])
        settings["field_stride"] = field_stride
        cfg = config_from_settings(settings)
        m = cls(cfg, dinovol_ckpt=dinovol_ckpt, dino_tile_batch=dino_tile_batch, dino_mid_layers=dino_mid_layers,
                dino_lora_blocks=dino_lora_blocks, dino_lora_rank=dino_lora_rank, dino_lora_alpha=dino_lora_alpha)
        state = {k.removeprefix("_orig_mod."): v for k, v in ck["teacher"].items()}
        missing, unexpected = m.backbone.load_state_dict(state, strict=False)
        # field_stride only changes readout, weights should match exactly
        if missing or unexpected:
            raise RuntimeError(f"stos load mismatch missing={missing} unexpected={unexpected}")
        # init ink head from stos linear ink head if shapes allow
        lin_w = state.get("ink.linear.weight")
        if lin_w is not None and tuple(lin_w.shape) == (1, cfg.field_width):
            with torch.no_grad():
                m.ink_head.weight.copy_(lin_w.reshape(1, cfg.field_width, 1, 1, 1))
                m.ink_head.bias.copy_(state["ink.linear.bias"].reshape(1))
        return m

    def forward(self, ct_VDHW: torch.Tensor, spacing_V: torch.Tensor | None = None):
        valid = torch.ones_like(ct_VDHW, dtype=torch.bool)
        field = self.backbone(ct_VDHW, valid, spacing_V)
        if self.dino_adapter is not None:
            dino = get_frozen_dinovol(self.dinovol_ckpt, tile_batch=self.dino_tile_batch)
            if self.dino_lora_blocks:
                dino.active_lora = self.dino_lora
            if self.dino_mid_layers:
                df, mids = dino.extract(ct_VDHW, with_mid=True)
            else:
                df = dino.extract(ct_VDHW)
            df_proj = self.dino_adapter(df.to(field.dtype))
            if self.dino_mid_layers:
                acc = None
                for mf, ln, pj in zip(mids, self.dino_mid_norms, self.dino_mid_projs):
                    z = ln(mf.float().permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
                    z = pj(z.to(field.dtype))
                    acc = z if acc is None else acc + z
                mid_proj = self.dino_mid_out(F.gelu(acc / len(mids)))
                if mid_proj.shape[2:] != df_proj.shape[2:]:
                    mid_proj = F.interpolate(mid_proj, size=df_proj.shape[2:], mode="trilinear", align_corners=False)
                df_proj = df_proj + mid_proj
            if df_proj.shape[2:] != field.shape[2:]:
                df_proj = F.interpolate(df_proj, size=field.shape[2:], mode="trilinear", align_corners=False)
            field = field + df_proj
        D, H, W = ct_VDHW.shape[1:]
        ink = self.ink_head(field)
        surf = self.surface_head(field)
        if ink.shape[2:] != (D, H, W):
            ink = F.interpolate(ink, size=(D, H, W), mode="trilinear", align_corners=False)
            surf = F.interpolate(surf, size=(D, H, W), mode="trilinear", align_corners=False)
        return ink[:, 0], surf[:, 0]
