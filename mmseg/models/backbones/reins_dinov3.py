import torch
import torch.nn.functional as F
from mmseg.models.builder import BACKBONES, MODELS
from .tools.reins import Reins
from .dinov3 import DinoV3VisionTransformer
from .utils import set_requires_grad, set_train

@BACKBONES.register_module()
class ReinsDinoV3VisionTransformer(DinoV3VisionTransformer):
    def __init__(self,
                 reins_config=None,
                 **kwargs):
        super().__init__(**kwargs)
        self.reins: Reins = MODELS.build(reins_config)

    def train(self, mode: bool = True):
        if not mode:
            return super().train(mode)
        set_requires_grad(self, ["reins"])
        set_train(self, ["reins"])

    def forward_features(self, x, masks=None):
        # DinoV3's prepare returns x (flattened) and spatial shape (H, W)
        x, (H, W) = self.prepare_tokens_with_masks(x, masks)
        
        B, N, C = x.shape
        # Token structure: [CLS, Registers(Optional), Patches]
        
        outs = []
        for idx, blk in enumerate(self.blocks):
            if self.rope_embed is not None:
                rope_sincos = self.rope_embed(H=H, W=W)
            else:
                rope_sincos = None
            x = blk(x, rope_sincos)

            # --- Reins Injection Start ---
            # Reins typically expects [CLS, Patches]. 
            # If registers exist, we split -> apply Reins -> concat back.
            
            if self.n_storage_tokens > 0:
                # x: [B, 1 + n_reg + H*W, C]
                cls_token = x[:, 0:1]
                regs = x[:, 1:1+self.n_storage_tokens]
                patches = x[:, 1+self.n_storage_tokens:]
                
                # Construct input for Reins: [CLS, Patches]
                reins_in = torch.cat([cls_token, patches], dim=1)
                
                # Apply Reins
                reins_out = self.reins.forward(
                    reins_in,
                    idx,
                    batch_first=True,
                    has_cls_token=True
                )
                
                # Split output back
                cls_token_out = reins_out[:, 0:1]
                patches_out = reins_out[:, 1:]
                
                # Reconstruct original structure: [CLS, Registers, Patches]
                x = torch.cat([cls_token_out, regs, patches_out], dim=1)
            else:
                # Standard case: [CLS, Patches]
                x = self.reins.forward(
                    x, 
                    idx, 
                    batch_first=True, 
                    has_cls_token=True
                )
            # --- Reins Injection End ---

            if idx in self.out_indices:
                # Extract only patch tokens for segmentation output
                # Patches start after CLS (1) + Registers (n_storage_tokens)
                patch_tokens = x[:, 1+self.n_storage_tokens:]
                
                # Reshape: (B, H*W, C) -> (B, C, H, W)
                out = patch_tokens.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
                outs.append(out)

        return self.reins.return_auto(outs)

    def forward(self, x):
        ret = self.forward_features(x)
        # Handle Reins tuple return which Base Class forward omits
        if isinstance(ret, tuple):
             outs = ret[0]
        else:
             outs = ret
        
        # Interpolate for Mask2Former compatibility (Strides: 4, 8, 16, 32)
        if len(outs) == 4:
            outs[0] = F.interpolate(outs[0], scale_factor=4, mode="bilinear", align_corners=False)
            outs[1] = F.interpolate(outs[1], scale_factor=2, mode="bilinear", align_corners=False)
            outs[3] = F.interpolate(outs[3], scale_factor=0.5, mode="bilinear", align_corners=False)
        return ret

    def state_dict(self, destination, prefix, keep_vars):
        state = super().state_dict(destination, prefix, keep_vars)
        keys = [k for k in state.keys() if "rein" not in k]
        for key in keys:
            state.pop(key)
            if key in destination:
                destination.pop(key)
        return state
