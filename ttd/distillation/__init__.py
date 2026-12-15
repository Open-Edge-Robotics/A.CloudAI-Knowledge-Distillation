from .base_kd import Base_KD


def build_distillation(server_cfg, ckpt_path, img_path):
    if server_cfg.kd_framework == 'base':
        return Base_KD(server_cfg, ckpt_path, img_path)
    else:     
        raise ValueError(f"Unknown kd_framework: {server_cfg.kd_framework}")