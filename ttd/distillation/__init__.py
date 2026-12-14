import os

from .base_kd_optim3 import Base_KD
from .base_kd_optim4 import PipelineVisualizer
from .base_kd_optim5 import ReplayKD
from .cema_kd import CEMA_KD
from .ema_teacher_kd import EMATeacherKD
from .anchor_ratio_kd import AnchorRatioKD
from .hybrid_kd_optim import Hybrid_KD
from .cotta_teacher_kd import CoTTATeacherKD
from .ditta_style_kd import DiTTAStyleKD


def build_distillation(server_cfg, ckpt_path, img_path):
    # GCNET_REPLAY=1 is a separate gate checked first, orthogonal to
    # kd_framework -- GCNetReplayKD (base_kd_replay.py, 2026-09-05 replay
    # rollout) is unrelated to the ReplayKD imported above (that one is the
    # older CEMA-style experience-replay class selected via kd_framework in
    # ('replay','cema','cema_style'); every existing caller of that path is
    # untouched by this branch). This stays the one gate for both: dispatch
    # jobs opting into the new replay buffer set GCNET_REPLAY=1 in their job
    # env (never a shell export) and leave --kd-framework base as-is.
    if os.environ.get('GCNET_REPLAY') == '1':
        from .base_kd_replay import GCNetReplayKD
        print("[KD] class=GCNetReplayKD")
        return GCNetReplayKD(server_cfg, ckpt_path, img_path)
    if server_cfg.kd_framework == 'base':
        print("[KD] class=Base_KD")
        return Base_KD(server_cfg, ckpt_path, img_path)
    elif server_cfg.kd_framework in ('replay', 'cema', 'cema_style'):
        return ReplayKD(server_cfg, ckpt_path, img_path)
    elif server_cfg.kd_framework == 'cema_full':
        # T9 (2026-09-07): the full CEMA_KD port in cema_kd.py (entropy +
        # similarity filtering, dual teacher/student TTA optimizers,
        # replay buffer) was never wired into this dispatch table -- only
        # the unrelated, older ReplayKD above was reachable via
        # ('replay','cema','cema_style'). A new kd_framework value is added
        # here rather than repurposing those three, so every existing job
        # that already used them keeps hitting ReplayKD unchanged.
        print("[KD] class=CEMA_KD")
        return CEMA_KD(server_cfg, ckpt_path, img_path)
    elif server_cfg.kd_framework in ('hybrid_tta'):
        return Hybrid_KD(server_cfg, ckpt_path, img_path)
    elif server_cfg.kd_framework == 'ema_teacher':
        # control group: teacher := EMA(student) instead of the frozen VFM
        print("[KD] class=EMATeacherKD")
        return EMATeacherKD(server_cfg, ckpt_path, img_path)
    elif server_cfg.kd_framework == 'soft_target':
        # v9 (2026-09-26): KL to the frozen VFM's normalised class scores
        # instead of CE to its arg-max label. See soft_target_kd.py.
        from .soft_target_kd import SoftTargetKD
        print("[KD] class=SoftTargetKD")
        return SoftTargetKD(server_cfg, ckpt_path, img_path)
    elif server_cfg.kd_framework == 'anchor_ratio':
        # C item: per-frame probabilistic anchor to the frozen VFM instead of
        # the EMA teacher (GCNET_ANCHOR_P env, default 0.0).
        print("[KD] class=AnchorRatioKD")
        return AnchorRatioKD(server_cfg, ckpt_path, img_path)
    elif server_cfg.kd_framework == 'cotta_teacher':
        # T4 (2026-09-07): EMA(student) teacher, but pseudo-labels come from
        # N_aug flip x scale averaged + confidence-gated views, plus CoTTA
        # stochastic restoration on the student.
        print("[KD] class=CoTTATeacherKD")
        return CoTTATeacherKD(server_cfg, ckpt_path, img_path)
    elif server_cfg.kd_framework == 'native_cotta':
        # Ablation_study/04 (2026-09-28): CoTTA's own segmentation rule (14 views, anchor
        # gate 0.69, constant EMA, restoration 0.01), publishing the EMA teacher.
        from .native_cotta_kd import NativeCoTTAKD
        return NativeCoTTAKD(server_cfg, ckpt_path, img_path)
    elif server_cfg.kd_framework == 'cema_seg':
        # Ablation_study/04 stage 2 (2026-09-28): CEMA as in the paper, for segmentation; the
        # edge side is --selector-mode cema.
        from .cema_seg_kd import CEMASegKD
        return CEMASegKD(server_cfg, ckpt_path, img_path)
    elif server_cfg.kd_framework == 'rdumb':
        # Ablation_study/04 stage 3 (2026-09-28): RDumb (ETA + periodic reset), teacher-free.
        from .rdumb_kd import RDumbKD
        return RDumbKD(server_cfg, ckpt_path, img_path)
    elif server_cfg.kd_framework == 'ams':
        # Ablation_study/04 stage 3 (2026-09-28): AMS's update rule (restore to source + 200 steps
        # on the last 250 VFM-labelled uploads every 10 s) with the frozen VFM.
        from .ams_kd import AMSKD
        return AMSKD(server_cfg, ckpt_path, img_path)
    elif server_cfg.kd_framework == 'sam3_teacher':
        # Open-vocabulary VFM teacher: SAM3 prompted with the student's own class
        # list, run in a sidecar process (torch 2.7 vs this server's 2.1). Needs no
        # source training, so it is the one teacher in this table with no
        # source-domain checkpoint behind it. See sam3_teacher_kd.py.
        from .sam3_teacher_kd import SAM3TeacherKD
        print("[KD] class=SAM3TeacherKD")
        return SAM3TeacherKD(server_cfg, ckpt_path, img_path)
    elif server_cfg.kd_framework == 'ditta_style':
        # T6 (2026-09-07): SAM2 structural prior, no teacher at all (labels
        # come from the student's own prediction + SAM2 mask propagation).
        # DiTTAStyleKD.__init__ prints its own "[KD] class=DiTTAStyleKD
        # teacher=none sam2=<ckpt>" line (richer than the plain class-name
        # line every other arm prints here), so this branch does not print
        # again.
        return DiTTAStyleKD(server_cfg, ckpt_path, img_path)
    else:
        raise ValueError(f"Unknown kd_framework: {server_cfg.kd_framework}")