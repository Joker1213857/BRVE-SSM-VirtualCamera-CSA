_base_ = './BRVE_LLRVD_spatial_ssm.py'

# 独立的完整预训练；保留旧实验配置、权重和目录。
exp_name = 'BRVE_LLRVD_mixed_camera'
model = dict(generator=dict(use_csa=True, camera_bank=True, camera_condition=True, freeze_backbone=False))
train_cfg = dict(fix_iter=-1, use_virtual_noise=True, bounded_camera=True)
load_from = None
resume_from = None
work_dir = './work_dirs/brve_llrvd_calibrated_mixed_v4'
