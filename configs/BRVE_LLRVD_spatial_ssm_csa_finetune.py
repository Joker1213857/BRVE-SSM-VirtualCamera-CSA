_base_ = './BRVE_LLRVD_spatial_ssm.py'

# 从已选的空间 SSM 权重初始化，共享主干冻结，训练三个新加入的 CSA。
exp_name = 'BRVE_LLRVD_spatial_ssm_csa_finetune'
model = dict(generator=dict(use_csa=True, freeze_backbone=True))
load_from = 'work_dirs/brve_spatial_ssm_100k_nq5EQplG/iter_100000.pth'
resume_from = None
strict_load = False  # 底座尚无三个 CSA 的参数。

# 只用 LLRVD 训练和选权重，保留 CRVD 作为跨域评估。
total_iters = 10000
optimizers = dict(generator=dict(lr=1e-4))
lr_config = dict(periods=[10000])
checkpoint_config = dict(interval=1000)
evaluation = dict(interval=1000)
work_dir = './work_dirs/brve_spatial_ssm_csa_finetune'
