_base_ = './BRVE_SC465SL_ssm_csa.py'
exp_name = 'BRVE_SC465SL_csa_full'
model = dict(generator=dict(freeze_backbone=False))
work_dir = './work_dirs/BRVE_SC465SL_csa_full'
