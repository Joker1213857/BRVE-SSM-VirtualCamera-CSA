_base_ = './BRVE_LLRVD.py'
exp_name = 'BRVE_LLRVD_ssm_eval'
model = dict(generator=dict(type='BNNVD', use_csa=False, freeze_backbone=False))
train_cfg = dict(fix_iter=-1, use_virtual_noise=False)
test_cfg = dict(test_format='raw', temporal_window=10, temporal_overlap=5)
work_dir = './work_dirs/BRVE_LLRVD_ssm_eval'
