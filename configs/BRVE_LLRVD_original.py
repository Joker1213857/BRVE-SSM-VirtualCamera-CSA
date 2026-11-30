_base_ = './BRVE_LLRVD.py'
exp_name = 'BRVE_LLRVD_original_eval'
model = dict(generator=dict(type='BNNVDOriginal'))
train_cfg = dict(fix_iter=-1, use_virtual_noise=False)
test_cfg = dict(test_format='raw', temporal_window=10, temporal_overlap=5)
work_dir = './work_dirs/BRVE_LLRVD_original_eval'
