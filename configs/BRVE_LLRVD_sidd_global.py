_base_ = './BRVE_LLRVD_sidd.py'

# D 组同时启用六台相机与全局条件混训。
train_cfg = dict(mix_global_condition=True)
exp_name = 'BRVE_LLRVD_sidd_global'
work_dir = './work_dirs/brve_llrvd_sidd_global'
