_base_ = './BRVE_LLRVD_mixed_camera.py'

# C 组仅改变训练时提供的信息精度。
train_cfg = dict(mix_global_condition=True)
exp_name = 'BRVE_LLRVD_global_condition'
work_dir = './work_dirs/brve_llrvd_global_condition'
