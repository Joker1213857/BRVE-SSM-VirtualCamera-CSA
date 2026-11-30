_base_ = './BRVE_LLRVD_mixed_camera.py'

# B 组仅扩充相机库；原四个分支的编号与 v4 一致。
model = dict(generator=dict(include_sidd=True))
exp_name = 'BRVE_LLRVD_sidd'
work_dir = './work_dirs/brve_llrvd_sidd'
