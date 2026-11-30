_base_ = './BRVE_LLRVD_sidd.py'

# 原版 ShiftEncoder 配六机合成 RAW；关闭全部适配器与参数提示。
model = dict(generator=dict(use_shift_encoder=True, spatial_context=False, use_csa=False,
                            camera_bank=False, camera_condition=False))
exp_name = 'BRVE_LLRVD_shift_virtual'
work_dir = './work_dirs/brve_llrvd_shift_virtual'
