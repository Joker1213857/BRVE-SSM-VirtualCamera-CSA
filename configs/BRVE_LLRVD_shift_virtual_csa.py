_base_ = './BRVE_LLRVD_sidd_global.py'

# 与完整模型只差 stage1，与仅虚拟相机组共用六机库及真实/合成损失。
model = dict(generator=dict(use_shift_encoder=True, spatial_context=False))
exp_name = 'BRVE_LLRVD_shift_virtual_csa'
work_dir = './work_dirs/brve_llrvd_shift_virtual_csa'
