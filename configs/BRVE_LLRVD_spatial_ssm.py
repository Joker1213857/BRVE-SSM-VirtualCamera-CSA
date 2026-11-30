_base_ = './BRVE_LLRVD_ssm.py'

# 仅改变 stage1 的空间邻域，沿用旧 SSM 的 LLRVD 协议并从头训练。
exp_name = 'BRVE_LLRVD_spatial_ssm'
model = dict(generator=dict(spatial_context=True))
work_dir = './work_dirs/brve_spatial_ssm_llrvd'
load_from = None
resume_from = None
