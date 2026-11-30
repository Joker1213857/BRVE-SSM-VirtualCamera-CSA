_base_ = './BRVE_LLRVD_ssm.py'
exp_name = 'BRVE_LLRVD_ssm_csa_eval'
model = dict(generator=dict(use_csa=True))
work_dir = './work_dirs/BRVE_LLRVD_ssm_csa_eval'
