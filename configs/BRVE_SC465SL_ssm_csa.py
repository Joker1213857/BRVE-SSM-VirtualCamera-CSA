# Static paired RAW pilot. Calibrate the camera before creating these arrays.
_base_ = './BRVE_LLRVD_ssm_csa.py'
exp_name = 'BRVE_SC465SL_csa_freeze'
model = dict(generator=dict(use_csa=True, freeze_backbone=True))
train_cfg = dict(fix_iter=-1, use_virtual_noise=False)
test_cfg = dict(test_format='raw', gt_format='raw', used_isp='SC465SL_unconfigured')
train_pipeline = [
    dict(type='LLRVDTrainPipeline', crop_size=(128, 128), input_normalized=True),
    dict(type='Collect', keys=['lq', 'gt'], meta_keys=['lq_path', 'gt_path', 'key'])]
test_pipeline = [
    dict(type='LLRVDTestPipeline', input_normalized=True),
    dict(type='Collect', keys=['lq', 'gt'], meta_keys=['lq_path', 'gt_path', 'key'])]
# Evaluate complete validation sequences, not the old 10-frame central crop.
val_pipeline = test_pipeline
data = dict(
    train=dict(lq_folder='datasets/SC465SL/ratio_noisy_all',
               gt_folder='datasets/SC465SL/ratio_gt',
               ann_file='data_list/SC465SL_train.txt', pipeline=train_pipeline,
               num_input_frames=10, memorize=False),
    val=dict(lq_folder='datasets/SC465SL/ratio_noisy_all',
             gt_folder='datasets/SC465SL/ratio_gt',
             ann_file='data_list/SC465SL_val.txt', pipeline=val_pipeline, memorize=False),
    test=dict(lq_folder='datasets/SC465SL/ratio_noisy_all',
              gt_folder='datasets/SC465SL/ratio_gt',
              ann_file='data_list/SC465SL_test.txt', pipeline=test_pipeline, memorize=False))
optimizers = dict(generator=dict(lr=1e-4))
# Initial pilot budget; use the same budget/source for the full-training control.
total_iters = 10000
lr_config = dict(periods=[10000])
checkpoint_config = dict(interval=1000)
evaluation = dict(interval=1000, save_image=False)
strict_load = True
load_from = './work_dirs/brve_ssm_csa_full_llrvd/iter_20000.pth'
resume_from = None
work_dir = './work_dirs/BRVE_SC465SL_csa_freeze'
