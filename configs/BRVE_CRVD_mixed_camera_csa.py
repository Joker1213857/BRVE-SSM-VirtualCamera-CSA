_base_ = './BRVE_CRVD_bounded_camera.py'

# 只适配真实分支的三个 CSA，从混合预训练 checkpoint 完整加载。
exp_name = 'BRVE_CRVD_mixed_camera_csa'
model = dict(generator=dict(camera_bank=True, freeze_backbone=True))
load_from = './work_dirs/brve_llrvd_calibrated_mixed_v4/iter_100000.pth'
strict_load = True
resume_from = None
train_cfg = dict(fix_iter=-1, use_virtual_noise=False,
                 camera_by_iso={{_base_.test_cfg.camera_by_iso}})
root = 'datasets/CRVD/packed_two_scene'
train_pipeline = [
    dict(type='LLRVDTrainPipeline', crop_size=(128, 128), input_normalized=True),
    dict(type='Collect', keys=['lq','gt'], meta_keys=['lq_path','gt_path','key'])]
data = dict(train=dict(lq_folder=root+'/ratio_noisy_all', gt_folder=root+'/ratio_gt',
                       pipeline=train_pipeline, ann_file=root+'/train.txt',
                       num_input_frames=3, memorize=False),
            val=dict(lq_folder=root+'/ratio_noisy_all', gt_folder=root+'/ratio_gt',
                     pipeline={{_base_.test_pipeline}}, ann_file=root+'/val.txt', memorize=False))
total_iters = 1000
lr_config = dict(periods=[1000])
checkpoint_config = dict(interval=250)
evaluation = dict(interval=250)
work_dir = './work_dirs/brve_crvd_calibrated_mixed_csa_v4'
