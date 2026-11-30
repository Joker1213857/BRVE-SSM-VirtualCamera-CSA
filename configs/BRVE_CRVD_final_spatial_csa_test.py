_base_ = './BRVE_LLRVD_spatial_ssm_csa_finetune.py'

# tools/test.py 从命令行加载选定权重；复用此前 CRVD 的 RAW 测试协议。
root = 'datasets/CRVD/packed_two_scene'
test_cfg = dict(test_format='raw', gt_format='raw', tile=128, tile_overlap=16,
                temporal_window=10, temporal_overlap=5)
test_pipeline = [
    dict(type='LLRVDTestPipeline', input_normalized=True),
    dict(type='Collect', keys=['lq', 'gt'],
         meta_keys=['lq_path', 'gt_path', 'key']),
]
data = dict(test=dict(lq_folder=root + '/ratio_noisy_all',
                      gt_folder=root + '/ratio_gt', ann_file=root + '/test.txt',
                      pipeline=test_pipeline, memorize=False, test_mode=True))
