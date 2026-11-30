_base_ = './BRVE_CRVD_final_spatial_csa_test.py'
model = dict(generator=dict(spatial_context=True, use_csa=True, camera_condition=True, camera_bank=True))
# 仅适用于减黑后除以 3855、无额外数字放大的 CRVD 输入；表中第二列是方差。
# 原始 DN 系数来源：cao-cong/RViDeNet 的 synthesize_noise.py。
test_cfg = dict(camera_by_iso={
    str(iso): [a / 3855, b / (3855 ** 2)]
    for iso, a, b in [(1600, 3.513262, 11.917691), (3200, 6.955588, 38.117816),
                      (6400, 13.486051, 130.818508), (12800, 26.585953, 484.539790),
                      (25600, 52.032536, 1819.818657)]})
