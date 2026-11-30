# BRVE：标定资料与混合训练 v4

## 四机与六机消融

原 v4 配置为四机对照。六机配置在原顺序末尾增加 Google Pixel 和 Motorola Nexus 6，各自有一组虚拟 CSA；真实 RAW 仍走原来的真实相机分支。新增记录来自 [SIDD 官方 DNG 噪声参数表](https://abdokamel.github.io/sidd/files/noise_level_functions.csv)，原 CSV SHA-256 为 `e48a235ae008bf6076402633df0dd1dc1fa3b6afce1ee0558a05ed358593d6b9`。在原 ISO 800–25600 筛选范围内按机型和 ISO 去重，同档各条记录的六列相同；Pixel 取 800、1600、3200、6400、10000，Nexus 6 取 800、1600、3200。beta1 对应 a，beta2 对应 b；保留原表数值。它们是 DNG 提供的线性 RAW 噪声模型，训练近似仍依赖 RAW 归一化。六机实验按机型等概率抽样。

相同训练入口和种子下，A 用 `BRVE_LLRVD_mixed_camera.py`，B 用 `BRVE_LLRVD_sidd.py`，C 用 `BRVE_LLRVD_global_condition.py`，D 用 `BRVE_LLRVD_sidd_global.py`。全局条件混训只改变告知网络的参数精度。B/D 的 CRVD 推理配置还须指定 `model.generator.include_sidd=True` 以严格加载六机权重。两种推理条件均使用真实相机分支。

**训练入口**：`configs/BRVE_LLRVD_mixed_camera.py`；每步真实 LLRVD RAW 和合成 RAW 各占一半损失。只从训练划分取 GT。合成时按机型等概率抽取，一段 RAW 共用一条离散记录；同机型内 ISO ≥12800 的每条记录权重为普通档的 1/4。保留真实分支用于盲推理，不从测试 GT 估参。CRVD 的公开标定值只在指定的目标数据配置中使用。

**训练用数据**：[camera_iso.csv](../mmedit/models/backbones/camera_iso.csv)。记录来自 [darktable 4.8.1 固定版本的 noiseprofiles.json](https://github.com/darktable-org/darktable/blob/fb0eb997e62c6dd52966cd35911c74afa150e209/data/noiseprofiles.json)，原文件 SHA-256 为 `88ee24253c2f30323f0061d19ada7d3340cc8eac30cf2dc3b7aed97e2a75cec5`。来源署名见上游每个机型的 comment；[标定脚本](https://github.com/darktable-org/darktable/blob/fb0eb997e62c6dd52966cd35911c74afa150e209/tools/noise/darktable-gen-noiseprofile) 按通道在 RAW 线性处理的亮度坐标上拟合 方差=a×亮度+b。这里保留原始 RGB 系数；是公布的逐机型、逐 ISO 拟合值，不是逐像素测量、裸传感器 DN 或完整拍摄录像。

| 项目内分支顺序 | 机型 | 当前收录条数 |
|---|---|---:|
| 0 | Canon EOS 5D Mark IV | 16 |
| 1 | Canon EOS 700D | 6 |
| 2 | Canon EOS 70D | 13 |
| 3 | Nikon D850 | 11 |

筛选规则：上述机型、ISO 800–25600、六个系数都为有限正数。没有补档、插值或跨机拼接；同一 ISO 不意味着同一噪声。训练近似：把线性 RGB 的方差模型映射至已归一化、未做额外白平衡的 R/G1/G2/B（绿色系数共用）。列顺序为 a_R,a_G,a_B,b_R,b_G,b_B；b 是方差，不是标准差。仅有整机一对标定值时，CSA 接受 [a,b] 并在三色广播。数字乘以 g 后需用有效系数 (g*a,g²*b)；库中合成不另加数字增益。过强档位降低概率，不截改系数。文件不含跨帧相关、固定图样、行条纹或 G1/G2 差异的标定；合成读噪独立，真实视频分支保留这些实际现象。不要将这些样本表述为该机型实拍视频。

**ELD 对照资料（不进入训练）**：[ELD_fit_audit.csv](ELD_fit_audit.csv) 记录 [作者 release](https://github.com/Vandermode/ELD/tree/53d5408dec3a33e5ca304bb49682d7b6b6dc79c2/camera_params/release) 各文件哈希、K 范围与各 profile 的高斯读噪拟合参数。按 [作者算法](https://github.com/Vandermode/ELD/blob/53d5408dec3a33e5ca304bb49682d7b6b6dc79c2/noise.py)，对数读噪尺度的中心值为 slope*log(K)+bias。没有把拟合曲线采样点冒充逐 ISO 实测；也没有采用作者的附加数字增益采样。Sony A7S2 等目标相关资料未进入训练表。

**核验**：项目根目录运行 `python tools/check_bounded_camera.py`；带 CUDA/Mamba 的训练环境可加 `--model` 验证真实 BRVE 的反传和分块推理。新版摄像机分支顺序及条件维度不同，必须用新版配置和独立工作目录，不可续接以前的 camera-bank 权重。
