# EIT 反问题重建算法目录

本文索引 Dimas、Alimisis、Uzunoglu 与 Sotiriadis 的 2024 年综述。下文的章节、表号及方括号内的文献编号均沿用综述原文。印刷页码为 47797–47829。[IEEE Access 综述](https://doi.org/10.1109/ACCESS.2024.3382939)

## 复现入口与数据模式

仓库以 **`lbfgsb_tv`** 为原有基线。它用 P1 有限元计算边界电压，由离散伴随求导，并在电导率上下界内用 L-BFGS-B 最小化电压失配与平滑各向同性 TV 正则项。它对应综述 §III-E 的 TV 方法族。下表的四个预设由同一个命令 `eit run lbfgsb_tv` 调用。[算法公式](ALGORITHM.md) · [实现](../src/eitbench/algorithms/lbfgsb_tv.py)

| 边界模型 | 时间差分目标 | 绝对数据目标 |
| --- | --- | --- |
| 完整电极模型 CEM | [差分配置](../configs/algorithms/lbfgsb_tv_cem.yaml) | [绝对配置](../configs/algorithms/lbfgsb_tv_cem_absolute.yaml) |
| 连续边界近似 | [差分配置](../configs/algorithms/lbfgsb_tv_continuum.yaml) | [绝对配置](../configs/algorithms/lbfgsb_tv_continuum_absolute.yaml) |

### 新增可运行实现

每一行都可用 `eit run <算法 ID> --case data/example.npz --config <配置路径> --out <新目录>` 运行。所有预设默认使用 CEM 和时间差分，同一配置可切换 `variant` 或 `mode`。[统一比较脚本](../examples/compare_reconstructions.py)

| 算法 ID | 仓库实现 | 综述对应章节 | 配置 |
| --- | --- | --- | --- |
| `backprojection` | 背景线性化灵敏度的归一化反投影，将保留通道残差乘转置雅可比并按灵敏度能量缩放 | §III-B 方法族 | [backprojection.yaml](../configs/algorithms/backprojection.yaml) |
| `tsvd` | 截断背景雅可比的奇异值，支持保留秩和相对奇异值阈值 | §III-C | [tsvd.yaml](../configs/algorithms/tsvd.yaml) |
| `tikhonov` | 解单步正则化法方程。`prior` 可选 `identity`、`noser` 或 `laplace`，后者惩罚离散 FEM 刚度算子作用后的电导率变化 | §III-D | [tikhonov.yaml](../configs/algorithms/tikhonov.yaml) |
| `gauss_newton` | 更新完整 FEM 正演和雅可比，求解自由变量上的正则化二次近似，用投影和非线性目标回溯选择更新 | §III-D | [gauss_newton.yaml](../configs/algorithms/gauss_newton.yaml) |
| `landweber` | 重线性化的投影残差梯度迭代，按局部曲率估计步长，并根据真实正演损失回溯 | §III-D | [landweber.yaml](../configs/algorithms/landweber.yaml) |
| `greit` | 用合成单目标电压和预设的圆形目标响应拟合 GREIT 风格的节点重建矩阵。`alpha` 控制白噪声 ridge，适用于本库的节点输出模型 | §III-G | [greit.yaml](../configs/algorithms/greit.yaml) |
| `mlp_direct` | 用带标签的合成扰动训练单隐藏层 tanh MLP，直接学习边界电压到节点电导率变化 | §VII-A | [mlp_direct.yaml](../configs/algorithms/mlp_direct.yaml) |
| `mlp_postprocess` | 先做 NOSER–Tikhonov，然后用合成配对训练残差 MLP，按非线性电压失配决定采用多少网络修正 | §VII-B | [mlp_postprocess.yaml](../configs/algorithms/mlp_postprocess.yaml) |
| `neural_prior` | 用坐标及固定随机傅里叶特征驱动浅层网络，拟合单一案例的非线性电压失配。通过离散伴随将梯度传回网络，并对节点场加平滑 TV | §VII-C，[65]、[234] 方法族 | [neural_prior.yaml](../configs/algorithms/neural_prior.yaml) |
| `dbar` | 由保留电极测量估计边界算子扰动，计算截断的 $t^{\mathrm{exp}}$ 散射变换并求解 D-bar 积分方程 | §III-H | [dbar.yaml](../configs/algorithms/dbar.yaml) |
| `deep_dbar` | 从合成电压生成 D-bar 图像，以合成电导率为监督标签训练残差 U-Net，再修正目标 D-bar 图像 | §VII-B，[58] 方法族 | [deep_dbar.yaml](../configs/algorithms/deep_dbar.yaml) |

经典方法共享显式离散雅可比。其矩阵行顺序与 `voltages_V[measurement_mask]` 一致，导数列对应节点电导率。新增求解器先将实际电导率表示为相对于已标定背景的参数，再以参考电压范数缩放残差与雅可比。每次构造雅可比计一次批量伴随调用。一次预算调用可含不同数量的右端项，跨方法比较同时记录耗时。[雅可比实现](../src/eitbench/operators/forward.py) · [经典算法实现](../src/eitbench/algorithms/classical.py)

两种 MLP 的训练输入由当前测量协议、均匀参考标定后的模型及固定随机种子生成，标签来自模拟夹杂的电导率。`max_iterations` 对这两个算法表示训练轮数。`training_samples` 控制模拟规模，模拟正演及后处理的候选电压检查都计入工作量。后处理记录 `correction_weight`，取零表示保留初始 Tikhonov 图像。设置 `check_data_consistency: false` 可单独评估完整网络修正。数据域变化可能影响监督方法在真实测量上的表现。[仿真训练](../src/eitbench/algorithms/simulation_training.py) · [学习方法实现](../src/eitbench/algorithms/learning.py)

GREIT 采用综述描述的响应矩阵拟合思路，具体使用节点网格和固定 ridge 参数。神经先验采用本库的坐标网络和离散伴随优化。[GREIT 原文](https://pubmed.ncbi.nlm.nih.gov/19491438/) · [浅层图像先验论文](https://arxiv.org/abs/2303.17735)

### D-bar 与 Deep D-bar

`dbar` 在零均值电极基底上，用互易对称最小二乘拟合保留通道的 Neumann-to-Dirichlet (ND) 扰动。均匀背景的连续边界模型提供基准 ND 矩阵，经谱稳定化获得 Dirichlet-to-Neumann 差矩阵。`boundary_map_rank` 记录可辨识的维数。差分模式使用实测目标减参考，绝对模式使用目标减标定背景的预测。方法采用有限电极近似及近边界均匀背景假设。截断半径与散射上限均可配置。[边界与散射实现](../src/eitbench/algorithms/dbar.py) · [差分 D-bar 原论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC6800026/)

`deep_dbar` 以同一采集协议模拟电压并生成对应 D-bar 图像，在 CPU 上现场训练两尺度残差 U-Net。训练仅使用模拟电导率标签，独立网格测试案例的真值用于评估。运行记录包含训练轮数和前后均方误差。安装 `.[deep]` 可启用 PyTorch 实现。[卷积后处理实现](../src/eitbench/algorithms/deep_dbar.py) · [Hamilton 与 Hauptmann 的 Deep D-bar](https://discovery.ucl.ac.uk/id/eprint/10048808/)

综述 §II-B–D 给出三种测量组织方式。**绝对 EIT（a-EIT）**拟合目标测量。**时间差分 EIT（td-EIT）**使用目标和参考帧之间的电压变化，既可在线性化灵敏度模型上重建，也可拟合两次非线性正演之差。**频率差分 EIT（fd-EIT）**利用不同激励频率下的测量变化，需要明确频率归一化及待估计的是电导率还是复导纳。KIT4 子集提供目标与均匀参考测量，可用于前两种任务。本库两种模式均先用参考测量标定背景，当前数据契约以实值电导率为主。[数据格式](DATA_FORMAT.md) · [KIT4 清单](../data/manifest.json)

## 经典重建

对应 §III-B–I（47803–47808 页），总览见综述表 1（47810 页）。下表列出综述方法及其计算依赖，项目实现见上方复现入口。

| 方法 | 重建步骤 | 复现时需要明确 | 综述出处 |
| --- | --- | --- | --- |
| 反投影（BP） | 将各组边界电压变化按灵敏区域和权重反投到成像域，再叠加 | 注流与测量顺序、敏感区域和归一化规则 | §III-B，[111]–[114] |
| 截断奇异值分解（TSVD） | 对背景雅可比矩阵做 SVD，在保留的奇异向量上求伪逆 | 背景线性化点、测量掩模及截断秩 | §III-C，[115]、[116] |
| 单步 Tikhonov（L2） | 一次求解带二次先验的线性化反问题 | 标准单位阵或 NOSER、Laplace、Gaussian 高通先验及其尺度 | §III-D，式 (25)–(29) |
| 迭代 Tikhonov（Gauss–Newton） | 随电导率更新正演和雅可比矩阵，求解正则化增量并控制步长 | 初值、阻尼、求解预算。综述同时讨论 Levenberg–Marquardt 型更新 | §III-D，式 (30)，[119]、[120] |
| Landweber 迭代 | 使用残差的转置灵敏度方向迭代更新，可加入二次先验 | 步长、正则权重和停止准则 | §III-D，式 (31)，[121]、[122]、[129] |
| Kalman 滤波重建 | 以电导率变化为状态，递推吸收连续帧的测量 | 动态模型、过程噪声和连续时间序列。综述同时讨论扩展 Kalman 滤波 | §III-D，[123]–[125] |
| 总变分（TV） | 惩罚电导率的空间梯度以保留边界。综述给出 PD-IPM、ADMM、Split Bregman 等求解器，也评述用于稀疏反演的 FISTA 和分数阶 TV 先验 | TV 定义、差分算子、平滑或近端算子及正则权重 | §III-E，式 (32)，[23]–[25]、[32]–[35]、[132]–[138] |
| 混合正则化（Hybrid / Elastic Net） | 组合 L1 和 L2 先验，或对绝对背景用平滑先验、对局部变化用 TV | 两类权重与感兴趣区域。固定雅可比与非线性差分要分别复现 | §III-F，式 (33)，[140]–[142] |
| GREIT | 用一组模拟目标响应及期望图像建立单步线性重建矩阵 | 仿真训练靶、输出像素网格、目标噪声系数和相同注流协议 | §III-G，[31]、[146]–[148] |
| D-bar | 从边界数据估计边界算子，求截断散射变换并解 D-bar 方程 | 电极测量到边界算子的转换、边界背景假设、激励基及散射截断。需检查当前案例能否支持选定变体 | §III-H，[26]–[29]、[150]、[152] |
| Calderón 法 | 用线性化逆散射关系直接估计电导率或复导纳分布 | 小扰动假设、边界算子和激励基，复值变体需要相应观测和输出 | §III-H，[154]–[159] |
| 子空间优化（SOM / BE-SOM） | 将感应对比电流分为可由数据确定的分量与待估补空间分量，迭代求电流与电导率对比 | BE-SOM 需要边界元积分算子、截断阶数和极化张量更新 | §III-I，式 (47)–(57)，[60]、[61]、[160]、[161]、[163] |

§III-A 讨论 inverse crime。做合成对比时应在独立的正演网格或离散设置上生成测量，再用公共反演网格重建。§III-J 的 L-curve、广义交叉验证（GCV）、噪声系数（NF）和 BestRes 用于选正则化参数。比较时应记录选参规则及所用数据。[综述 §III](https://doi.org/10.1109/ACCESS.2024.3382939)

## 形状重建

对应 §IV（47809–47813 页），总览见表 2（47814 页）。方法的主要输出包括异常区域、轮廓或分区电导率，公共输出需要记录掩模或轮廓的坐标约定。

| 方法 | 参数化或成像步骤 | 综述出处 |
| --- | --- | --- |
| 传统与参数化水平集（TLS / PLS） | 用水平集划分背景和异常区域。PLS 用径向基函数与阈值对区域进行低维参数化 | §IV-A，[37]、[39]、[167]–[171] |
| 可移动变形组件（MMC） | 组合具有位置、尺度、角度和厚度等参数的几何组件 | §IV-B，[172] |
| B 样条水平集 | 以二维 B 样条系数定义水平集，并估计相应异常区 | §IV-C，[174] |
| 形状布尔运算 | 以水平集最大值／最小值构造原始形状的并集／交集，并优化控制点与分区电导率 | §IV-D，[173] |
| 傅里叶边界表示 | 用有限阶傅里叶系数定义闭合曲线，借助有符号距离表示异常区域 | §IV-E，[38] |
| 因子分解法 | 利用边界算子和测试函数构造异常区指示量，通常需要背景信息 | §IV-F，[175]–[179] |
| 单调性重建 | 以边界响应对电导率的单调关系识别异常支持域。综述包含线性化与非线性变体 | §IV-G，[180]–[183] |
| 基于梯度的形状优化 | 对几何参数和分区电导率构造失配目标，用伴随梯度更新。二相示例需给出初始位置等信息 | §IV-H，[184]、[185] |
| 其他边界估计 | 线性采样、enclosure 法、跟踪多相流边界的扩展 Kalman 滤波，以及基于边界元的几何约束边界重建（CGBR） | §IV-H 末，[186]–[191] |

## 群体搜索与稀疏贝叶斯

| 方法 | 重建步骤与数据要求 | 综述出处 |
| --- | --- | --- |
| 遗传算法（GA） | 按电压拟合度选择、交叉、变异候选电导率。需记录编码、随机种子和正演预算 | §V-A，[40] |
| 粒子群优化（PSO） | 按个体与群体最优位置更新候选解。需记录粒子数、随机种子和正演预算 | §V-B，[42]、[47]、[192] |
| 结构感知稀疏贝叶斯学习（SA-SBL） | 以簇内相关的块稀疏先验恢复电导率变化，通过 EM 学习超参数。可扩展到邻簇耦合或以 AMP 近似后验更新 | §VI，[43]、[44]、[193]、[194] |
| 多向量与结构化 SBL | AMP + MMV 可利用时序相关，多任务 SA-SBL 利用频率帧，MoM + SA-SBL 使用积分方程系统矩阵，WBO-BSBL 使用加权块先验和界优化。另有加权 Laplace 层级先验及多帧约束 MF-BSBL | §VI，[45]、[46]、[195]–[198] |
| 相关贝叶斯方法 | 综述同时提及基于统计形状先验的 MAP，以及在电容层析 ECT 中使用的 ROI 收缩式自适应 BSBL | §VI，[199]、[200] |

综述提供了两套外部复现实例。图 3 的胸廓差分对比包含 TSVD、Tikhonov、TV、GREIT 与混合正则化。图 8 对比 EM 型 SA-SBL 与 WBO-BSBL。[图 3 相关 MATLAB 代码](https://github.com/chdim100/Thoracic-EIT-Imaging-Algorithms) · [图 8 相关代码](https://github.com/chdim100/Weighted-Sparse-Bayesian-Learning-for-Electrical-Impedance-Tomography)

## 学习型重建

| 综述分类 | 方法 | 复现时需要明确 | 综述出处 |
| --- | --- | --- | --- |
| 直接由测量学习 | Adaline、前馈／迭代 ANN、RBF ANN、PSO 训练 ANN、直接输入电压特征图的 CNN | 电压排列、测量协议、配对标签。以 FC 层形成图像或以张量重排电压属于不同输入处理 | §VII-A，[48]–[56]；§VII-B，[209]、[210] |
| 初始图像后处理 | 线性重建 + RBF ANN、Deep D-bar、Beltrami-Net、FC-U-Net、主导电流学习（DC-DLS）、VD-Net、V²A-Net | 先复现基础图像生成流程，再用对应训练数据或权重细化图像。主导电流方法依赖 BE-SOM 相关计算 | §VII-B，[58]–[60]、[206]、[211]–[213] |
| 物理或模型驱动 | 感应电流学习（ICLM）、Landweber 迭代重建网络（LIRN）、正则化引导深度成像（RGDI）、FISTA-Net、ADMM 组稀疏网络、MMV-ADMM-Net | 固定相应的正演、雅可比或电流表征、展开层数和权重。多频版本需要配套频率样本 | §VII-C，[61]、[215]–[219] |
| 结构与多模态学习 | 多相电导率形状 CNN、MSFCF-Net、SADB-Net、图卷积 Newton 法（GCNM）、GResNet、掩模引导的多频图网络 | 显式记录网格邻接、结构掩模来源和训练域。MSFCF-Net 使用阻抗及光学信息，SADB-Net 由 EIT 测量推断结构掩模 | §I，[62]；§VII-C，[63]、[64]、[220]、[225]、[230] |
| 单病例网络先验 | Deep Image Prior（DIP），以及叠加 TV 的浅层网络先验 | 使用单病例的物理数据失配拟合随机初始化网络，记录随机初始化、网格映射、优化和停止规则 | §VII-C，式 (116)–(117)，[65]、[66]、[234] |

## 如何接入现有基准

| 比较任务 | 可共用的入口 | 接入所需工作 |
| --- | --- | --- |
| 线性差分基准（BP、TSVD、Tikhonov / NOSER） | KIT4 目标与参考电压、测量掩模、背景标定和 CEM 正演 | 在预定背景上构造灵敏度或反投影矩阵，统一绝对导电率与变化量之间的转换，并对齐节点或单元参数化 |
| 非线性有先验基准（Gauss–Newton、TV 各求解器、混合正则化） | 同一初值、CEM 和电压拟合评估，现有 `lbfgsb_tv` 提供参照 | 固定数据项、空间先验及计数口径，再比较优化方法。差分和绝对反演分开汇报 |
| 解析与形状方法 | 可复用用例标识、物理单位、度量及产物接口 | D-bar 等需要边界算子构造。形状比较需要定量轮廓标签、坐标约定和清楚的输出类型 |
| 动态、多频及学习方法 | 可复用案例与结果的组织方式 | 增加时序／频率或训练和评估数据。受监督方法记录数据划分与权重，DIP 记录单例优化预算 |

在 KIT4 上对齐掩模、设定和预算后，可比较同一定义的电压残差、耗时及正演／伴随工作量。电导率 RMSE、区域 Dice 等指标需要有定量真值的合成或标注数据。KIT4 案例所附照片用于目视对照。[配置与评估入口](../README.zh-CN.md) · [验证记录](VALIDATION.md)
