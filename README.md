# G1 Orin NX · T159-N8-P 实测

**2026 年 12 月 19 日**　·　[两张结果表和结论](summary.md)　·　[设备与复现参数](method.md)　·　[文件校验](SHA256SUMS)

全高清用相同输入、相同推理网格在 MAXN 下实测，处理速度由 0.852 提高至 **1.428 FPS**。使用新版默认自适应网格时达到 **1.736 FPS**。25W 降低模块平均功率，但本次三种算法设置的每帧总能耗均有增加。

![同输入六组主测和六组剖析](A_same_input/comparison.png)

- [阶段 A 的计时、能耗、滑窗和异常事件](A_same_input/details.md)　·　[分组 CSV](A_same_input/metrics.csv)　·　[六阶段 CSV](A_same_input/cuda_stages.csv)
- [旧版对比与能耗复算](A_same_input/matched_energy.md)　·　[15 分钟循环长测](A_same_input/stability.md)
- [机载自检记录节选](environment/checks.log)　·　[各网格 FP16 探针](A_same_input/fp16.log)
- [阶段 B 的实机前置条件](B_D555_new_calibration/README.md)

使用 12 月 17 日原装相机 field01，全部模型和地图计算均在 G1 上完成。D555 头部支架待完成，暂缓新标定、静止和行走验收。公开版只包含脱敏结果、必要日志和校验清单。原始图像、局部地图、轨迹和设备日志仅在内部保存。
