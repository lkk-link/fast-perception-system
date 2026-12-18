你在队友电脑上执行，通过SSH连接G1 Orin NX 16GB；所有结果下载回这台电脑，并上传 lkk-link/fast-perception-system 的新结果分支。只测试T159-N5，不做N6，不改PanopticNDT官方评分脚本。先读 ORIN_HANDOFF.md。自动完成已有权限内操作；机器人运动由现场人员遥控。

前置硬门禁：
1. 拉取分支 orin-nx-t159n5-fp16，核对我提供的完整commit hash，git checkout --detach该hash，记录 git rev-parse HEAD 与 git status。仓库中的交付源码和配置不得混用旧安装版；必要安装修改另记补丁与新hash，不能冒充原提交。
2. 核实uname -m=aarch64、torch CUDA capability=(8,7)、JetPack与CUDA兼容、模型哈希、native库为ARM64/sm_87。优先用12月17日已用环境，只重编必要适配器。绝不安装README桌面x86轮子，不搬5090 .so。
3. 首帧必须看到 IRSAFormer 真实核心Linear的 IRSA_FP16_LINEAR … torch.float16 日志；确认8个探针覆盖encoder早/中/末层与decoder，每个新分辨率均通过。保留硬异常断言，任何FP32/TF32回退即停，不允许关闭fp16选项绕过。

阶段A：同输入离线基准，目录 A_same_input/{MAXN,25W}/{dense_480,N5,profile,steady}。
先读取仓库 orin-nx-bench-20261217 分支中的 ec4ccba 原始记录，找到12月17日同一实走数据包、帧清单、原始功耗及时间窗、预热数。逐文件SHA256核对，固定帧顺序、帧数、预热、4cm地图、发布边长和滑窗策略。缺原数据就停止A并明确缺项，不拿新D555数据代替。0.852FPS/15.29J只是待核对的历史参照；核实15.29是净能耗还是总能耗及对应功耗模式，口径不一致不得直接算净改善。
现场用 nvpmodel -q --verbose 核实MAXN与25W实际模式ID，禁止猜ID；记录时钟、风扇、温度与供电。每个模式相同稳定起始温度，先记录空闲基线60秒，再跑：
```
export FAST_PERCEPTION_ROOT=<现场资产绝对路径>
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=<该资产目录>/env-unified/bin/python
INPUT=<12月17日同一份input_received>
# RUN须是FAST_PERCEPTION_ROOT/runs下的新目录；WARMUP/COUNT取历史帧清单
$PY -B deploy/g1/app/bench_onboard_orin.py --input-dir "$INPUT" --run "$RUN" --warmup "$WARMUP" --frames "$COUNT" --rolling-main-map --resolution-policy dense_480
# 第二组用新的RUN，最后参数改为 --resolution-policy map_certified
```
两组都保留真FP16、辅助头5→1、向量化开关；对照表明确：dense_480与历史的变化是“FP16+裁剪等组合”，没有额外消融时不得声称是FP16单因素收益。若历史无滑窗，额外匹配历史配置，滑窗结果单列，不能混作严格同配置。
每次运行独立采集 tegrastats --interval 81，保留原始输出并附主机单调时钟时间戳；用实际采样间隔积分，不将81ms当精确采样周期。读取实际板级总输入功率字段，不能重复累加已包含的分电源轨。同步保存测量起止时间、实际处理帧数。总J/frame=积分总功率/N；净J/frame=(积分总功率-相同模式空闲均值×测量时长)/N，两个都报，基线另列，负值或缺失数据标无效不强行截断。预热和模型加载不计入稳态能耗窗口；若无法精确对齐，不能把整进程能耗当稳态净能耗。
另用同输入同配置加 --cuda-events 各跑一次，汇总frames.jsonl六阶段CUDA事件的均值/P95，与整帧wall耗时分开。主表报处理FPS、均值/P95ms、净/总J/frame、整机统一内存采样峰值、进程RSS、torch峰值与4cm滑窗blocks/capacity/实例表；CUDA显存不等于统一内存，81ms采样峰值不等于瞬时峰值。
时间允许做至少15分钟连续长轨迹滑窗稳态，不能反复重置地图冒充长稳；记录OOM、Swap基线/增量、RAM趋势、温度、频率与降频证据。若缺连续数据，写明验证范围。

阶段B：D555新相机+新标定，独立目录 B_D555_new_calibration，绝不混入A。
先读现场最新标定文件和驱动配置，记录D555序列号、固件/SDK、实际RGB/对齐深度/CameraInfo/FAST-LIO话题、帧名、分辨率、深度单位、时间源、外参方向和单位，并保存文件SHA256。禁止沿用旧D435i内外参或示例话题。内参动态读取匹配的camera_info；外参转换为T_body_camera嵌套4×4 JSON，确认FAST-LIO body和MID360之间变换链。
实走前连续60秒自检：原始RGB/对齐深度/CameraInfo尺寸一致、非零且单调时间戳、三者差值分布；严格组帧须源时间戳一致，否则停止解决同步，不伪造时间戳。记录深度有效率、P5/P50/P95米值，选墙面实测距离核对尺度。用新内参反投影，用T_map_body*T_body_camera叠加多帧与FAST-LIO点云；保存静态墙面叠加图/PLY、轨迹及平面残差，检查光学轴方向、尺度、无明显重影/错位。阈值结合现场标定验收标准记录，不仅凭“看起来正常”。没有通过就不实走，并给出具体失败项。
通过后由人员遥控实走，同时rosbag2录原始RGB、对齐深度、camera_info、FAST-LIO里程计/点云与TF，并在线建图。按ORIN_HANDOFF配置显式话题、标定、DEPTH_SCALE、ROLLING_MAIN_MAP=1。使用run_workstation.sh，保留KEEP_INPUT_FRAMES=1；保持传感器运行直到正常导出。同步81ms tegrastats，保存三维地图、属性NPZ、轨迹、日志、丢帧和接收/处理/发布计数。报告订阅端端到端出图FPS、时延口径、功耗和统一内存，标注“D555 新相机 + 新标定”。时延跨机时必须有时钟同步证据。

交付：summary.md两张简表。A：模式/版本/输入hash/帧数/FPS/均值/P95/净J/总J/峰值统一内存/4cm滑窗/相对ec4ccba变化；B：相机标定hash/自检结果/端到端FPS与时延/功耗/内存/丢帧/地图轨迹路径。缺项写未测，不编数字。附六阶段表、设备环境、命令、源码commit、完整原始日志和SHA256SUMS。
所有结果先下载队友电脑校验，再推送 results/orin-nx-t159n5-<日期> 新分支，避免覆盖源码分支。小文件直接Git；大rosbag/地图用GitHub Release资产或现有LFS，记录下载地址与哈希，不向普通Git硬塞超限文件，不上传凭据。最后回报结果分支、commit、队友电脑绝对目录及未通过门禁。恢复测试前功耗模式（若现场不要求保留）。
