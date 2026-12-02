#!/usr/bin/env bash
# 复制为 mapping.local.sh，按现场话题、坐标系和标定填写。
# 工作站资产可通过外部环境变量指定。例如：
# export FAST_PERCEPTION_ROOT=/absolute/path/to/workstation-assets
# export FAST_PERCEPTION_REFINEMENT_ASSETS=/absolute/path/to/refinement-assets
# export FAST_PERCEPTION_ROLLING_LIB=/absolute/path/to/libfast_perception_rolling.so

# 示例话题，以工作站收到的驱动消息为准。
COLOR_TOPIC=/camera/camera/color/image_raw
DEPTH_TOPIC=/camera/camera/aligned_depth_to_color/image_raw
INFO_TOPIC=/camera/camera/color/camera_info
ODOM_TOPIC=/Odometry_loc

OPTICAL_FRAME=camera_color_optical_frame
ODOM_PARENT=camera_init
ODOM_CHILD=body
# 4×4 JSON，相机彩色光学坐标到里程计子坐标，平移单位为米。
CALIBRATION=/absolute/path/to/calibration.json

DEPTH_SCALE=0.001
# 图像已在上游去畸变且 CameraInfo.d 非零时，核对 R/P 后改为 1。
RECTIFIED_INPUT=0
# 全部相机发布端提供 RELIABLE 时可改为 1。
RGBD_RELIABLE_INPUT=0

# 相机周围立方体地图的边长（米），2–5，按 0.05 米递增。
PUBLISH_SIDE_M=3

# 按现场 ROS 环境填写。可在启动前从终端载入各站点的 DDS 配置。
# export ROS_DOMAIN_ID=0
# export ROS_LOCALHOST_ONLY=0
# export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
