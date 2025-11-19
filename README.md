# ROS2 Humble 多機器人探索系統

基於 ROS2 Humble 的多機器人自主探索系統，整合 SLAM、RRT 路徑規劃和地圖融合技術。

## 專案概述

本專案實現了一個完整的多機器人協同探索系統，適用於未知環境的自主探索任務。系統結合了以下核心技術：

- **SLAM (Simultaneous Localization and Mapping)**: 使用 GMapping 進行即時定位與地圖建構
- **RRT (Rapidly-exploring Random Tree)**: 基於 RRT 演算法的全域路徑規劃
- **多機器人協調**: 貪婪演算法進行目標分配，避免重複探索
- **地圖融合**: 整合多台機器人的地圖資訊為全域地圖
- **路徑追蹤**: PID 控制器和人工勢場法 (APF) 實現平滑路徑追蹤

## 主要功能

- ✓ 多機器人同步探索未知環境
- ✓ 使用者可自訂探索邊界（透過 RViz 點選 4 個點）
- ✓ 自動偵測和過濾探索前緣 (frontier)
- ✓ 智慧型目標分配，避免機器人衝突
- ✓ 即時地圖融合與機器人位置追蹤
- ✓ 安全檢查機制（牆壁距離、障礙物穿透檢測）
- ✓ 完整的 RViz 視覺化支援
- ✓ 卡住機器人自動偵測與重新分配

## 系統需求

### 環境
- Ubuntu 22.04 (Jammy Jellyfish)
- ROS2 Humble Hawksbill

### 依賴套件

#### ROS2 套件
```bash
sudo apt install ros-humble-desktop
sudo apt install ros-humble-navigation2
sudo apt install ros-humble-nav2-bringup
sudo apt install ros-humble-tf2-tools
sudo apt install ros-humble-tf-transformations
```

#### Python 依賴
```bash
pip3 install numpy scipy opencv-python scikit-learn
pip3 install tensorflow  # 選用，用於神經網路模組
```

#### 其他工具
```bash
sudo apt install python3-colcon-common-extensions
sudo apt install git
```

## 安裝步驟

### 1. 建立工作空間並複製專案

```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
git clone <repository_url> ros2_humble_gmapping_multi_rrt
```

### 2. 安裝依賴套件

```bash
cd ~/ros2_ws
rosdep install --from-paths src --ignore-src -r -y
```

### 3. 編譯專案

```bash
cd ~/ros2_ws
colcon build --symlink-install
source install/setup.bash
```

## 使用說明

### 快速開始

#### 步驟 1: 啟動地圖融合節點

```bash
ros2 launch merge_map two_robot_merge_launch.py
# 或使用
ros2 launch merge_map merge_map_launch.py
```

**RViz 設定**: 新增以下視覺化項目
- `MarkerArray` → `/robot_markers`（顯示機器人位置）

---

#### 步驟 2: 定義探索邊界

```bash
ros2 launch rrt_exploration_ros2 boundary.launch.py
```

在 RViz 中點選 **4 個點** 來定義探索區域的邊界。

**RViz 設定**: 新增以下視覺化項目
- `MarkerArray` → `/boundary_circles`（顯示點選的 4 個點）
- `Marker` → `/boundary_line`（顯示邊界線）

---

#### 步驟 3: 啟動全域 RRT 偵測器

```bash
ros2 launch rrt_exploration_ros2 global_detector.launch.py
```

**RViz 設定**: 新增以下視覺化項目
- `MarkerArray` → `/visualization_marker_array`（顯示 RRT 搜尋樹和偵測到的前緣點）

---

#### 步驟 4: 啟動 SLAM (每台機器人)

```bash
# 機器人 1
ros2 launch slam_gmapping slam_gmapping.launch.py namespace:=robot1

# 機器人 2
ros2 launch slam_gmapping slam_gmapping.launch.py namespace:=robot2
```

---

#### 步驟 5: 啟動路徑追蹤控制器

```bash
ros2 launch path_follow path_follow_launch.py
```

此 launch 檔會自動啟動兩台機器人的路徑追蹤節點。

---

#### 步驟 6: 啟動前緣過濾與分配器

```bash
# 前緣過濾器
ros2 launch rrt_exploration_ros2 filter.launch.py

# 目標分配器
ros2 run rrt_exploration_ros2 assigner
```

## 專案結構

```
ros2_humble_gmapping_multi_rrt/
├── m-explore-ros2/               # 多機器人探索框架
│   ├── explore/                  # 基於前緣的探索演算法
│   └── map_merge/                # 地圖融合（無需已知姿態）
├── merge_map/                    # 自訂地圖融合包裝器
├── multi_robot_exploration/      # 多機器人控制與協調
├── openslam_gmapping/            # OpenSlam GMapping 函式庫
├── path_follow/                  # 路徑追蹤控制器
├── rrt_exploration_ros2/         # RRT 探索系統
├── slam_gmapping/                # SLAM GMapping 包裝器
└── turn.py                       # 模型轉換工具
```

### 核心套件說明

#### 1. **rrt_exploration_ros2**
基於 RRT 演算法的多機器人自主探索系統。

**主要節點**:
- `boundary_node.py`: 使用者透過 RViz 點選 4 個點定義探索邊界
- `global_detector_node.py`: 使用 RRT 演算法進行全域前緣偵測
- `filter_node.py`: 過濾前緣點，進行安全檢查和聚類
- `assigner.py`: 使用貪婪演算法和 A* 進行目標分配
- `local_detector_node.py`: 區域前緣偵測

**參數設定** (`config/params.yaml`):
- `eta`: RRT 步長（預設: 0.5）
- `map_topic`: 地圖主題（預設: `/merge_map`）
- `info_radius`: 資訊半徑

#### 2. **merge_map**
自訂地圖融合系統，整合多台機器人的佔據柵格地圖。

**主要節點**:
- `merge_map.py`: 主要地圖融合節點
  - 訂閱多台機器人的地圖
  - 追蹤機器人位置並發布標記
  - 發布融合地圖至 `/merge_map`

#### 3. **path_follow**
PID 控制器實現路徑追蹤功能。

**功能**:
- PID 控制器進行路徑追蹤
- 人工勢場法 (APF) 避障
- 雷射掃描整合
- RViz 視覺化

#### 4. **multi_robot_exploration**
多機器人協調和路徑規劃。

**演算法**:
- A* 最佳路徑搜尋
- B-spline 路徑平滑化
- 里程計和佔據柵格處理

#### 5. **slam_gmapping**
雷射掃描式 SLAM 實現。

**功能**:
- 從雷射掃描建立 2D 佔據柵格地圖
- 支援命名空間多機器人
- 即時地圖更新

## ROS2 主題與訊息

### 重要主題

| 主題名稱 | 訊息類型 | 說明 |
|---------|---------|------|
| `/merge_map` | `OccupancyGrid` | 融合後的全域地圖 |
| `/clicked_point` | `PointStamped` | 使用者點選的邊界點 |
| `/exploration_boundary` | `PolygonStamped` | 探索邊界多邊形 |
| `/boundary_circles` | `MarkerArray` | 邊界點視覺化 |
| `/detected_points` | `PointStamped` | RRT 偵測到的前緣點 |
| `/found` | `MarkerArray` | 過濾後的前緣標記 |
| `/robot_markers` | `MarkerArray` | 機器人位置標記 |
| `/robot1/cmd_vel` | `Twist` | 機器人 1 速度命令 |
| `/robot2/cmd_vel` | `Twist` | 機器人 2 速度命令 |
| `/robot1/path` | `Float32MultiArray` | 機器人 1 規劃路徑 |
| `/robot2/path` | `Float32MultiArray` | 機器人 2 規劃路徑 |
| `/visualization_marker_array` | `MarkerArray` | RRT 樹狀結構視覺化 |

## 系統工作流程

```
1. 在每台機器人上啟動 SLAM
   ↓
2. 在 RViz 中定義探索邊界（點選 4 個點）
   ↓
3. 全域 RRT 偵測器尋找前緣點
   ↓
4. 過濾節點移除不安全/重複的前緣
   ↓
5. 貪婪分配器為每台機器人選擇目標
   ↓
6. 路徑規劃器產生 A* 路徑
   ↓
7. 路徑追蹤器以 PID 控制執行路徑
   ↓
8. 融合所有機器人的地圖
   ↓
9. 重複執行直到探索完成
```

## 參數設定

### RRT 探索參數 (`rrt_exploration_ros2/config/params.yaml`)

```yaml
global_detector:
  ros__parameters:
    eta: 0.5              # RRT 步長
    map_topic: "/merge_map"
    info_radius: 1.0
```

### 地圖融合參數

可在 `merge_map/merge_map.py` 中調整:
- 機器人軌跡記錄參數
- 標記視覺化設定
- 地圖融合頻率

### 路徑追蹤 PID 參數

在 `path_follow/path_follow.py` 中設定:
- PID 增益值（Kp, Ki, Kd）
- 速度限制
- APF 參數（引力、斥力係數）

## 疑難排解

### 常見問題

#### 1. TF 變換錯誤
**問題**: `Transform from [frame1] to [frame2] failed`

**解決方案**:
```bash
# 檢查 TF 樹
ros2 run tf2_tools view_frames
# 確認所有機器人的 TF 發布正常
```

#### 2. 地圖未融合
**問題**: 看不到融合的地圖

**解決方案**:
- 確認 `merge_map` 節點正常運行
- 檢查機器人的地圖主題是否正確
- 確認 RViz 已訂閱 `/merge_map` 主題

#### 3. 機器人不移動
**問題**: 機器人收到路徑但不移動

**解決方案**:
- 檢查 `cmd_vel` 主題是否有發布
- 確認路徑追蹤節點正常運行
- 檢查速度命令的命名空間是否正確

#### 4. 邊界未顯示
**問題**: 點選 4 個點後看不到邊界

**解決方案**:
- 確認已在 RViz 新增 `/boundary_circles` 和 `/boundary_line`
- 檢查 `boundary_node` 是否正常運行
- 使用 `ros2 topic echo /exploration_boundary` 檢查邊界資料

## 進階功能

### 神經網路支援

專案包含基於 TensorFlow/Keras 的多頭注意力機制模組 (`multi_robot_network.py`)，可用於學習式的目標分配策略（目前為實驗性功能）。

### 自訂探索策略

可以修改 `assigner.py` 來實現不同的目標分配策略：
- 最近優先 (目前實作)
- 資訊增益最大化
- 能耗最佳化
- 基於學習的策略

## 效能建議

1. **參數調整**: 根據環境大小調整 `eta` 參數，較大環境使用較大步長
2. **安全檢查**: 在複雜環境中啟用嚴格的安全檢查模式
3. **地圖更新頻率**: 根據 CPU 負載調整地圖融合頻率
4. **前緣聚類**: 使用 Mean-Shift 聚類減少冗餘前緣點

## 測試環境

本系統已在以下環境中測試：
- Gazebo 模擬器配合 TurtleBot3 機器人
- 多種室內環境（辦公室、倉庫、迷宮）
- 2-4 台機器人同步探索

## 參考文獻與致謝

本專案整合並改進了以下開源專案：

- **OpenSlam GMapping**: 原始 GMapping SLAM 演算法
- **m-explore-ros2**: 多機器人探索框架
- **RRT Exploration**: RRT 探索演算法實現

## 授權

請參考各個子專案的授權條款。

## 貢獻

歡迎提出問題和改進建議！

## 聯絡資訊

如有問題或建議，請開啟 Issue 進行討論。

---

**最後更新**: 2025-11
**ROS2 版本**: Humble Hawksbill
**測試平台**: Ubuntu 22.04
