# Multi-Robot Exploration System using Gmapping and RRT

A ROS2 Humble-based multi-robot exploration system that combines GMapping SLAM, RRT (Rapidly-exploring Random Tree) path planning, and intelligent task assignment for autonomous multi-robot exploration in unknown environments.

## Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
  - [1. Launch Multi-Robot Simulation](#1-launch-multi-robot-simulation)
  - [2. Launch Map Merging Node](#2-launch-map-merging-node)
  - [3. Launch Robot Following Node](#3-launch-robot-following-node)
  - [4. Launch Path Planning Node](#4-launch-path-planning-node)
  - [5. Launch Filter Node](#5-launch-filter-node)
  - [6. Setup Global RRT Boundary](#6-setup-global-rrt-boundary)
  - [7. Launch Global RRT Detector](#7-launch-global-rrt-detector)
  - [8. Launch Local RRT Detector](#8-launch-local-rrt-detector)
  - [9. Launch Task Assigner](#9-launch-task-assigner)
- [RViz Configuration](#rviz-configuration)
- [Troubleshooting](#troubleshooting)
- [System Architecture](#system-architecture)
- [Contributing](#contributing)
- [License](#license)

## Overview

This project implements a comprehensive multi-robot exploration system that enables multiple TurtleBot3 robots to autonomously explore and map unknown environments. The system uses:

- **GMapping SLAM**: For individual robot mapping
- **Map Merging**: To combine maps from multiple robots
- **Global RRT**: For frontier detection and exploration planning
- **Local RRT**: For robot-specific frontier detection
- **Artificial Potential Field (APF)**: For path following and obstacle avoidance
- **Intelligent Task Assignment**: Greedy or Deep Reinforcement Learning (DRL) based frontier assignment

## Features

- ✅ Multi-robot simulation with TurtleBot3 in Gazebo
- ✅ Real-time map merging from multiple robots
- ✅ Global and local RRT-based frontier detection
- ✅ Artificial Potential Field (APF) path following
- ✅ Collision avoidance and dynamic obstacle handling
- ✅ MeanShift clustering for frontier filtering
- ✅ Two task assignment strategies: Greedy and DRL-based
- ✅ Comprehensive RViz visualization

## Prerequisites

- **Operating System**: Ubuntu 22.04
- **ROS Version**: ROS2 Humble
- **Python**: Python 3.10+
- **Gazebo**: Gazebo 11
- **Hardware**: GPU recommended for DRL assigner (optional)

## Installation

### 1. Install System Dependencies

```bash
# Install pip3
sudo apt install python3-pip

# Install Navigation2 packages
sudo apt install ros-humble-nav2-msgs
sudo apt install ros-humble-navigation2
sudo apt install ros-humble-nav2-bringup

# Install Gazebo (Humble uses Gazebo 11)
sudo apt install gazebo11 ros-humble-gazebo-ros-pkgs ros-humble-gazebo-plugins

# Install TurtleBot3 simulator
sudo apt install ros-humble-turtlebot3-simulations

# Install Nav2 spawner and BT navigator
sudo apt install ros-humble-nav2-gazebo-spawner
sudo apt install ros-humble-nav2-bt-navigator

# Install TF transformation packages
sudo apt install ros-humble-tf-transformations
```

### 2. Install Python Dependencies

```bash
# Install Python libraries
pip3 install transforms3d
pip3 install scikit-learn
pip3 install "numpy<2.0" --force-reinstall

# Install TensorFlow and compatible dependencies (for DRL assigner)
pip3 install tensorflow==2.13.0
pip3 install opencv-python==4.8.1.78 --force-reinstall
pip3 install scipy==1.11.4 --force-reinstall
pip3 install scikit-learn==1.3.2 --force-reinstall
pip3 install matplotlib==3.7.5 --force-reinstall
```

### 3. Create Workspace and Build

```bash
# Create workspace
mkdir -p ~/rrt_ws/src
cd ~/rrt_ws/src

# Clone repository
git clone https://github.com/Morris73198/ros2_humble_gmapping_multi_rrt

# Build workspace
cd ~/rrt_ws
colcon build

# Source workspace
source ./install/setup.bash
```

### 4. (Optional) DRL Assigner Setup

If you want to use the Deep Reinforcement Learning-based task assigner:

```bash
# Clone RL environment
git clone https://github.com/Morris73198/robot_rl
cd robot_rl

# Create Conda environment
conda create -p ./env3.6 python=3.6
source activate ./env3.6

# Install dependencies
pip install -e .
pip install tensorflow-gpu==2.6.0
pip install keras==2.6.0
conda install cudnn=8.9.2.26
conda install cudatoolkit==11.8
pip install opencv-python==4.6.0.66
pip install pandas
pip install tqdm
```

**Note**: Place trained model files in `/src/rrt_exploration_ros2/rrt_exploration_ros2/saved_models/` directory. Model files are not included in the repository due to size constraints.

## Usage

### 1. Launch Multi-Robot Simulation

Launch the multi-robot Gazebo simulation environment:

```bash
ros2 launch merge_map two_robot_merge_launch.py
```

**Expected Output**: Gazebo window with multiple TurtleBot3 robots in the environment

### 2. Launch Map Merging Node

Start the map merging node to combine maps from multiple robots:

```bash
ros2 launch merge_map merge_map_launch.py
```

**RViz Configuration** (Optional):
- Add `MarkerArray` → Topic: `/robot_markers` (displays robot positions as red/green dots)

### 3. Launch Robot Following Node

Start the path following node with APF-based control:

```bash
ros2 launch path_follow path_follow_launch.py
```

**RViz Configuration** (Optional):
- Add `MarkerArray` → Topic: `/robot1/segment_markers` (displays path segments - blue dots)
- Add `MarkerArray` → Topic: `/robot2/segment_markers`
- Add `Marker` → Topic: `/robot1/current_goal_marker` (displays current goal - red sphere)
- Add `Marker` → Topic: `/robot2/current_goal_marker`
- Add `Marker` → Topic: `/robot1/apf_forces` (displays force vectors - green arrows)
- Add `Marker` → Topic: `/robot2/apf_forces`

### 4. Launch Path Planning Node

Start the path planning node:

```bash
ros2 run multi_robot_exploration path_planner
```

**RViz Configuration** (Optional):
- Add `Path` → Topic: `/robot1/viz_path` (displays planned path - green line)
- Add `Path` → Topic: `/robot2/viz_path`

### 5. Launch Filter Node

Start the frontier filtering node using MeanShift clustering:

```bash
ros2 launch rrt_exploration_ros2 filter.launch.py
```

**RViz Configuration** (Optional):
- Add `MarkerArray` → Topic: `/cluster_centers` (displays clustered frontiers - purple circles)
- Add `MarkerArray` → Topic: `/filtered_points` (displays filtered clusters - yellow squares)

### 6. Setup Global RRT Boundary

Launch boundary setup to define exploration area:

```bash
ros2 launch rrt_exploration_ros2 boundary.launch.py
```

**Action Required**: Use the "Publish Point" tool in RViz to click 4 points defining the exploration boundary.

**RViz Configuration**:
- Add `MarkerArray` → Topic: `/boundary_circles` (displays selected boundary points - red circles)
- Add `Marker` → Topic: `/boundary_line` (displays boundary polygon)

### 7. Launch Global RRT Detector

Launch global RRT frontier detection:

```bash
ros2 launch rrt_exploration_ros2 global_detector.launch.py
```

**Action Required**: Use "Publish Point" in RViz to select the Global RRT starting point.

**RViz Configuration**:
- Add `MarkerArray` → Topic: `/visualization_marker_array` (displays Global RRT tree in blue and detected frontiers as orange dots)

### 8. Launch Local RRT Detector

Start local RRT detector for each robot:

```bash
ros2 launch rrt_exploration_ros2 local_detector.launch.py
```

**RViz Configuration**:
- Add `Marker` → Topics: `/tb3_0/local_rrt_markers`, `/tb3_1/local_rrt_markers`, `/tb3_2/local_rrt_markers`
- Add `MarkerArray` → Topics: `/tb3_0/frontier_markers`, `/tb3_1/frontier_markers`, `/tb3_2/frontier_markers`

**Alternative**: Use grid-based detection instead:

```bash
ros2 launch rrt_exploration_ros2 grid_detect.launch.py
```

### 9. Launch Task Assigner

Choose one of the following assignment strategies:

#### Option A: Greedy Assigner (Default)

```bash
ros2 run rrt_exploration_ros2 assigner
```

#### Option B: DRL-based Assigner

**Terminal 1** (ROS2):
```bash
ros2 run rrt_exploration_ros2 test_assigner
```

**Terminal 2** (Conda environment):
```bash
source activate ./env3.6  # or path to your conda environment
python rl_socket_server.py
```

**RViz Configuration** (for both):
- Add `MarkerArray` → Topic: `/assigned_targets_viz` (displays assigned targets - large red/green spheres)

## RViz Configuration

For complete visualization, configure RViz with the following topics:

| Display Type | Topic | Description | Color |
|-------------|-------|-------------|-------|
| MarkerArray | `/robot_markers` | Robot positions | Red/Green dots |
| MarkerArray | `/boundary_circles` | Boundary points | Red circles |
| Marker | `/boundary_line` | Exploration boundary | Line |
| MarkerArray | `/visualization_marker_array` | Global RRT tree + frontiers | Blue tree, orange dots |
| Marker | `/tb3_X/local_rrt_markers` | Local RRT trees | - |
| MarkerArray | `/tb3_X/frontier_markers` | Detected frontiers | - |
| MarkerArray | `/cluster_centers` | Clustered frontiers | Purple circles |
| MarkerArray | `/filtered_points` | Filtered clusters | Yellow squares |
| MarkerArray | `/assigned_targets_viz` | Assigned goals | Large red/green spheres |
| MarkerArray | `/robotX/segment_markers` | Path segments | Blue dots |
| Marker | `/robotX/current_goal_marker` | Current goal | Red sphere |
| Marker | `/robotX/apf_forces` | APF force vectors | Green arrows |
| Path | `/robotX/viz_path` | Planned path | Green line |

## Troubleshooting

### Issue: Simulation fails to launch

```bash
# Source ROS2 Humble
source /opt/ros/humble/setup.bash

# Set TurtleBot3 model
export TURTLEBOT3_MODEL=waffle

# Remove and reinstall TurtleBot3 simulations (if necessary)
sudo rm -rf /opt/ros/humble/share/turtlebot3_simulations
sudo git clone https://github.com/ROBOTIS-GIT/turtlebot3_simulations /opt/ros/humble/share/turtlebot3_simulations

# Update Gazebo model path
export GAZEBO_MODEL_PATH=$GAZEBO_MODEL_PATH:/opt/ros/humble/share/turtlebot3_simulations/turtlebot3_gazebo/models
```

### Issue: NumPy compatibility errors

```bash
pip3 install "numpy<2.0" --force-reinstall
```

### Issue: TensorFlow errors

```bash
pip3 install tensorflow==2.13.0 --force-reinstall
pip3 install opencv-python==4.8.1.78 --force-reinstall
pip3 install scipy==1.11.4 --force-reinstall
```

## System Architecture

```
┌─────────────────────────────────────────────────────────┐
│              Gazebo Multi-Robot Simulation              │
└────────────────────┬────────────────────────────────────┘
                     │
        ┌────────────┴────────────┐
        ▼                         ▼
   ┌─────────┐             ┌─────────┐
   │ Robot 1 │             │ Robot 2 │
   │ GMapping│             │ GMapping│
   └────┬────┘             └────┬────┘
        │                       │
        └───────────┬───────────┘
                    ▼
          ┌──────────────────┐
          │   Map Merging    │
          └────────┬─────────┘
                   │
        ┌──────────┴──────────┐
        ▼                     ▼
┌──────────────┐      ┌──────────────┐
│  Global RRT  │      │  Local RRT   │
│   Detector   │      │  Detector    │
└──────┬───────┘      └──────┬───────┘
       │                     │
       └──────────┬──────────┘
                  ▼
         ┌─────────────────┐
         │ Frontier Filter │
         │   (MeanShift)   │
         └────────┬────────┘
                  ▼
         ┌─────────────────┐
         │ Task Assigner   │
         │ (Greedy or DRL) │
         └────────┬────────┘
                  ▼
         ┌─────────────────┐
         │  Path Planner   │
         └────────┬────────┘
                  ▼
         ┌─────────────────┐
         │  Path Follower  │
         │     (APF)       │
         └─────────────────┘
```

## Key Components

- **merge_map**: Multi-robot map merging and alignment
- **rrt_exploration_ros2**: RRT-based frontier detection (global and local)
- **path_follow**: APF-based path following with collision avoidance
- **multi_robot_exploration**: Path planning and coordination
- **slam_gmapping**: GMapping SLAM for ROS2 Humble
- **openslam_gmapping**: Core GMapping library

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is provided as-is for research and educational purposes.

## Acknowledgments

- TurtleBot3 simulation packages
- ROS2 Navigation2 stack
- GMapping SLAM algorithm
- RRT exploration algorithm

## Contact

For questions and support, please open an issue on the GitHub repository.

---

**Note**: This is a research project. For production use, additional testing and validation are recommended.
