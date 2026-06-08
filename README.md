# SmartParking-NBIoT

基于 NB-IoT 的智能停车管理系统。项目包含车牌检测识别、Web 停车后台、SQLite 数据库、华为云 IoTDA 通信、BC28 NB-IoT 模块通信以及 STM32 OLED 显示终端，用于完成车辆入场、出场、车位状态维护、停车计费、云端状态同步和现场显示反馈。

> 本仓库只保留核心代码和工程文件。数据集、训练权重、数据库、运行输出、论文文档和真实云端密钥不建议提交到 GitHub。

## 功能概述

- 车牌检测：使用 YOLO 对蓝牌和新能源绿牌进行定位与类别判断。
- 车牌识别：使用 CRNN + CTC 解码识别完整车牌字符序列。
- 实时摄像头：支持连接电脑摄像头进行实时车牌识别与框选显示。
- 识别稳定化：支持车牌长度校验、多帧投票、业务冷却，减少识别跳动导致的重复入场或错误出场。
- Web 后台：支持总览、入场/出场模式切换、车位维护、停车记录、用户绑定、余额充值和扣费。
- 数据库：使用 SQLite 保存车位、用户、车辆、停车记录、交易流水、识别事件和系统配置。
- 云端通信：通过华为云 IoTDA 应用侧接口下发停车状态和 OLED 显示命令。
- NB-IoT 终端：BC28 接收云端下行数据，STM32 解析 `+NNMI` 载荷并驱动 OLED 显示。
- 属性回报：STM32 可通过 BC28 发送属性上报码流，刷新华为云物模型设备影子。

## 系统架构

```text
摄像头
  ↓
YOLO 车牌定位与蓝绿牌分类
  ↓
CRNN 车牌字符识别
  ↓
多帧投票与业务防抖
  ↓
FastAPI Web 后台
  ↓
SQLite 数据库
  ↓
华为云 IoTDA 应用侧 API
  ↓
图形化编解码插件
  ↓
BC28 NB-IoT 模块
  ↓
STM32F103C8T6
  ↓
OLED 现场显示
```

## 技术栈

- Python 3.11+
- FastAPI
- SQLite
- OpenCV
- PyTorch
- Ultralytics YOLO
- CRNN + CTC
- Huawei Cloud IoTDA SDK / HTTPS API
- JavaScript 图形化编解码插件
- STM32F103C8T6
- BC28 NB-IoT 模块
- SSD1306 OLED
- STM32CubeMX / Keil MDK

## 目录结构

```text
.
├── web_app.py                         # Web 后台、视频流、停车业务和云端同步入口
├── realtime_lpr.py                    # 独立摄像头实时车牌识别脚本
├── train_yolo.py                      # YOLO 车牌检测训练脚本
├── train_crnn.py                      # CRNN 车牌识别训练脚本
├── evaluate_lpr.py                    # 识别效果评估脚本
├── prepare_yolo_dataset.py            # YOLO 数据集准备脚本
├── annotate_real_images.py            # 图像辅助标注脚本
├── huawei_iotda_client.py             # 华为云 IoTDA 命令下发与属性上报接口
├── huawei_iotda_codec.js              # 华为云编解码插件代码
├── lpr/                               # 车牌识别相关模块
├── web/                               # 前端页面与静态资源
├── stm32/SmartParking_STM32/          # STM32CubeMX / Keil 工程
├── requirements.txt                   # Python 依赖
├── .env.example                       # 环境变量示例
└── .gitignore                         # Git 忽略规则
```

## 环境准备

建议使用虚拟环境：

```powershell
cd C:\Users\你的用户名\Desktop\SmartParking
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

如果使用 GPU 推理或训练，请根据 CUDA 版本安装匹配的 PyTorch。

## 模型文件

本仓库默认不提交模型权重。请自行训练或下载后按需放置：

```text
runs/detect/runs/yolo/ccpd_plate/weights/best.pt
runs/crnn/ccpd_crnn/best.pt
```

也可以在运行脚本时通过参数指定权重路径。

## 运行 Web 后台

启动 FastAPI 服务：

```powershell
python -m uvicorn web_app:app --host 127.0.0.1 --port 8000
```

浏览器访问：

```text
http://127.0.0.1:8000/
```

如果 8000 端口被占用，可以换端口：

```powershell
python -m uvicorn web_app:app --host 127.0.0.1 --port 8001
```

## 独立实时识别

不启动 Web 后台时，也可以直接运行摄像头识别：

```powershell
python realtime_lpr.py `
  --yolo runs/detect/runs/yolo/ccpd_plate/weights/best.pt `
  --crnn runs/crnn/ccpd_crnn/best.pt `
  --camera 0 `
  --province-prior 鄂
```

常用参数：

- `--camera`：摄像头编号。
- `--conf`：YOLO 检测置信度阈值。
- `--vote-window`：多帧投票窗口大小。
- `--vote-min`：稳定识别所需最小票数。
- `--province-prior`：省份先验，例如武汉场景可设置为 `鄂`。
- `--backend-url`：识别结果回传 Web 后台地址。
- `--backend-action`：入场或出场，取值 `entry` / `exit`。

## 训练 YOLO 检测模型

准备好 YOLO 数据集后运行：

```powershell
python train_yolo.py `
  --data runs/datasets/ccpd_yolo/ccpd_plate.yaml `
  --model yolov8n.pt `
  --epochs 80 `
  --imgsz 640 `
  --batch 16
```

输出权重一般位于：

```text
runs/yolo/ccpd_plate/weights/best.pt
```

## 训练 CRNN 识别模型

示例命令：

```powershell
python train_crnn.py `
  --blue-dir CCPD2019/ccpd_base `
  --green-dir CCPD2020/ccpd_green `
  --out runs/crnn/ccpd_crnn `
  --epochs 30 `
  --batch 128 `
  --augment `
  --glare-augment
```

输出权重：

```text
runs/crnn/ccpd_crnn/best.pt
```

## 华为云 IoTDA 配置

复制环境变量示例文件：

```powershell
copy .env.example .env
```

根据自己的华为云项目填写：

```text
CLOUD_SDK_AK=
CLOUD_SDK_SK=
HUAWEI_PROJECT_ID=
HUAWEI_IOTDA_ENDPOINT=
HUAWEI_DEVICE_ID=
HUAWEI_DEVICE_SECRET=
```

其中：

- `CLOUD_SDK_AK` / `CLOUD_SDK_SK`：华为云应用侧访问密钥。
- `HUAWEI_PROJECT_ID`：华为云项目 ID。
- `HUAWEI_IOTDA_ENDPOINT`：IoTDA 应用接入地址。
- `HUAWEI_DEVICE_ID`：需要下发命令的设备 ID。
- `HUAWEI_DEVICE_SECRET`：设备侧属性上报接口需要时使用。

PowerShell 临时设置示例：

```powershell
$env:CLOUD_SDK_AK="your-ak"
$env:CLOUD_SDK_SK="your-sk"
$env:HUAWEI_PROJECT_ID="your-project-id"
$env:HUAWEI_IOTDA_ENDPOINT="https://your-iotda-app-endpoint"
$env:HUAWEI_DEVICE_ID="your-device-id"
```

不要把真实 `.env`、AK、SK、设备密钥提交到 GitHub。

## 云端编解码插件

`huawei_iotda_codec.js` 用于华为云 IoTDA 图形化编解码插件，主要完成：

- Web 侧 JSON 命令到二进制下行载荷的编码。
- BC28 / STM32 属性上报码流到物模型属性的解码。
- `SYNC_PARKING_STATE` 停车状态同步命令。
- `SHOW_MESSAGE` OLED 显示命令。

典型数据链路：

```text
Web 后台 HTTPS JSON
→ 华为云 IoTDA
→ 编解码插件
→ NB-IoT 二进制载荷
→ BC28 +NNMI
→ STM32 串口解析
→ OLED 显示
→ AT+NMGS 属性上报
→ 设备影子更新
```

## STM32 下位机工程

工程目录：

```text
stm32/SmartParking_STM32/
```

主要功能：

- USART1 连接 BC28，接收 `+NNMI:length,hexpayload` 下行通知。
- USART2 用于 USB-TTL 调试输出。
- I2C1 连接 SSD1306 OLED。
- 解析 `SYNC_PARKING_STATE` 与 `SHOW_MESSAGE` 两类下行命令。
- 显示剩余车位、车牌号、欢迎光临、一路顺风等信息。
- 通过 `AT+NMGS` 组织属性上报码流，刷新华为云设备影子。
- 周期查询 `AT+CSQ` 并维护 NB-IoT 通信心跳。

硬件连接示例：

```text
STM32 PA9  -> BC28 RX
STM32 PA10 -> BC28 TX
STM32 PA2  -> USB-TTL RX
STM32 PA3  -> USB-TTL TX
STM32 PB6  -> OLED SCL
STM32 PB7  -> OLED SDA
GND 共地
```

## 注意事项

- GitHub 仓库中不要提交 CCPD 数据集、真实停车场图像、数据库文件和云端密钥。
- `.gitignore` 已默认忽略数据集、模型权重、数据库、运行目录、论文文档和 Keil 编译产物。
- 如果需要公开展示模型效果，建议将权重放到 GitHub Release 或网盘，并在 README 中提供下载说明。
- Web 端停车业务以本地 SQLite 数据库为准，华为云设备影子主要用于云端状态同步和调试展示。
- NB-IoT 设备可能受到接收窗口、低功耗模式和网络状态影响，实际部署时建议保留心跳上报和命令重发机制。

## 许可证

本项目用于毕业设计与学习研究。若需要公开发布或二次使用，请根据所使用的数据集、模型权重、第三方库和云平台服务条款自行补充许可证说明。
