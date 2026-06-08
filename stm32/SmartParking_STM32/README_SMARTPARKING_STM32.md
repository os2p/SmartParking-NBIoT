# SmartParking STM32 显示终端说明

本工程用于毕业设计中的 NB-IoT 显示终端：

- STM32F103C8T6 作为主控
- BC28 通过 USART1 接收华为云 IoTDA 下行数据
- OLED 通过 I2C1 显示剩余车位、识别模式和最近车牌
- USART2 作为调试串口输出解析日志

## 1. 接线

| 模块 | STM32 引脚 | 说明 |
| --- | --- | --- |
| BC28 TXD | PA10 / USART1_RX | BC28 发，STM32 收 |
| BC28 RXD | PA9 / USART1_TX | STM32 发，BC28 收，当前代码暂未主动发 AT |
| BC28 GND | GND | 共地 |
| OLED SCL | PB6 / I2C1_SCL | I2C 时钟 |
| OLED SDA | PB7 / I2C1_SDA | I2C 数据 |
| OLED VCC | 3.3V | 常见 SSD1306 模块 |
| OLED GND | GND | 共地 |
| USB-TTL RX | PA2 / USART2_TX | 查看 STM32 调试输出 |
| USB-TTL TX | PA3 / USART2_RX | 预留 |

## 2. 串口参数

- USART1 / BC28：9600, 8N1
- USART2 / 调试：115200, 8N1

如果你的 BC28 实际波特率不是 9600，需要在 CubeMX 或 `Core/Src/usart.c` 中修改 `USART1.BaudRate`。

## 3. 中文车牌显示

当前 OLED 已加入常用新能源/蓝牌省份简称的 16x16 点阵，已支持：

```text
京 沪 粤 皖 苏 浙 湘 豫 赣 川 渝 闽 鲁 陕 鄂
```

如果云端下发车牌为：

```text
鄂A12345D
```

OLED 会显示为：

```text
鄂A12345D
```

如果后续要显示更多省份简称，需要继续在 `Core/Src/oled.c` 的 `hz_fonts` 中补充对应 UTF-8 编码和 16x16 点阵。

## 4. 当前支持的下行消息

### SHOW_MESSAGE

固定长度示例：

```text
+NNMI:26,81001F77656C636F6D650557656C636F6D65E9848241313233343544
```

解析为：

- 消息类型：`0x81`
- mid：`0x1F`
- message_type：`welcome`
- ttl：`5`
- line1：`Welcome`
- line2：`鄂A12345D`

OLED 显示：

```text
WELCOME
鄂A12345D
TTL:5s
```

### SYNC_PARKING_STATE

示例结构：

```text
82 00 mid total free occupied fee_hi fee_lo
last_event\0 recognition_mode\0 last_space\0 last_plate\0 bill_status\0 server_time\0
```

解析后会更新 OLED 首页：

```text
SMART PARKING
FREE:29 OCC:01
MODE:ENTRY
PLATE:鄂A12345D
```

## 5. 调试步骤

1. 用 STM32CubeIDE 打开本工程。
2. 编译并下载到 STM32F103C8T6。
3. OLED 上电后应显示：

```text
SMART PARKING
FREE:30 OCC:00
MODE:ENTRY
PLATE:--
```

4. 使用串口工具连接 USART2，波特率 115200，应看到：

```text
SmartParking STM32 start
```

5. BC28 收到华为云下行后，USART1 会收到 `+NNMI`，STM32 解析成功后 USART2 会输出类似：

```text
SHOW mid=31 Welcome 鄂A12345D
```

或：

```text
SYNC mid=1 free=29 occ=1 plate=鄂A12345D
```

## 6. 常见问题

- OLED 无显示：检查地址是否为 `0x3C`。若模块为 `0x3D`，修改 `Core/Src/oled.c` 中的 `OLED_ADDR`。
- 收不到 BC28 下行：确认 `AT+NNMI?` 为 `+NNMI:1`，并确认 BC28 正处于接收窗口。
- 中文字显示不完整：说明点阵需要微调或页面位置不足，优先检查车牌是否从行首开始显示。
- 云端命令 TIMEOUT：通常是设备未处于接收窗口，可先让 BC28 主动上报一次数据，再立即从 Web 端下发命令。
