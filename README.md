# Xiaozu-L on ESP32-S3

把 [xiaozu-xiangqi](https://github.com/jamesliuai/xiaozu-xiangqi)（小卒，无搜索中国象棋 transformer）的 **L 档**
（2.79M 参数）用纯 int8 推理跑在 ESP32-S3 N16R8 上，通过 USB Serial/JTAG 提供 UCI 接口。

## 各阶段验收结果

| 阶段 | 内容 | 结果 |
|---|---|---|
| 0 | 素材：`weights/xiaozu-l.bin`（XQZ1, 2.9MB, 79 tensors） | ✅ |
| 1 | 规则层 C 化（rules/encode） | 321/321 局面全对；perft(1..4)=44/1920/79666/3290240 ✅ |
| 2 | PC float 推理引擎（`c/infer.c`） | **321/321 = 100%** bestmove 与官方 JS 一致 ✅ |
| 3 | int8 整数引擎（`c/infer_i8.c`） | 优化前 319/321 = 99.38%；SIMD 优化后 **318/321 = 99.07%**（3 个差异均在 fp32 下分差 <0.06 的平手局） |
| 4 | ESP-IDF 固件 + 片上 UCI | 板子（COM4）3 个验证局面 bestmove 与 PC 一致；优化后 **2.82 s/步**（起始 13.1s） ✅ |

## int8 量化方案（最终配置）

- 权重：XQZ1 原生 int8 + per-row float scale，**不复制**，`esp_partition_mmap` 直接从 flash `weights` 分区读
- 线性层输入（RMSNorm 输出 / attention 输出）：每行动态对称量化 int8；`int8×int8 → int32`
- Q/K：每行量化 int16（maxabs/32767）；QK^T `int16×int16 → int64`
- SwiGLU 激活：**32 元素一组**动态量化 int8（整行量化会被离群值压扁，是最大误差源）；
  ff2 每组 int32 累加后乘组 scale
- 保持 float：RMSNorm、softmax、SwiGLU、policy 双线性头、value 头

## 目录

```
xiaozu-s3/
  c/                   PC 端 C 实现（规则 + 编码 + float/int8 引擎 + 测试）
    rules.c encode.c infer.c infer_i8.c
    test_rules.c test_perft.c test_best.c test_infer.c test_i8.c
  weights/xiaozu-l.bin L 档权重
  tests/               黄金向量（rules_vectors / best_vectors / infer_vectors）与结果
  esp/                 ESP-IDF 工程（xiaozu_s3）
    main/main.c        UCI over USB-Serial-JTAG
    partitions.csv     nvs | phy_init | factory(2M) | weights(0x210000, 3M)
    sdkconfig.defaults N16R8: 16MB flash, octal 8MB PSRAM, 240MHz, 单核
    flash_xiaozu.py    烧 bootloader+分区表+app+权重
    test_uci.py / test_fen.py  串口测试脚本（需 IDF python 的 pyserial）
```

## 构建 / 烧录 / 测试

```bash
# 1) PC 端（便携 gcc 在 tools/w64devkit）
export PATH="$PWD/tools/w64devkit/bin:$PATH"
gcc -O2 -I c c/test_i8.c c/infer_i8.c c/encode.c c/rules.c -lm -o c/test_i8.exe
./c/test_i8.exe weights/xiaozu-l.bin tests/best_vectors.txt 0

# 2) 固件
python idf_nomod.py --proj C:/Users/boe/Documents/esp32-s3/xiaozu-s3/esp build
python idf_nomod.py --proj C:/Users/boe/Documents/esp32-s3/xiaozu-s3/esp size

# 3) 烧录（板子原生 USB 口，COM4）
IDFPY=/c/Users/boe/.espressif/python_env/idf5.5_py3.11_env/Scripts/python.exe
$IDFPY esp/flash_xiaozu.py --port COM4
# 只改了 app 时：
$IDFPY C:/Users/boe/esp/v5.5.1/esp-idf/components/esptool_py/esptool/esptool.py \
    --chip esp32s3 --port COM4 --baud 921600 write_flash 0x10000 esp/build/xiaozu_s3.bin

# 4) 串口测 UCI（约 13s 返回）
$IDFPY esp/test_uci.py COM4          # startpos -> bestmove b2e2
$IDFPY esp/test_fen.py "<FEN>"       # 任意局面
```

## 板上 UCI 命令

`uci` / `isready` / `position startpos|fen ... [moves ...]` / `go` / `d`（打印当前 FEN）/ `prof`（开关分段计时）/ `quit`

`go` 输出：`info time <ms> wdl <3 值>` + `bestmove <uci>`。

## 性能（ESP32-S3 240MHz，单核）

**2.82 s/步**（13.1s → 4.98s → 3.55s → 2.82s）。当前分段（ms）：
embed 9 / qkv 396 / attn 805 / proj 153 / ff1 627 / swiglu 119 / ff2组量化 58 / ff2线性 540 / final 112

优化路线：
1. **手写 S3 PIE SIMD 内核**（`esp/main/xz_dot_s8_s3.S`）：
   - int8 点积 `ee.vmulas.s8.accx.ld.ip`（16 MAC/指令），权重/激活 16 字节对齐 + 16B 尾部 padding
   - int16 点积 `ee.vmulas.s16.accx.ld.ip` 给 QK^T（读满 40-bit accx：accx_0 低 32 + accx_1 符号扩展）
2. **SwiGLU 的 expf → LUT**（步长 1/256 + 线性插值，[-12,12]）：swiglu 452→119ms
3. **softmax expf → LUT**（[-16,0]，1/256 插值）：attn 1583→805ms
4. **ff2 组 scale 改 int16 定点**（相对行最大 scale，int64 合并）：去掉每组的软浮点乘加
5. **ff2 token 分块（IB=12）**：aq 46KB 超 cache 导致每次换输出行重新流式读 PSRAM；分块后 ff2 线性 1373→540ms
6. lin_i8 循环改 o 外 i 内 + 4 路展开（早期 18.9→13.1s 那步）

注意点：
- `ee.vld.128` 要求 16 字节对齐；`xalloc16()` 负责对齐 + 16B 尾 padding（SIMD 循环会多读 16B）
- `vmulas...ld.ip` 语义是**先乘后加载**（预载 q0/q1 后循环）
- QK 不能降到 12-bit（曾试 4095 缩放，准确率崩到 86%）——必须 15-bit，用 64-bit accx
- `-O3` pragma、把点积抽小函数反而更慢（已回退）
- 权重拷贝到 PSRAM（copy_weights=1）与 flash mmap 直读速度差 1%，但 SIMD 需要对齐所以选择拷贝

## 本地象棋界面（跟板子下棋）

**最简单：双击 `play\index.html`（用 Edge / Chrome 打开）→ 点「🔌 连接板子」→ 选 COM4 → 开下。**
浏览器 Web Serial 直连板子，不需要 Python。

备选（也能用）：双击 `play\start.bat`，页面会自动检测到本地服务（串口转发 `/api/engine`，带 CORS）。

- `play/index.html`：SVG 棋盘，点自己棋子 → 绿点标合法落点 → 点目标走子；显示上步高亮、将军提示、胜负判定、悔棋。
- `play/xiangqi_rules.js`：**规则搬进浏览器**（合法着法/将死/困毙/60 回合/三次重复），对官方 321 个黄金局面 321/321 一致（`play/test_rules_js.js`）。
- 两个引擎通道：① `navigator.serial`（Web Serial，需 Chrome/Edge 86+，点连接后选 COM4，授权一次）② 本地服务 `http://127.0.0.1:8765/api/engine`（file:// 打开时也走 CORS 访问）。
- `play/xiangqi_server.py`：仅作串口转发 + 静态页（新页面不再依赖它的规则逻辑）。
- 注意：Web Serial 需要安全上下文——Edge/Chrome 允许 file:// 与 http://localhost；Firefox/Safari 没有 Web Serial，只能用 start.bat 方式。

## 已知事项

- 烧录本固件会覆盖原 esp-sdr 分区表（nvs/phy_init 不变，factory 改为 2M + 新增 weights 分区）
- `weights` 分区 3MB（weights 2.9MB），总分区占用到 0x510000 < 16MB
- 首次用 `position fen` 时曾因 USB-Serial-JTAG 默认逐字符读取丢字符导致解析错；已通过
  `usb_serial_jtag_driver_install(rx 2048)` + `usb_serial_jtag_vfs_use_driver()` 修复
