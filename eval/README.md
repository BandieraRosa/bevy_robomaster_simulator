# Bevy 自瞄评测脚本与 S1–S6 考题

本目录统一保存仿真器的自动评测脚本、评分程序和 `S1–S6` 考题配置（含公开与隐藏场景）。无论是用标准 LibXR / XRobot 模板（`bsp-bevy-autoaim`）还是用不依赖 LibXR 的直连示例（`autoaim-demo`）写出的自瞄程序，都用这里同一套脚本运行和打分。

## 运行批量评测

先在仿真器根目录编译 Release 版本（`cargo build --release`），再传入任意学生可执行文件：

```bash
# 评测标准 LibXR / XRobot 模板产物
python3 eval/run_exam.py \
  --scenarios s1_public s2_public s3_public s4_public s5_public s6_public \
  --student-cmd ../bsp-bevy-autoaim/build/release/rm_auto_aim_bevy \
  --display :0

# 评测直连示例产物
python3 eval/run_exam.py \
  --scenarios s1_public \
  --student-cmd ../autoaim-demo/build/autoaim_demo \
  --display :0
```

运行结果默认输出到 `.exam-runs/`（已被 `.gitignore` 忽略），包含每局详细报告和汇总表格 `exam_summary.md`。综合得分公式为 `命中数 × √命中率`，同时检查防作弊状态、指令数值安全与仿真端测得的响应延迟。

## 交互式启动单局演示

```bash
./eval/run_demo.sh ../autoaim-demo/build/autoaim_demo
./eval/run_demo.sh ../bsp-bevy-autoaim/build/release/rm_auto_aim_bevy
```

## 运行评分脚本单元测试

```bash
python3 -m unittest discover -s eval/tests -p "*_test.py" -v
```

## 坐标约定与可选调试日志

所有共享内存数据、评测真值与默认坐标全部统一为右手坐标系：
- **原点**：当前相机位置。
- **坐标轴**：**`x` 前、`y` 左、`z` 上**。
- **云台角度**：`yaw_deg` 向左转（俯视逆时针）为正；`pitch_deg` 水平为 `0`，抬头为负、低头为正。

评测不要求学生程序必须输出内部日志。如果想额外统计识别率、角点误差或预测误差，可以在环境变量 `XR_EVAL_LOG` 指向的文件中按行写入 JSON：
- 识别结果：`{"t":"d","sim_us":...,"armors":[{"c":"blue","n":2,"pts":[[u,v],...]}]}`（颜色兼容 `"red"/"blue"` 或 `0/1`，数字兼容整数或字符串，角点顺序 `[左上, 左下, 右下, 右上]`，原生 `1440×1080` 像素）
- 预测结果：`{"t":"k","sim_us":...,"trk":true,"pred":{"0":[x,y,z],"100":[...],"200":[...],"300":[...]}}`（默认按相机原点 + `x` 前、`y` 左、`z` 上解读，也支持单个点或多块装甲板列表）
