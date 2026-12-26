# Bevy 自瞄评测脚本与 S1–S6 考题

> 考核目标、硬件与物理参数、坐标约定、`S1–S6` 考题详情、评分规则、可选 `XR_EVAL_LOG` 日志格式及提交要求统一见：[Task.md](https://github.com/BandieraRosa/Task/blob/main/Task.md)。

本目录提供仿真器的交互式单局预览脚本、自动批量评测脚本、`S1–S6` 考题配置（公开与隐藏场景）及评分程序单元测试。

## 环境准备与编译仿真器

在任意 Linux 电脑上运行仿真器和评测脚本，先确认满足以下基础环境：
- **图形桌面与驱动**：Linux 桌面环境，具备可用的 Vulkan 图形驱动（仿真器需要渲染 3D 相机画面）。
- **Rust 工具链**：Rust `1.85+`（需支持 Rust 2024 edition）。建议通过 [rustup](https://rustup.rs/) 安装，不要使用系统旧软件源里版本过低的 `cargo`。
- **系统图形开发库**：Ubuntu / Debian 可参考安装：
  ```bash
  sudo apt install pkg-config libx11-dev libasound2-dev libudev-dev libxkbcommon-dev libwayland-dev
  ```
- **Python 3**：评测脚本仅依赖 Python 标准库，无需额外安装第三方包。

拉取仿真器 `exam` 分支并编译 **Release** 版本：

```bash
git clone -b exam https://github.com/BandieraRosa/bevy_robomaster_simulator.git
cd bevy_robomaster_simulator
cargo build --release
```

## 交互式单局图形预览

```bash
# 在仿真器目录下运行
./eval/run_demo.sh <你的自瞄程序路径> [可选启动参数...]
```

脚本会保留你当前终端的工作目录。如果你的程序需要通过相对路径读取配置文件或模型权重，直接切到你自己的工程目录下运行即可：

```bash
cd /path/to/your_project
<仿真器目录>/eval/run_demo.sh ./build/your_autoaim [可选启动参数...]
```

启动后窗口默认已开启自瞄控制接管；关闭窗口或在终端按 `Ctrl+C` 会同时退出仿真器与自瞄程序。快捷键：`F3` 切换视角（自由视角 / 第一人称 / 第三人称），`F4` 开关调试信息，`F5` 开关自瞄控制接管。

## 批量运行 `S1–S6` 自动评测

脚本默认依次运行 `s1_public` 至 `s6_public` 全部 6 个公开场景：

```bash
# 评测全部 6 个公开场景（默认）
python3 eval/run_exam.py \
  --autoaim-cmd "<你的自瞄程序路径> [可选启动参数...]"

# 若程序通过相对路径读取配置或模型，补充 --autoaim-cwd
python3 eval/run_exam.py \
  --autoaim-cmd "./build/your_autoaim --config config.yaml" \
  --autoaim-cwd /path/to/your_project

# 调试阶段只快速跑单个场景（例如 s1_public 跑 6 秒）
python3 eval/run_exam.py \
  --scenarios s1_public \
  --duration-override-s 6.0 \
  --autoaim-cmd "<你的自瞄程序路径>"
```

若在 SSH 远程终端或虚拟显示环境下运行，可按需传 `--display <显示编号>` 或配合 `xvfb-run -a`。

运行结果默认输出到 `.exam-runs/exam_<UTC时间戳>/`（可通过 `--run-root <目录>` 修改，已被 `.gitignore` 忽略）：
- `exam_summary.md` / `exam_summary.json`：多场景总分汇总表。
- `<场景名>/eval_report.json`：单个场景的详细指标（含有效命中、拒判原因、响应延迟及可选的识别和预测误差）。
- `<场景名>/10_bevy.log`：仿真器运行日志。
- `<场景名>/20_autoaim.log`：自瞄程序标准输出与报错日志（连不上、崩溃或异常退出时优先看这里）。

## 运行评分脚本单元测试

```bash
python3 -m unittest discover -s eval/tests -p "*_test.py" -v
```
