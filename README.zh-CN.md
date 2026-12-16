<p align="center">
  <img src="assets/emmy-mark.png" width="128" height="128" alt="Emmy MoE Bench 项目标志">
</p>
<h1 align="center">Emmy MoE Bench</h1>
<p align="center"><strong>一张 24 GB 显卡，应该优先留下哪些专家？</strong></p>
<p align="center">
  <a href="https://github.com/risingcw/emmy-moe-bench/actions/workflows/verify.yml"><img alt="自动验证" src="https://github.com/risingcw/emmy-moe-bench/actions/workflows/verify.yml/badge.svg"></a>
  <a href="docs/build.md"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-27608B"></a>
  <a href="native"><img alt="C、C++ 和 CUDA" src="https://img.shields.io/badge/native-C%20%C2%B7%20C%2B%2B%20%C2%B7%20CUDA-087967"></a>
  <a href="docs/report.md"><img alt="离线交互报告" src="https://img.shields.io/badge/explorer-offline-C57125"></a>
</p>
<p align="center"><a href="README.md">English</a> · 简体中文</p>
<p align="center">
  <a href="#快速上手">快速上手</a> ·
  <a href="docs/README.md">文档导航</a> ·
  <a href="docs/report.md">交互报告</a> ·
  <a href="docs/gpu.md">GPU 实验</a> ·
  <a href="CONTRIBUTING.md">参与贡献</a>
</p>

上午的编程课用英文讨论 Python，下午的数学课用中文讲几何。如果显卡一直保留上午最常用的模型权重，下午的学生能更快收到回答吗？

**Emmy MoE Bench** 研究混合专家模型（MoE）在有限显存下的推理表现。我们希望弄清楚，学校和小型实验室用一张消费级显卡运行多语言助手时，什么时候值得调整专家顺序，什么时候又该重新收集路由数据。

首个硬件目标是 **RTX 4090 24 GB 上的 Qwen3-30B-A3B-FP8**。完整权重超过单卡显存，每个 token 在每层只选择 128 个专家中的 8 个。让高频专家常驻显存，有机会减少权重搬运。我们用 [CloudRift 的 Emmy 编译器](https://github.com/cloudrift-ai/emmy) 核对调页决策，并把编译、回放和真实推理分开验证。

> [!NOTE]
> 目前已完成合成路由的 CPU 回放、上游对照与离线编译。完整模型能否在 24 GB 显存内启动、实际吞吐和每百万 token 的成本仍需上机测量。

## 快速上手

安装 Python 3.12 后，在终端执行以下命令。生成报告只用标准库，无需下载模型或配置云账户。

```bash
git clone https://github.com/risingcw/emmy-moe-bench.git
cd emmy-moe-bench
python3 -m emmy_moe.report
```

用浏览器打开 `runs/explorer.html`，即使断网也能操作。推荐按下面的顺序试一次。

1. 保持默认预算 64，比较 **Checkpoint**（原始顺序）和 **Profiled**（按校准频率排序）的调页次数。
2. 从 **Same hot set** 切到 **Different hot set**，观察热门专家变化后哪条曲线更高。
3. 把滑块拖到 1，分别查看 **Page moves** 和 **Direct host reads**。预算太小时，系统可能直接读取主机内存，单看调页次数容易误判。
4. 点击 **Export CSV** 导出全部场景。需要查询数据库或导入自己的路由时，见[报告指南](docs/report.md)。

## 回放结果

每个场景有 768 次专家选择。预算为 64 时，每层保留 56 个常驻位置和 8 个可替换槽位。校准和评估使用独立的随机序列。

| 评估场景 | 原始顺序调页次数 | 校准后调页次数 | 变化 |
| --- | ---: | ---: | ---: |
| 热门专家保持不变 | 333 | 128 | −61.6% |
| 热门专家换了一批 | 352 | 456 | +29.5% |

![两种评估场景在四档显存预算下的调页对比](docs/replay.svg)

在 128 档预算中，热门集合不变时有 125 档减少了调页。热门集合改变后，有 101 档增加了调页。这些数字反映合成路由下的逻辑搬运次数。实际耗时还取决于张量布局、内存带宽以及计算和传输能否重叠。

## 怎么验证

| 想验证的内容 | 可复现入口 | 已有记录 |
| --- | --- | --- |
| Emmy 与 Python 的调页决策 | 安装[编译器依赖](docs/build.md)后运行 `python -m emmy_moe.replay --verify` | [1,536 个层级步骤](evidence/replay.json) |
| C 和 C++ 回放与 Python 是否一致 | `make native && python3 -m emmy_moe.native` | [1,024 次对照](evidence/native.json) |
| 改变专家顺序后输出是否一致 | [固定版本的 Emmy 提案代码](docs/build.md) | [12 组 CPU 张量测试](evidence/contract.json) |
| 编译器能否生成目标代码 | `python -m emmy_moe.codegen --assemble` | [两个目标架构的 PTX 清单](evidence/ptx/manifest.json) |
| CUDA 常驻命中统计能否编译 | `make cuda SM=89` | [SM 86、89 和 120 编译记录](evidence/cuda-build.json) |

安装 C11、C++17、Make、CMake、CTest、Bash 和 Node.js 22 后，可以运行 `./scripts/check.sh` 一次检查本地构建、回放、报告和实验计划。缺少 Emmy 依赖时，上游对照测试会跳过。

## 多语言 GPU 实验计划

先在一张 RTX 4090 上做 [108 次计时请求的预实验](evidence/plan.json)。固定模型版本和请求顺序，依次运行原始、校准、校准、原始四轮。逐条比对完整输出的 token ID 哈希，再比较首个 token 延迟、持续解码速度和每百万输出 token 的估算成本。

[完整计划](docs/study.md)涵盖两类消费级显卡、每类三台独立主机、九种语言与任务组合、四档预算和三种输出长度，共 **648 组候选实验**。如果都能完成，将产生 209,952 次计时请求。先用预实验估算时长，再决定哪些配置值得扩展。

```bash
python3 -m emmy_moe.study --emit runs/study
python3 -m emmy_moe.experiment --prompts runs/study/zh-math.json --budget 64
```

这两条命令生成和预览计划，不会开通云主机。正式运行前请阅读[单卡实验流程](docs/gpu.md)，尤其是显存不足、输出不一致和计费处理。

## 云平台与贡献

[![AWS、Microsoft Azure、Google Cloud 候选测试平台](docs/cloud-targets.svg)](docs/cloud/README.md)

AWS、Microsoft Azure 和 Google Cloud 是计划验证的部署平台。标志用于识别平台，项目未声明获得这些厂商的赞助或背书。

欢迎提交最小失败样例、其他语言的独立题目和经脱敏的硬件报告。可从[文档导航](docs/README.md)、[贡献说明](CONTRIBUTING.md)或[硬件结果表单](https://github.com/risingcw/emmy-moe-bench/issues/new?template=hardware_report.yml)开始。本项目独立维护，底层编译器及专家排序提案来自 [Emmy 社区](https://github.com/cloudrift-ai/emmy)。
