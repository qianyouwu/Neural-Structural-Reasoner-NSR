# Nsight Compute (ncu) 硬件性能采集数据包

- **设备**：NVIDIA GeForce RTX 3060 Laptop GPU（6 GB VRAM, Compute Capability 8.6 / sm_86, 30 SMs）
- **工具**：NVIDIA Nsight Compute (`ncu`, CUDA 13.0)
- **数据集**：FB15K-237（N=14,505, M=237, |T|=272,115, 编码 Z 神经元 149,689）

## 文件说明

1. `ncu_summary.csv`：提取整理后的核函数关键硬件指标汇总表（耗时、SM 吞吐、DRAM 吞吐、实测 Occupancy、L1/L2 命中率、寄存器数与共享内存占用）。
2. `ncu_head.csv`：当前优化版（`ckpt-06`）动态版 CUDA 核函数完整 `ncu --csv --page raw` 原始采集日志。
3. `ncu_v0.csv`：初版 GPU 动态基线（`_v0_baseline`）`erz_faithful_sparse_batch_kernel` 原始采集日志。
4. `ncu_v0_ret.csv`：初版 GPU 动态基线 `return_hop_faithful_sparse_kernel`（节点并行）原始采集日志。
5. `ncu_driver_fb15k237.py`：复现采集使用的最小驱动脚本。
