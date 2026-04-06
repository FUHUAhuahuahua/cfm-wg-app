# CFM-WG 神经网络权重生成系统

基于条件流匹配（Conditional Flow Matching）的神经网络权重生成平台。

## 系统简介

CFM-WG 是一款创新的神经网络权重生成软件，采用条件流匹配技术，能够在数秒内生成高质量的神经网络权重。与传统的扩散模型需要上千步采样不同，CFM-WG 仅需50步即可完成生成，大幅提升了效率。

## 核心功能

本系统提供以下核心功能：

**Model Zoo 管理** - 预训练模型库的创建、上传、查看和删除。用户可以将多个预训练模型组织到模型库中，作为流模型训练的数据来源。

**权重规范化** - 支持 Git Re-Basin 和 TransFusion 两种权重对齐算法。Git Re-Basin 适用于 MLP 和 ResNet 架构，TransFusion 适用于 ViT 和 BERT 等 Transformer 架构。

**流模型训练** - 支持三种训练模式：无条件生成（unconditional）、条件生成（conditional）和 OT 增强（conditional + optimal transport）。OT 增强模式通过最优传输配对产生更直的流轨迹，提升生成质量。

**权重生成** - 从训练好的检查点快速生成新的神经网络权重。支持配置生成数量、积分步数和积分方法。

**模型评估** - 自动评估生成模型在测试数据集上的性能，支持准确率、损失值等指标。

## 技术架构

系统采用前后端分离的 B/S 架构。后端使用 Python + FastAPI 框架，提供 RESTful API 接口；前端使用 React 框架，提供现代化的用户界面。深度学习功能基于 PyTorch 实现。

```
cfm-wg-app/
├── backend/                 # 后端服务
│   ├── app.py              # FastAPI 主应用
│   └── requirements.txt    # Python 依赖
├── frontend/               # 前端应用
│   ├── public/
│   │   └── index.html     # HTML 入口
│   ├── src/
│   │   ├── App.jsx        # React 主组件
│   │   └── index.js       # JS 入口
│   └── package.json       # Node.js 依赖
├── docs/                   # 文档
│   └── 软件说明书.md       # 用户手册
├── start.sh               # Linux/macOS 启动脚本
├── start.bat              # Windows 启动脚本
└── README.md              # 本文件
```

## 运行环境

**硬件要求**：CPU 4核以上，内存 8GB 以上，硬盘 20GB 可用空间。推荐配置 NVIDIA GPU 以加速训练和生成。

**软件要求**：Python 3.8-3.11，Node.js 16.0 以上。可选 CUDA 11.7 以上用于 GPU 加速。

## 快速开始

### 安装

```bash
# Linux/macOS
chmod +x start.sh
./start.sh install

# Windows
start.bat install
```

### 启动

```bash
# Linux/macOS
./start.sh start

# Windows
start.bat start
```

启动后访问 http://localhost:3000 使用系统。

## API 文档

系统提供完整的 RESTful API，启动后端服务后访问 http://localhost:8000/docs 查看交互式 API 文档。

## 版本信息

版本：V1.0.0

开发日期：2026年2月

## 版权声明

Copyright © 2026 [您的姓名/单位名称]

保留所有权利。
