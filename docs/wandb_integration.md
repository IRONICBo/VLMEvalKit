# WandB Integration for VLMEvalKit

VLMEvalKit现在支持Weights & Biases (WandB)集成，用于云端监控和记录评估过程、数据、结果和参数配置。

## 安装依赖

确保已安装wandb：
```bash
pip install wandb
```

## 使用方法

### 基本用法

启用WandB日志记录：
```bash
python run.py --data MMBench_DEV_EN --model GPT4V --use-wandb
```

### 自定义WandB配置

```bash
python run.py --data MMBench_DEV_EN --model GPT4V \
    --use-wandb \
    --wandb-project "my-vlm-evaluation" \
    --wandb-entity "my-team" \
    --wandb-name "gpt4v-mmbench-experiment" \
    --wandb-tags "gpt4v" "mmbench" "baseline" \
    --wandb-notes "Baseline evaluation of GPT-4V on MMBench"
```

### 分布式训练

在分布式环境中，只有rank 0进程会初始化WandB：
```bash
torchrun --nproc-per-node=8 run.py --data MMBench_DEV_EN --model GPT4V --use-wandb
```

### 离线模式

如果网络受限，可以使用离线模式：
```bash
python run.py --data MMBench_DEV_EN --model GPT4V --use-wandb --wandb-mode offline
```

## 记录的信息

WandB集成会自动记录以下信息：

### 1. 运行配置
- 模型名称和配置
- 数据集信息
- 命令行参数
- 评估ID和时间戳
- 分布式训练设置

### 2. 模型配置
- 模型类型和参数
- API设置（如适用）
- 量化配置等

### 3. 数据集信息
- 数据集名称和类型
- 模态信息（图像、视频等）
- 数据集大小

### 4. 评估结果
- 各数据集的性能指标
- 详细的评估分数
- 分类别的结果（如适用）

## 命令行参数

| 参数 | 类型 | 默认值 | 描述 |
|------|------|--------|------|
| `--use-wandb` | flag | False | 启用WandB日志记录 |
| `--wandb-project` | str | "vlmeval" | WandB项目名称 |
| `--wandb-entity` | str | None | WandB实体名称 |
| `--wandb-name` | str | None | 运行名称（默认为模型名_评估ID） |
| `--wandb-tags` | list | None | 运行标签 |
| `--wandb-notes` | str | None | 运行备注 |
| `--wandb-mode` | str | "online" | WandB模式（online/offline/disabled） |

## 示例配置文件

使用配置文件时，WandB设置通过命令行参数指定：

```json
{
    "model": {
        "GPT4V": {
            "class": "GPT4V",
            "model": "gpt-4-vision-preview",
            "temperature": 0
        }
    },
    "data": {
        "MMBench_DEV_EN": {
            "class": "ImageMCQDataset",
            "dataset": "MMBench_DEV_EN"
        }
    }
}
```

运行命令：
```bash
python run.py --config config.json --use-wandb --wandb-project "vlm-benchmark"
```

## 查看结果

1. 登录到 [wandb.ai](https://wandb.ai)
2. 导航到指定的项目
3. 查看运行详情，包括：
   - 实时日志
   - 评估指标图表
   - 配置参数
   - 系统资源使用情况

## 故障排除

### WandB未安装
如果WandB未安装，系统会显示警告并继续运行，不会中断评估过程。

### 网络连接问题
使用离线模式：`--wandb-mode offline`，稍后可以同步数据。

### 权限问题
确保已登录WandB：
```bash
wandb login
```

## 高级配置

可以通过修改 `vlmeval/utils/wandb_config.py` 来自定义更多WandB设置，如：
- 自定义指标记录
- 添加图表和可视化
- 配置告警和通知

## 注意事项

1. 只有在rank 0进程中才会初始化WandB，避免分布式训练中的重复记录
2. 如果WandB初始化失败，评估会继续进行，不会影响正常功能
3. 评估结果会以层次化的方式记录，便于在WandB界面中查看和比较
4. 大型模型评估时，建议使用合适的项目和实体名称进行组织管理