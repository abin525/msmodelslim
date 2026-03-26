# 分布式共享 Linear + Data-free SSZ：任务并行与模型同步（迁移说明）

原设计文档已合并到开发者文档：

- `docs/zh/developer_guide/distributed_task_scheduler.md`

该新文档包含：

- 分布式任务调度器（`DistributedTaskSchedulerImpl` / `DistributedTaskScheduler`）的核心抽象与运行语义
- `disable_parallel` 开关语义
- SSZ 两阶段物化的设计要点与常用环境变量

请以新文档为准，本文件仅保留路径兼容与迁移指引。
