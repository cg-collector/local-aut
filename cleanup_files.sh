#!/bin/bash
# 整理实验文件和日志

echo "========================================="
echo "开始整理文件"
echo "========================================="

# 1. 归档旧的实验日志（重复的、失败的）
echo "1. 归档旧日志..."
mkdir -p logs_archive/old_logs

# 移动旧的失败日志（换行符问题导致的）
mv log_gap.txt log_mean.txt log_max.txt log_old.txt logs_archive/old_logs/ 2>/dev/null
mv log_*_new.txt logs_archive/old_logs/ 2>/dev/null
mv output_*.log logs_archive/old_logs/ 2>/dev/null

# 2. 保留当前有效的实验日志
echo "2. 整理当前实验日志..."
mkdir -p logs/eval_logs
mv eval_*.log logs/eval_logs/ 2>/dev/null

# 3. 保留重要的历史日志
echo "3. 保留重要历史日志..."
mkdir -p logs/history
mv output_eval_siglip2_fixed_voc2007.log logs/history/ 2>/dev/null
mv output_eval_siglip2_voc2007.log logs/history/ 2>/dev/null
mv output_aggregation_test.log logs/history/ 2>/dev/null

# 4. 整理脚本文件
echo "4. 整理脚本..."
# scripts目录已经存在，确保脚本都在这里
# launch_eval.sh 和 watch_results.sh 已经在根目录，保留它们

# 5. 删除临时脚本
echo "5. 删除临时/重复脚本..."
rm -f scripts/eval_single_aggregation.sh
rm -f scripts/eval_single_method.sh
rm -f scripts/run_aggregation_eval.sh
rm -f monitor_experiments.sh

echo ""
echo "========================================="
echo "整理完成！"
echo "========================================="
echo ""
echo "文件结构："
echo "  ├── logs/"
echo "  │   ├── eval_logs/          # 当前实验日志"
echo "  │   └── history/            # 历史重要日志"
echo "  ├── logs_archive/"
echo "  │   └── old_logs/           # 旧的失败日志"
echo "  ├── scripts/                # 所有训练脚本"
echo "  ├── launch_eval.sh          # 快速评估脚本"
echo "  └── watch_results.sh        # 监控脚本"
echo ""
echo "删除的文件："
echo "  - log_*.txt (旧版本)"
echo "  - log_*_new.txt (临时版本)"
echo "  - output_*.log (旧版本)"
echo "  - 临时脚本"
echo ""
