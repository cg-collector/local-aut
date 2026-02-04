#!/bin/bash
# 监控训练进度

echo "========================================="
echo "训练进度监控 $(date '+%H:%M:%S')"
echo "========================================="
echo ""

# GPU状态
echo "📊 GPU状态:"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader | sed 's/^/  GPU /'
echo ""

# 检查训练进程
echo "🔄 训练进程:"
if ps aux | grep -v grep | grep "train_caption.py" | grep "learnable" > /dev/null; then
    echo "  GPU 0 (Learnable): 运行中 ✓"
    LOG="logs/train_learnable_gpu0.log"
    if [ -f "$LOG" ]; then
        echo "  最新: $(tail -1 $LOG 2>/dev/null | cut -c1-80)"
    fi
else
    echo "  GPU 0 (Learnable): 未运行"
fi

if ps aux | grep -v grep | grep "train_caption.py" | grep "attention" > /dev/null; then
    echo "  GPU 1 (Attention): 运行中 ✓"
    LOG="logs/train_attention_gpu1.log"
    if [ -f "$LOG" ]; then
        echo "  最新: $(tail -1 $LOG 2>/dev/null | cut -c1-80)"
    fi
else
    echo "  GPU 1 (Attention): 未运行"
fi
echo ""

# 检查是否有结果
echo "📈 训练结果:"
for method in learnable attention; do
    LOG_FILE="logs/train_${method}_gpu*.log"
    OUTPUT_DIR="output/train_siglip2_local/voc2007_distill/${method}/log.txt"
    
    if [ -f "$OUTPUT_DIR" ]; then
        if grep -q "mAP score" "$OUTPUT_DIR" 2>/dev/null; then
            echo "  ${method}: ✅ 有结果"
            grep "Best val" "$OUTPUT_DIR" | tail -1 | sed 's/^/    /'
        fi
    fi
done

echo ""
echo "========================================="
