#!/bin/bash

METHODS=("gap" "mean" "max" "old")

echo "==== 实验进度监控 $(date '+%H:%M:%S') ===="
echo ""

for METHOD in "${METHODS[@]}"; do
    LOG_FILE="eval_${METHOD}.log"
    RESULT_FILE="output/evaluation/siglip_aggregation_test/voc2007_distill/voc2007_${METHOD}/log.txt"
    
    echo "【${METHOD}】"
    
    # 检查进程是否在运行
    if ps aux | grep -v grep | grep "voc2007_${METHOD}.yaml" > /dev/null; then
        echo "  状态: 运行中 ✓"
        
        # 显示最新进度
        if [ -f "$LOG_FILE" ]; then
            LAST_LINE=$(tail -1 "$LOG_FILE" 2>/dev/null)
            if [ -n "$LAST_LINE" ]; then
                echo "  最新: $(echo $LAST_LINE | cut -c1-80)"
            fi
        fi
    else
        echo "  状态: 未运行"
    fi
    
    # 检查是否有结果
    if [ -f "$RESULT_FILE" ]; then
        if grep -q "mAP score" "$RESULT_FILE"; then
            echo "  ✅ 已完成!"
            echo "  结果:"
            grep "mAP score" "$RESULT_FILE" | tail -3 | sed 's/^/    /'
        fi
    fi
    
    echo ""
done

echo "==== GPU状态 ===="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader | sed 's/^/  GPU /'
