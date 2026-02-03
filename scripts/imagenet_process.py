import os
import shutil

VAL_DIR="/home/czh/mnt/data/ILSVRC2012_img_val"
GT_FILE="/home/czh/mnt/data/ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt"
MAP_FILE="/home/czh/mnt/data/ILSVRC2012_devkit_t12/data/map_clsloc.txt"             # 即 map_clsloc.txt
OUT_DIR="/home/czh/mnt/data/archive/VOC_dataset/imagenet/val"


MOVE_OR_COPY = "move"   # 可选: "move" 或 "copy"

# 读取 map_clsloc.txt -> idx2wnid
idx2wnid = {}
with open(MAP_FILE, "r") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 2:
            wnid, idx = parts[0], parts[1]
            idx2wnid[int(idx)] = wnid

print(f"共加载 {len(idx2wnid)} 类别映射")

# 输出目录
os.makedirs(OUT_DIR, exist_ok=True)

# 遍历 50k 标签
with open(GT_FILE, "r") as f:
    for i, line in enumerate(f, start=1):
        label_idx = int(line.strip())
        wnid = idx2wnid.get(label_idx)
        if wnid is None:
            print(f"[WARN] 第 {i} 行标签 {label_idx} 无法映射")
            continue

        filename = f"ILSVRC2012_val_{i:08d}.JPEG"
        src = os.path.join(VAL_DIR, filename)
        if not os.path.exists(src):
            # 兼容小写扩展名
            src_lc = src[:-4] + "jpeg"
            if os.path.exists(src_lc):
                src = src_lc
            else:
                print(f"[WARN] 缺少文件 {src}")
                continue

        dst_dir = os.path.join(OUT_DIR, wnid)
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, os.path.basename(src))

        if MOVE_OR_COPY == "move":
            shutil.move(src, dst)
        else:
            shutil.copy(src, dst)

        if i % 5000 == 0:
            print(f"已处理 {i} 张")

print("✅ 完成整理")
