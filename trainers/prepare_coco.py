# prepare_coco_multilabel.py
import os, json, argparse, numpy as np
from pathlib import Path
from collections import Counter
from tqdm import tqdm
from pycocotools.coco import COCO

def build_split(ann_path: Path, img_dir: Path, cat_id_to_idx: dict, num_classes: int,
                drop_empty: bool = True, include_crowd: bool = True):
    coco = COCO(str(ann_path))
    img_ids = coco.getImgIds()
    records = []
    cls_pos_counter = Counter()
    n_multi = 0
    missing = 0

    for img_id in tqdm(img_ids, desc=f"Scanning {ann_path.stem}"):
        img_info = coco.loadImgs([img_id])[0]
        impath = img_dir / img_info["file_name"]
        if not impath.exists():
            missing += 1
            continue

        ann_ids = coco.getAnnIds(imgIds=[img_id])
        anns = coco.loadAnns(ann_ids)

        label = np.zeros(num_classes, dtype=np.int32)
        for a in anns:
            if not include_crowd and int(a.get("iscrowd", 0)) == 1:
                continue
            cid = a["category_id"]
            if cid in cat_id_to_idx:
                label[cat_id_to_idx[cid]] = 1

        if drop_empty and label.sum() == 0:
            # 没有任何标注类别的图片（极少），直接丢弃
            continue

        if label.sum() > 1:
            n_multi += 1
        for k in np.where(label == 1)[0]:
            cls_pos_counter[k] += 1

        records.append({
            "impath": str(impath),
            "label": label.tolist(),
            "image_id": int(img_id)
        })

    stats = {
        "num_images": len(records),
        "num_missing_files": missing,
        "num_multi_label_images": n_multi,
        "class_pos_counts": {int(k): int(v) for k, v in cls_pos_counter.items()}
    }
    return records, stats

def main(args):
    root = Path(args.root).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    ann_train = root / "annotations/instances_train2014.json"
    ann_val   = root / "annotations/instances_val2014.json"
    img_train = root / "train2014"
    img_val   = root / "val2014"

    # 读取 COCO 类别，并按 category_id 排序，建立 80 类映射
    coco_tmp = COCO(str(ann_train))
    cats = coco_tmp.loadCats(coco_tmp.getCatIds())
    cats = sorted(cats, key=lambda c: c["id"])  # 按原始 id 升序
    classnames = [c["name"].replace(" ", "_") for c in cats]
    cat_id_to_idx = {c["id"]: i for i, c in enumerate(cats)}
    num_classes = len(classnames)

    # 保存类别文件，后面 Dataset 会用到
    (out / "classes_80.txt").write_text("\n".join(classnames), encoding="utf-8")
    with open(out / "catid_to_index.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in cat_id_to_idx.items()}, f, ensure_ascii=False, indent=2)

    # 构建 train / val
    train_recs, train_stats = build_split(
        ann_train, img_train, cat_id_to_idx, num_classes,
        drop_empty=not args.keep_empty, include_crowd=not args.exclude_crowd
    )
    val_recs, val_stats = build_split(
        ann_val, img_val, cat_id_to_idx, num_classes,
        drop_empty=not args.keep_empty, include_crowd=not args.exclude_crowd
    )

    # 写 JSONL（每行一个样本，便于 Dataset 读取）
    def dump_jsonl(path, records):
        with open(path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump_jsonl(out / "train.jsonl", train_recs)
    dump_jsonl(out / "val.jsonl", val_recs)

    # 统计信息
    stats = {"train": train_stats, "val": val_stats, "classnames": classnames}
    with open(out / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # 简单可读打印
    def human_stats(name, st, n_cls):
        pos = np.zeros(n_cls, dtype=np.int64)
        for k, v in st["class_pos_counts"].items():
            pos[int(k)] = int(v)
        print(f"\n== {name} ==")
        print(f"images: {st['num_images']}, missing_files: {st['num_missing_files']}, multi-label images: {st['num_multi_label_images']}")
        print(f"positives per class (first 10): {pos[:10].tolist()} (sum={int(pos.sum())})")

    print(f"\nSaved to: {out}")
    human_stats("train", train_stats, num_classes)
    human_stats("val", val_stats, num_classes)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, required=True, help="path to COCO2014 root")
    parser.add_argument("--out",  type=str, required=True, help="output dir for processed multilabel files")
    parser.add_argument("--keep_empty", action="store_true", help="keep images with no annotations")
    parser.add_argument("--exclude_crowd", action="store_true", help="exclude iscrowd==1 annotations")
    args = parser.parse_args()
    main(args)
