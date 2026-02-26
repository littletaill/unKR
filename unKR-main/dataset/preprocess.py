import os
import random
import argparse

def load_data(path):
    """加载数据，兼容三元组和四元组 (带置信度)，返回 list of tuples"""
    data = []
    if not os.path.exists(path):
        print(f"Warning: File not found: {path}")
        return []
        
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 4:
                data.append((parts[0], parts[1], parts[2], parts[3]))
            elif len(parts) == 3:
                data.append((parts[0], parts[1], parts[2], "1.0"))
    return data

def save_data(data, path):
    """保存数据到文件"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write("\t".join(item) + "\n")

def get_entities(data):
    """从数据中提取所有实体"""
    return set([item[0] for item in data] + [item[2] for item in data])

def generate_inductive_split(src_dir, out_dir, dataset_name, n_new, seed=42):
    random.seed(seed)
    print(f"\n========== Generating {dataset_name}-{n_new} ==========")
    
    # 1. 加载原始数据
    train_raw = load_data(os.path.join(src_dir, 'train.txt'))
    valid_raw = load_data(os.path.join(src_dir, 'valid.txt'))
    test_raw  = load_data(os.path.join(src_dir, 'test.txt'))
    
    if not test_raw:
        print("Error: Test set is empty or not found. Cannot sample new entities.")
        return

    # 2. 仅从测试集中抽取候选实体
    test_entities = list(get_entities(test_raw))
    print(f"Total entities in original test set: {len(test_entities)}")
    
    if len(test_entities) < n_new:
        print(f"Warning: Not enough entities ({len(test_entities)}) for N={n_new}. Using all.")
        n_new = len(test_entities)
    
    new_entities = set(random.sample(test_entities, n_new))
    print(f"Randomly selected {len(new_entities)} new entities.")

    # 3. 辅助函数：判断三元组包含几个新实体
    def count_new(h, t):
        return (h in new_entities) + (t in new_entities)

    # 4. 数据划分
    new_train, new_support = [], []
    new_valid = []
    new_test = []
    
    # -- 划分 Train & Support --
    for item in train_raw:
        h, r, t, s = item
        c = count_new(h, t)
        if c == 0:
            new_train.append(item)    # 旧 ↔ 旧
        elif c == 1:
            new_support.append(item)  # 新 ↔ 旧
        # c == 2 (新 ↔ 新) 直接丢弃

    # -- 划分 Valid --
    for item in valid_raw:
        h, r, t, s = item
        if count_new(h, t) == 0:
            new_valid.append(item)    # 只保留 旧 ↔ 旧
            
    # -- 划分 Test --
    for item in test_raw:
        h, r, t, s = item
        if count_new(h, t) == 1:
            new_test.append(item)     # 只保留 新 ↔ 旧

    # 5. 保存结果
    target_folder = os.path.join(out_dir, f"{dataset_name}-{n_new}")
    save_data(new_train, os.path.join(target_folder, 'train.txt'))
    save_data(new_support, os.path.join(target_folder, 'support.txt'))
    save_data(new_valid, os.path.join(target_folder, 'valid.txt'))
    save_data(new_test, os.path.join(target_folder, 'test.txt'))
    
    with open(os.path.join(target_folder, 'new_entity_list.txt'), 'w', encoding='utf-8') as f:
        f.write("\n".join(new_entities))

    # 打印统计信息
    print(f"Output saved to: {target_folder}")
    print(f"  Train   (Old ↔ Old): {len(new_train)} edges")
    print(f"  Support (New ↔ Old): {len(new_support)} edges")
    print(f"  Valid   (Old ↔ Old): {len(new_valid)} edges")
    print(f"  Test    (New ↔ Old): {len(new_test)} edges")
    print("-" * 40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 建议使用相对路径或绝对路径运行，这里默认设为当前目录下的文件夹
    parser.add_argument('--src_path', type=str, default='./cn15k')
    parser.add_argument('--out_root', type=str, default='.')
    parser.add_argument('--dataset_name', type=str, default='cn15k')
    args = parser.parse_args()

    for n in [10, 100, 1000]:
        generate_inductive_split(
            args.src_path, 
            args.out_root, 
            args.dataset_name, 
            n_new=n
        )