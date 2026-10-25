import ast
import matplotlib.pyplot as plt


def read_dicts_from_txt(file_path):
    """读取文件并解析每行的字典"""
    dicts = []
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            try:
                # 使用 ast.literal_eval 将字符串解析为字典
                data = ast.literal_eval(line.strip())
                if isinstance(data, dict):
                    dicts.append(data)
            except Exception as e:
                print(f"解析失败: {line.strip()}\n错误: {e}")
    return dicts


def extract_values(dicts, keys, is_list=True):
    """从字典列表中提取指定键的值"""
    values = {key: [] for key in keys}
    for d in dicts:
        for key in keys:
            if is_list:
                values[key].append(d.get(key, None)[0])
            else:
                values[key].append(d.get(key, None))
    return values


def plot_trends(values, save_path):
    """绘制值的变化趋势折线图并保存为文件"""
    for key, value_list in values.items():
        plt.plot(value_list, label=f"{key} Trend")

    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Trends of a and b")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.show()
    plt.close()


if __name__ == "__main__":
    # 修改为你的文件路径
    file_path = r"/output/uvm_v2_r50_1223/log.txt"
    save_path = r"/output/uvm_v2_r50_1223/compare.png"
    # 读取并解析文件中的字典
    dicts = read_dicts_from_txt(file_path)

    # 提取a和b的值
    keys = ["test_coco_eval_bbox", "test_coco_eval_masks"]
    values = extract_values(dicts, keys, is_list=True)

    # 绘制趋势图
    plot_trends(values, save_path)
