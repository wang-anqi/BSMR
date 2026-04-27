import json
import os  # 新增：用于路径校验

def tensorboard_csv_to_json(file_path, output_json_path):
    """
    将TensorBoard格式的JSON数据（截断的三元组列表）转换为指定JSON格式
    :param file_path: 原始JSON文件路径
    :param output_json_path: 输出JSON文件的路径
    """
    # ========== 步骤1：校验输入文件是否存在 ==========
    if not os.path.exists(file_path):
        print(f"❌ 错误：输入文件不存在！路径：{file_path}")
        return
    print(f"✅ 输入文件存在：{file_path}")

    # ========== 步骤2：读取并修复JSON格式 ==========
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            raw_data = f.read().strip()
            print(f"📄 读取到原始数据长度：{len(raw_data)} 字符")
            
            # 修复截断的JSON（兼容多种截断情况）
            if raw_data.endswith(','):
                raw_data = raw_data[:-1] + ']]'
                print("🔧 修复：移除末尾逗号并补全闭合括号")
            elif raw_data.endswith('],'):  # 兼容末尾是"], "的情况
                raw_data = raw_data[:-2] + ']]'
                print("🔧 修复：移除末尾'], '并补全闭合括号")
            elif not raw_data.endswith(']]'):
                raw_data += ']]'
                print("🔧 修复：直接补全闭合括号")

        # 解析JSON数据
        data = json.loads(raw_data)
        print(f"✅ JSON解析成功，数据条数：{len(data)}")

    except json.JSONDecodeError as e:
        print(f"❌ JSON解析失败！错误信息：{e}")
        print(f"📌 原始数据最后50字符：{raw_data[-50:]}")
        return
    except Exception as e:
        print(f"❌ 读取文件失败！错误信息：{e}")
        return

    # ========== 步骤3：提取step和value ==========
    test_return_mean = []
    for idx, item in enumerate(data):
        if len(item) >= 3:  # 确保数据完整性
            test_return_mean.append({
                "step": str(int(item[1])),  # step转为字符串格式
                "value": item[2]           # value保留原始数值
            })
        else:
            print(f"⚠️  警告：第{idx}条数据不完整，跳过：{item}")

    print(f"✅ 数据提取完成，有效数据条数：{len(test_return_mean)}")

    # ========== 步骤4：保存输出文件 ==========
    try:
        # 确保输出目录存在（如果目录不存在则创建）
        output_dir = os.path.dirname(output_json_path)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
            print(f"📁 创建输出目录：{output_dir}")

        # 写入JSON文件
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump({"test_return_mean": test_return_mean}, f, indent=4, ensure_ascii=False)
        
        # 验证文件是否生成
        if os.path.exists(output_json_path):
            file_size = os.path.getsize(output_json_path) / 1024  # 转为KB
            print(f"✅ 输出文件生成成功！路径：{output_json_path}，大小：{file_size:.2f} KB")
        else:
            print(f"❌ 输出文件未生成！路径：{output_json_path}")

        # 打印前10条验证
        print("\n📌 转换后的数据（前10条）：")
        print(json.dumps({"test_return_mean": test_return_mean[:10]}, indent=4, ensure_ascii=False))

    except PermissionError:
        print(f"❌ 权限不足！无法写入文件：{output_json_path}")
    except Exception as e:
        print(f"❌ 保存文件失败！错误信息：{e}")

# ==================== 示例调用（修改为你的文件路径）====================
if __name__ == "__main__":
    # 替换为你的原始JSON文件路径（注意：路径中的空格/特殊字符需确保正确）
    INPUT_FILE = "/home/waq/robust_marl/smpe/belief_scale_0.8_seed3_mpe_SimpleSpread-v0_2026-03-23 22_54_17.219802.json"
    # 替换为输出JSON文件路径
    OUTPUT_JSON = "/home/waq/robust_marl/smpe/belief_scale_0.8_seed3_mpe_SimpleSpread-v0_2026-03-23.json"
    
    # 执行转换
    print("============ 开始转换 ============")
    tensorboard_csv_to_json(INPUT_FILE, OUTPUT_JSON)
    print("============ 转换结束 ============")