import os
import numpy as np
import pandas as pd


class DataPreprocessor:
    def __init__(self, text_dir, label_file, preprocessed_dir):
        self.text_dir = text_dir  # 原始文本目录
        self.label_file = label_file  # 标签文件
        self.preprocessed_dir = preprocessed_dir  # 预处理后的 BERT 向量目录
        self.loaded_texts = None

    def load_data(self):
        """加载文本和预处理好的 BERT 向量，返回原始文本和对应的 BERT 向量"""
        if self.loaded_texts is not None:
            return self.loaded_texts

        print(f"Loading labels from {self.label_file}")
        labels_df = pd.read_excel(self.label_file, engine='openpyxl')
        texts = []

        for index, row in labels_df.iterrows():
            file_index = str(row['data']).strip()  # 确保 file_index 是字符串，并去除任何空白字符
            label = row['classification']

            # 加载原始文本
            text_file_name = f'{file_index}.txt'
            text_file_path = os.path.join(self.text_dir, text_file_name)

            # 调试信息：输出加载的文件路径
            # print(f"正在加载文本文件: {text_file_path}")

            if os.path.exists(text_file_path):
                with open(text_file_path, 'r', encoding='ANSI') as file:
                    text = file.read()

                if not text.strip():
                    print(f"警告：文本文件 {text_file_name} 为空，跳过该样本。")
                    continue

                # 加载预处理好的 BERT 向量
                bert_file_name = f'{file_index}.npy'  # BERT 向量文件以序号命名
                bert_file_path = os.path.join(self.preprocessed_dir, bert_file_name)

                # 调试信息：输出加载的BERT向量路径
                # print(f"正在加载 BERT 向量文件: {bert_file_path}")

                if os.path.exists(bert_file_path):
                    # 加载 BERT 向量
                    bert_vector = np.load(bert_file_path)
                    texts.append((text, bert_vector, label))
                else:
                    print(f"预处理后的文件 {bert_file_name} 不存在，跳过该样本。")
            else:
                print(f"文本文件 {text_file_name} 不存在，跳过该样本。")

        if len(texts) == 0:
            raise ValueError("没有加载到任何数据，确保路径和文件有效。")

        self.loaded_texts = texts
        print(f"Loaded {len(texts)} samples.")
        return texts

    def get_bert_vector(self, text):
        """根据给定的文本返回对应的 BERT 向量"""
        if self.loaded_texts is None:
            raise ValueError("数据尚未加载，请先调用 load_data() 方法加载数据。")

        for t, bert_vector, _ in self.loaded_texts:
            if t == text:
                return bert_vector

        raise ValueError(f"未找到与文本匹配的 BERT 向量：{text}")
