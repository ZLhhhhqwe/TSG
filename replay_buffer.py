import numpy as np
class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
        self.alpha = alpha
        self.priorities = []  # 优先级列表初始化

    def push(self, text, bert_vector, action, reward, next_text, next_bert_vector, done):
        """存储一个新的样本"""
        max_priority = float(max(self.priorities, default=1.0))  # 如果列表为空，设置默认优先级为 1.0，并转换为 float

        # 检查缓冲区是否已满
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)  # 增加一个空位
            self.priorities.append(max_priority)  # 初始化对应的优先级
        else:
            # 缓冲区已满时，循环覆盖旧的条目
            self.priorities[self.position] = max_priority  # 更新对应的优先级

        # 保存样本 (文本, bert 向量, 动作, 奖励, 下一个文本, 下一个 bert 向量, 结束标志)
        self.buffer[self.position] = (text, bert_vector, action, reward, next_text, next_bert_vector, done)

        # 更新存储位置
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size, beta=0.4):
        """从优先经验回放中采样一个批次"""
        if len(self.buffer) == 0:
            return [], [], []

        # 将优先级转换为 numpy 浮点数组
        priorities = np.array(self.priorities, dtype=np.float32)
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()

        # 根据采样概率选择样本索引
        indices = np.random.choice(len(self.buffer), batch_size, p=probabilities)
        samples = [self.buffer[idx] for idx in indices]

        # 计算权重
        total = len(self.buffer)
        weights = (total * probabilities[indices]) ** (-beta)
        weights /= weights.max()  # 正规化权重

        return samples, indices, weights

    def update_priorities(self, batch_indices, batch_priorities):
        """根据新的 TD 误差更新优先级"""
        for idx, priority in zip(batch_indices, batch_priorities):
            self.priorities[idx] = float(priority)  # 确保优先级是浮点数

    def __len__(self):
        """返回当前缓冲区的大小"""
        return len(self.buffer)
