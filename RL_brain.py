import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from replay_buffer import PrioritizedReplayBuffer
import re
import torch.nn.functional as F

class QNetwork(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(QNetwork, self).__init__()
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        q_values = self.fc(x)
        return q_values

class DQN:
    def __init__(self, input_dim, output_dim, lr=0.0001, gamma=0.90, epsilon_start=1.0, epsilon_end=0.0, decay_rate=0.9999, update_target_steps=100, buffer_capacity=1000, batch_size=64):
        self.q_network = QNetwork(input_dim, output_dim)
        self.target_network = QNetwork(input_dim, output_dim)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.decay_rate = decay_rate
        self.gamma = gamma  # 折扣因子
        self.update_target_steps = update_target_steps
        self.steps = 0
        self.buffer = PrioritizedReplayBuffer(buffer_capacity)
        self.batch_size = batch_size

    def choose_action(self, text, bert_vector, update_epsilon=True):
        action_space = None  # 初始化 action_space
        switch_state = self.extract_switch_state(text)  # 提取开关状态

        # 输出当前文本的开关状态
        # print(f"[Debug] Extracted switch state: {switch_state}")

        # 先进行关键词匹配
        action = self.match_keywords(text)
        if action is not None:
            return action  # 如果匹配成功，直接返回动作

        # 如果关键词匹配失败，提取开关状态
        action_space = self.get_action_space(switch_state, text)

        # 确保 action_space 不为空
        if not action_space:
            action_space = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]  # 默认动作空间

        # 输出当前的动作空间
        # print(f"[Debug] Current action space: {action_space}")

        # 设置动作选择概率
        if action_space in [0, 3, 4, 5, 6, 7, 8, 9]:
            probabilities = [0.65] + [0.05] * 7
        elif action_space in [1, 3, 5, 6, 7]:
            probabilities = [0.8] + [0.05] * 4
        elif action_space in [2, 3, 5, 7, 8]:
            probabilities = [0.8] + [0.05] * 4
        elif action_space == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]:
            probabilities = [0.2] + [0.25] + [0.2] + [0.05] * 7
        else:
            probabilities = np.ones(len(action_space)) / len(action_space)  # 默认均匀选择

        # 确保概率的总和为 1
        probabilities = np.array(probabilities)
        if probabilities.sum() > 0:
            probabilities = probabilities / probabilities.sum()
        else:
            probabilities = np.ones(len(action_space)) / len(action_space)  # 默认均匀选择

        # 确保 bert_vector 是 Tensor 类型
        if not isinstance(bert_vector, torch.Tensor):
            bert_vector = torch.tensor(bert_vector, dtype=torch.float32)

        if np.random.rand() < self.epsilon:
            action = np.random.choice(action_space)  # 探索时从动作空间中随机选择
        else:
            with torch.no_grad():
                bert_vector = bert_vector.to(self.q_network.fc.weight.device)  # 确保 bert_vector 在正确的设备上
                q_values = self.q_network(bert_vector)

                # 只选择在动作空间内的动作
                q_values_filtered = [q_values[0][a] for a in action_space]
                if q_values_filtered:
                    action = action_space[np.argmax(q_values_filtered)]
                else:
                    action = None  # 如果没有有效的 Q 值，则返回 None

        if update_epsilon:
            self.update_epsilon()

        return action

    def extract_switch_state(self, text):
        # print(f"[Debug] Text content: {text}")
        # 确保 text 是字符串类型
        if isinstance(text, bytes):
            text = text.decode('ansi')
        # 只查找开关状态
        switch_matches = re.findall(r'(断开|闭合)', text)

        if switch_matches:
            switch_state = ' '.join(switch_matches)
            # print(f"[Debug] Extracted switch state: {switch_state}")
        else:
            switch_state = None
            # print("[Debug] No switch state found.")

        return switch_state  # 只返回开关状态，不包括重合闸

    def match_keywords(self, text):
        # 定义关键词与动作的映射
        keyword_patterns = {
            r'站用变|曲折变|接地变': 3,
            r'电容器.*断开': 5,
            #r'电容器.*断开.*闭合': 5,
            #r'电容器.*断开.*闭合.*断开': 5,  # 顺序匹配：电容器 -> 断开 -> 闭合 -> 断开
            r'母联.*断开': 6,
            #r'母联.*断开.*闭合': 6,
            #r'母联.*断开.*闭合.*断开': 6,
            r'分段.*断开': 6,
            #r'分段.*断开.*闭合': 6,
            #r'分段.*断开.*闭合.*断开': 6,
            #r'主变': 7,
            r'电抗器.*断开': 8,
            #r'电抗器.*断开.*闭合': 8,
            #r'电抗器.*断开.*闭合.*断开': 8,
            r'母线.*断开': 9,
            #r'母线.*断开.*闭合': 9,
            #r'母线.*断开.*闭合.*断开': 9,
        }

        for pattern, action in keyword_patterns.items():
            if re.search(pattern, text):  # 按顺序匹配正则表达式
                return action

        return None

    def get_action_space(self, switch_state, text):
        has_reclose = '重合闸' in text  # 检查是否存在重合闸关键词

        if switch_state == '断开':
            if has_reclose:  # 如果存在重合闸
                return [2]  # 返回动作空间[2]
            else:
                return [0, 3, 4, 5, 6, 7, 8, 9]
        elif switch_state == '断开 闭合' or switch_state == '断开 闭合 断开 闭合':
            return [1, 3, 5, 6, 7]  # 处理断开 闭合的情况
        elif switch_state == '断开 闭合 断开' or switch_state == '断开 闭合 断开 闭合 断开':
            return [2, 3, 5, 7, 8]

        return [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]  # 默认动作空间

    def train_step(self, beta=0.4):
        if len(self.buffer) < self.batch_size:
            return 0

        # 从优先经验回放池中采样 batch, indices, 和 weights
        batch, indices, weights = self.buffer.sample(self.batch_size, beta)

        # 解包 batch 中的内容，包括 text, bert_vector, action, reward, next_text, next_bert_vector, done
        texts, states, actions, rewards, next_texts, next_states, dones = zip(*batch)

        # 转换为 torch tensor
        states = torch.cat(states)
        next_states = torch.cat(next_states)
        actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1)
        dones = torch.tensor(dones, dtype=torch.float32).unsqueeze(1)
        weights = torch.tensor(weights, dtype=torch.float32).unsqueeze(1)

        # 计算当前 Q 值
        q_values = self.q_network(states).gather(1, actions)

        # 计算目标 Q 值
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0].unsqueeze(1)
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values

        # 计算 TD 误差
        td_errors = torch.abs(q_values - target_q_values).detach().numpy()

        # 更新优先级
        self.buffer.update_priorities(indices, td_errors)

        # 计算加权损失
        loss = (weights * F.mse_loss(q_values, target_q_values, reduction='none')).mean()

        # 执行梯度下降，优化网络
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def update_target_network(self):
        """更新目标网络参数"""
        self.target_network.load_state_dict(self.q_network.state_dict())

    def update_epsilon(self):
        """更新 epsilon 值"""
        if self.epsilon > self.epsilon_end:
            self.epsilon *= self.decay_rate
        else:
            self.epsilon = self.epsilon_end


    def save_model(self, path):
        """保存模型的状态字典"""
        torch.save(self.q_network.state_dict(), path)
        print(f"模型已保存到 {path}")

    def load_model(self, path):
        """加载模型的状态字典"""
        self.q_network.load_state_dict(torch.load(path))
        self.target_network.load_state_dict(self.q_network.state_dict())  # 同步目标网络
        print(f"模型已从 {path} 加载")
