class TextEnv:
    def __init__(self, X, y):
        self.X = X  # 文本数据
        self.y = y  # 标签，表示正确的动作
        self.current_index = 0  # 当前的索引，用来追踪样本
        self.rewards = []  # 存储每步的奖励

    def reset(self):
        """重置环境"""
        self.current_index = 0
        self.rewards = []
        return self.X[self.current_index]

    def step(self, action):
        """执行动作并返回下一个状态，奖励，以及是否完成"""
        # 获取当前正确的动作标签
        correct_action = self.y[self.current_index]


        # 设置奖励值：动作0-2，正确奖励1，错误奖励-1；动作3-9，正确奖励5，错误奖励-5
        if action == correct_action:
            if action in [0, 1, 2]:
                reward = 1
            else:
                reward = 5
        else:
            if action in [0, 1, 2]:
                reward = -1
            else:
                reward = -5

        self.rewards.append(reward)

        # 只在奖励为负值时打印当前文本、动作以及奖励信息
        if reward < 0:
          current_text = self.X[self.current_index]
          print(f"编号: {self.current_index}, Text: {current_text}, Action: {action}, Correct Action: {correct_action}, Reward: {reward}")

        # 更新索引，进入下一个状态
        self.current_index += 1

        # 检查是否已达到最后一个状态
        if self.current_index >= len(self.X):
            done = True
            next_state = self.X[-1]  # 保持最后一个状态，防止 None 作为 next_state
        else:
            done = False
            next_state = self.X[self.current_index]

        return next_state, reward, done

    def get_rewards(self):
        """返回所有记录的奖励"""
        return self.rewards