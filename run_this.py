import matplotlib.pyplot as plt
import torch

from RL_brain import DQN
from text_env import TextEnv
from data_preprocessing import DataPreprocessor


# =====================================================
# 计算准确率（不更新 epsilon）
# =====================================================
def calculate_accuracy(env, model, preprocessor):
    correct = 0
    total = 0
    detailed_outputs = []

    state = env.reset()
    done = False

    while not done:
        text = state

        # 读取对应 preprocessed_dir 下的 BERT 向量
        bert_vector = preprocessor.get_bert_vector(text)
        bert_vector = torch.tensor(
            bert_vector, dtype=torch.float32
        ).unsqueeze(0)

        action = model.choose_action(
            text, bert_vector, update_epsilon=False
        )

        next_state, reward, done = env.step(action)

        # 注意 current_index 已经 +1，因此用 -1
        if action == env.y[env.current_index - 1]:
            correct += 1

        total += 1
        detailed_outputs.append((text, action, reward))

        state = next_state

    accuracy = correct / total if total > 0 else 0
    return accuracy, detailed_outputs


# =====================================================
# 1. 路径配置（训练 / 测试完全隔离）
# =====================================================
train_label_file = 'F:/RLcode/DQN/train_error_label.xlsx'
train_text_dir = 'F:/RLcode/DQN/missed_txt_file_con'
train_preprocessed_dir = 'F:/RLcode/DQN/preprocessed-dir'

test_label_file = 'F:/RLcode/DQN/error_lable1.xlsx'
test_text_dir = 'F:/RLcode/DQN/cluster'
test_preprocessed_dir = 'F:/RLcode/DQN/preprocessed2'


# =====================================================
# 2. 数据预处理器（关键：目录不同）
# =====================================================
train_preprocessor = DataPreprocessor(
    text_dir=train_text_dir,
    label_file=train_label_file,
    preprocessed_dir=train_preprocessed_dir
)

test_preprocessor = DataPreprocessor(
    text_dir=test_text_dir,
    label_file=test_label_file,
    preprocessed_dir=test_preprocessed_dir
)


# =====================================================
# 3. 加载训练数据
# =====================================================
print("正在加载训练数据...")
train_texts = train_preprocessor.load_data()

train_X = [text for text, bert_vector, label in train_texts]
train_y = [label for text, bert_vector, label in train_texts]

train_env = TextEnv(train_X, train_y)


# =====================================================
# 4. 加载测试数据
# =====================================================
print("正在加载测试数据...")
test_texts = test_preprocessor.load_data()

test_X = [text for text, bert_vector, label in test_texts]
test_y = [label for text, bert_vector, label in test_texts]

test_env = TextEnv(test_X, test_y)


# =====================================================
# 5. 初始化 DQN
# =====================================================
print("Initializing DQN model...")

input_dim = 768
output_dim = 10
buffer_capacity = 10000
batch_size = 64

dqn = DQN(
    input_dim,
    output_dim,
    buffer_capacity=buffer_capacity,
    batch_size=batch_size
)


# =====================================================
# 6. 训练循环
# =====================================================
num_epochs = 15

all_rewards = []
all_losses = []
all_accuracies = []

for epoch in range(num_epochs):
    state = train_env.reset()
    done = False

    epoch_rewards = []
    epoch_losses = []

    print(f"\n====== 第 {epoch + 1} 轮训练开始 ======")

    while not done:
        text = state

        bert_vector = train_preprocessor.get_bert_vector(text)
        bert_vector = torch.tensor(
            bert_vector, dtype=torch.float32
        ).unsqueeze(0)

        action = dqn.choose_action(text, bert_vector)

        next_state, reward, done = train_env.step(action)

        if next_state is not None:
            next_bert_vector = train_preprocessor.get_bert_vector(next_state)
            next_bert_vector = torch.tensor(
                next_bert_vector, dtype=torch.float32
            ).unsqueeze(0)

            dqn.buffer.push(
                text,
                bert_vector,
                action,
                reward,
                next_state,
                next_bert_vector,
                done
            )

        loss = dqn.train_step()
        epoch_losses.append(loss)

        epoch_rewards.append(reward)
        state = next_state

    dqn.update_epsilon()

    all_rewards.append(sum(epoch_rewards))
    all_losses.append(
        sum(epoch_losses) / len(epoch_losses)
        if epoch_losses else 0
    )

    train_accuracy, _ = calculate_accuracy(
        train_env, dqn, train_preprocessor
    )
    all_accuracies.append(train_accuracy)

    print(
        f"第 {epoch + 1} 轮结束 | "
        f"总奖励: {sum(epoch_rewards)} | "
        f"平均损失: {all_losses[-1]:.4f} | "
        f"训练集准确率: {train_accuracy:.4f}"
    )


# =====================================================
# 7. 更新目标网络
# =====================================================
dqn.update_target_network()


# =====================================================
# 8. 测试阶段（严格独立）
# =====================================================
print("\n训练完成，正在评估测试集...")

test_accuracy, test_outputs = calculate_accuracy(
    test_env, dqn, test_preprocessor
)

print(f"最终测试准确率: {test_accuracy:.4f}")


# =====================================================
# 9. 绘制训练曲线
# =====================================================
plt.figure(figsize=(18, 5))

plt.subplot(1, 3, 1)
plt.plot(all_rewards)
plt.xlabel('Epoch')
plt.ylabel('Total Reward')
plt.title('Total Reward')

plt.subplot(1, 3, 2)
plt.plot(all_losses)
plt.xlabel('Epoch')
plt.ylabel('Average Loss')
plt.title('Average Loss')

plt.subplot(1, 3, 3)
plt.plot(all_accuracies)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training Accuracy')

plt.show()
