import os
import pandas as pd
import numpy as np
import glob
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
import torch.optim as optim
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

# 下载必要的NLTK资源
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')


def load_isot_dataset(data_dir):
    """
    加载ISOT数据集
    :param data_dir: ISOT数据集目录
    :return: 包含文本和标签的DataFrame
    """
    fake_path = os.path.join(data_dir, 'Fake.csv')
    true_path = os.path.join(data_dir, 'True.csv')
    
    if not os.path.exists(fake_path) or not os.path.exists(true_path):
        raise FileNotFoundError(f'ISOT数据集文件不存在')
    
    # 加载假新闻和真实新闻
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)
    
    # 添加标签列
    fake_df['label'] = 1  # 假新闻
    true_df['label'] = 0  # 真实新闻
    
    # 合并数据集
    df = pd.concat([fake_df, true_df], ignore_index=True)
    
    # 合并title和text作为主要文本内容
    df['text'] = df['title'] + ' ' + df['text']
    
    print(f'ISOT数据集加载完成: {len(df)}条记录')
    print(f'假新闻: {len(fake_df)}条, 真实新闻: {len(true_df)}条')
    
    return df


def load_recovery_dataset(data_dir):
    """
    加载ReCOVery数据集
    :param data_dir: ReCOVery数据集目录
    :return: 包含文本和标签的DataFrame
    """
    news_path = os.path.join(data_dir, 'recovery-news-data.csv')
    
    if not os.path.exists(news_path):
        raise FileNotFoundError(f'ReCOVery数据集文件不存在')
    
    # 加载数据
    df = pd.read_csv(news_path)
    
    # 将reliability分数转换为二分类标签
    # reliability >= 0.5 为真实新闻(0), < 0.5 为假新闻(1)
    df['label'] = (df['reliability'] < 0.5).astype(int)
    
    # 合并title和body_text作为主要文本内容
    df['text'] = df['title'].fillna('') + ' ' + df['body_text'].fillna('')
    
    # 移除缺失值
    df = df.dropna(subset=['text'])
    
    print(f'ReCOVery数据集加载完成: {len(df)}条记录')
    print(f'假新闻: {(df["label"]==1).sum()}条, 真实新闻: {(df["label"]==0).sum()}条')
    
    return df


def load_coaid_dataset(data_dir):
    """
    加载CoAID数据集
    :param data_dir: CoAID数据集目录
    :return: 包含文本和标签的DataFrame
    """
    coaid_master = os.path.join(data_dir, 'CoAID-master')
    
    if not os.path.exists(coaid_master):
        raise FileNotFoundError(f'CoAID数据集目录不存在')
    
    # 获取所有日期文件夹
    date_folders = [f for f in os.listdir(coaid_master) if os.path.isdir(os.path.join(coaid_master, f))]
    
    fake_dfs = []
    real_dfs = []
    
    for date_folder in date_folders:
        folder_path = os.path.join(coaid_master, date_folder)
        
        # 加载假新闻文件
        fake_files = glob.glob(os.path.join(folder_path, '*Fake*.csv'))
        for fake_file in fake_files:
            try:
                fake_df = pd.read_csv(fake_file)
                fake_df['label'] = 1  # 假新闻
                fake_dfs.append(fake_df)
            except Exception as e:
                print(f'加载假新闻文件失败 {fake_file}: {e}')
        
        # 加载真实新闻文件
        real_files = glob.glob(os.path.join(folder_path, '*Real*.csv'))
        for real_file in real_files:
            try:
                real_df = pd.read_csv(real_file)
                real_df['label'] = 0  # 真实新闻
                real_dfs.append(real_df)
            except Exception as e:
                print(f'加载真实新闻文件失败 {real_file}: {e}')
    
    # 合并所有假新闻和真实新闻
    if fake_dfs:
        all_fake = pd.concat(fake_dfs, ignore_index=True)
    else:
        all_fake = pd.DataFrame()
    
    if real_dfs:
        all_real = pd.concat(real_dfs, ignore_index=True)
    else:
        all_real = pd.DataFrame()
    
    # 合并数据集
    df = pd.concat([all_fake, all_real], ignore_index=True)
    
    # 使用title作为主要文本内容
    if 'title' in df.columns:
        df['text'] = df['title'].fillna('')
    else:
        df['text'] = ''
    
    # 移除缺失值
    df = df.dropna(subset=['text'])
    df = df[df['text'].str.strip() != '']
    
    print(f'CoAID数据集加载完成: {len(df)}条记录')
    print(f'假新闻: {len(all_fake)}条, 真实新闻: {len(all_real)}条')
    
    return df


def load_all_datasets(data_dir):
    """
    加载所有数据集
    :param data_dir: 数据文件夹路径
    :return: 数据集字典
    """
    datasets = {}
    
    # 加载ISOT数据集
    isot_dir = os.path.join(data_dir, 'ISOT')
    if os.path.exists(isot_dir):
        try:
            datasets['ISOT'] = load_isot_dataset(isot_dir)
        except Exception as e:
            print(f'加载ISOT数据集失败: {e}')
    
    # 加载ReCOVery数据集
    recovery_dir = os.path.join(data_dir, 'ReCOVery')
    if os.path.exists(recovery_dir):
        try:
            datasets['ReCOVery'] = load_recovery_dataset(recovery_dir)
        except Exception as e:
            print(f'加载ReCOVery数据集失败: {e}')
    
    # 加载CoAID数据集
    coaid_dir = os.path.join(data_dir, 'CoAID')
    if os.path.exists(coaid_dir):
        try:
            datasets['CoAID'] = load_coaid_dataset(coaid_dir)
        except Exception as e:
            print(f'加载CoAID数据集失败: {e}')
    
    if not datasets:
        print('警告: 没有找到任何数据集')
    
    return datasets


class TextPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
    
    def preprocess_text(self, text):
        """
        预处理文本
        :param text: 原始文本
        :return: 预处理后的文本
        """
        if pd.isna(text) or text == '':
            return ''
        
        # 转换为字符串
        text = str(text)
        
        # 转换为小写
        text = text.lower()
        
        # 移除URL
        text = re.sub(r'http\S+|www\S+', '', text)
        
        # 移除特殊字符和数字
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # 移除多余的空格
        text = re.sub(r'\s+', ' ', text).strip()
        
        # 分词
        words = text.split()
        
        # 移除停用词并进行词形还原
        words = [self.lemmatizer.lemmatize(word) for word in words if word not in self.stop_words and len(word) > 1]
        
        # 重新组合为文本
        return ' '.join(words)


class FakeNewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # 分词和编码
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }


def prepare_data(df, tokenizer, max_length=512, test_size=0.2):
    """
    准备数据
    :param df: 数据集
    :param tokenizer: 分词器
    :param max_length: 最大序列长度
    :param test_size: 测试集比例
    :return: 训练集、验证集和测试集的数据加载器
    """
    # 预处理文本
    print('预处理文本...')
    preprocessor = TextPreprocessor()
    df['processed_text'] = df['text'].apply(preprocessor.preprocess_text)
    
    # 移除空文本
    df = df[df['processed_text'].str.strip() != '']
    df = df.dropna(subset=['processed_text'])
    
    print(f'预处理后剩余记录: {len(df)}条')
    
    # 准备数据
    texts = df['processed_text'].tolist()
    labels = df['label'].tolist()
    
    # 分割数据
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, labels, test_size=test_size, random_state=42, stratify=labels
    )
    
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        train_texts, train_labels, test_size=0.1, random_state=42, stratify=train_labels
    )
    
    print(f'训练集: {len(train_texts)}条, 验证集: {len(val_texts)}条, 测试集: {len(test_texts)}条')
    
    # 创建数据集
    train_dataset = FakeNewsDataset(train_texts, train_labels, tokenizer, max_length)
    val_dataset = FakeNewsDataset(val_texts, val_labels, tokenizer, max_length)
    test_dataset = FakeNewsDataset(test_texts, test_labels, tokenizer, max_length)
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    return train_loader, val_loader, test_loader


class SDC_ABiLSTM(nn.Module):
    def __init__(self, embedding_dim=768, hidden_dim=256, num_classes=2, dropout=0.3):
        super(SDC_ABiLSTM, self).__init__()
        
        # 加载预训练模型作为嵌入层
        self.bert = AutoModel.from_pretrained('bert-base-uncased')
        
        # BiLSTM层
        self.bilstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
            dropout=dropout
        )
        
        # 注意力机制
        self.attention = nn.Sequential(
            nn.Linear(2 * hidden_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 1)
        )
        
        # 分类层
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden_dim, num_classes)
    
    def forward(self, input_ids, attention_mask):
        # 获取BERT嵌入
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        embeddings = outputs.last_hidden_state  # [batch_size, seq_len, embedding_dim]
        
        # BiLSTM处理
        lstm_output, _ = self.bilstm(embeddings)
        # lstm_output: [batch_size, seq_len, 2*hidden_dim]
        
        # 注意力计算
        attention_scores = self.attention(lstm_output)
        attention_weights = F.softmax(attention_scores, dim=1)
        # attention_weights: [batch_size, seq_len, 1]
        
        # 加权求和
        context_vector = torch.bmm(attention_weights.transpose(1, 2), lstm_output)
        context_vector = context_vector.squeeze(1)  # [batch_size, 2*hidden_dim]
        
        # 分类
        context_vector = self.dropout(context_vector)
        logits = self.fc(context_vector)
        
        return logits, attention_weights


def train_model(model, train_loader, val_loader, epochs=20, learning_rate=0.001, device='cuda'):
    """
    训练模型
    :param model: 模型
    :param train_loader: 训练数据加载器
    :param val_loader: 验证数据加载器
    :param epochs: 训练轮数
    :param learning_rate: 学习率
    :param device: 设备
    :return: 训练历史
    """
    # 移至设备
    model.to(device)
    
    # 优化器和损失函数
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    
    # 训练历史
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': []
    }
    
    best_val_acc = 0.0
    best_model_path = 'best_model.pth'
    
    for epoch in range(epochs):
        # 训练
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch in tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            # 清零梯度
            optimizer.zero_grad()
            
            # 前向传播
            logits, _ = model(input_ids, attention_mask)
            
            # 计算损失
            loss = criterion(logits, labels)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            # 计算准确率
            train_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
        
        # 验证
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['label'].to(device)
                
                # 前向传播
                logits, _ = model(input_ids, attention_mask)
                
                # 计算损失
                loss = criterion(logits, labels)
                val_loss += loss.item()
                
                # 计算准确率
                _, predicted = torch.max(logits, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        # 计算平均损失和准确率
        train_loss /= len(train_loader)
        train_acc = train_correct / train_total
        val_loss /= len(val_loader)
        val_acc = val_correct / val_total
        
        # 保存历史
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        # 打印结果
        print(f'Epoch {epoch+1}/{epochs}')
        print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}')
        print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')
        print('-' * 50)
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f'保存最佳模型，验证准确率: {best_val_acc:.4f}')
    
    return history


def evaluate_model(model, test_loader, device='cuda'):
    """
    评估模型
    :param model: 模型
    :param test_loader: 测试数据加载器
    :param device: 设备
    :return: 评估指标
    """
    model.to(device)
    model.eval()
    
    y_true = []
    y_pred = []
    y_prob = []
    
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            # 前向传播
            logits, _ = model(input_ids, attention_mask)
            
            # 计算概率
            prob = F.softmax(logits, dim=1)
            
            # 获取预测
            _, predicted = torch.max(logits, 1)
            
            # 收集结果
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())
            y_prob.extend(prob.cpu().numpy()[:, 1])
    
    # 计算评估指标
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='binary'),
        'recall': recall_score(y_true, y_pred, average='binary'),
        'f1': f1_score(y_true, y_pred, average='binary'),
        'roc_auc': roc_auc_score(y_true, y_prob),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
    }
    
    return metrics


def save_results(metrics, dataset_name, output_file):
    """
    保存结果到txt文件
    :param metrics: 评估指标
    :param dataset_name: 数据集名称
    :param output_file: 输出文件路径
    """
    with open(output_file, 'a', encoding='utf-8') as f:
        f.write(f'\n=== 数据集: {dataset_name} ===\n')
        f.write(f'\n性能指标:\n')
        for metric, value in metrics.items():
            if metric != 'confusion_matrix':
                f.write(f'{metric}: {value:.4f}\n')
        
        # 保存混淆矩阵
        if 'confusion_matrix' in metrics:
            f.write(f'\n混淆矩阵:\n')
            cm = metrics['confusion_matrix']
            f.write(f'                预测真实    预测假新闻\n')
            f.write(f'真实新闻        {cm[0][0]:<6}        {cm[0][1]:<6}\n')
            f.write(f'假新闻        {cm[1][0]:<6}        {cm[1][1]:<6}\n')
        f.write('\n')
    
    print(f'结果已保存到 {output_file}')


def print_metrics(metrics, dataset_name):
    """
    打印评估指标
    :param metrics: 评估指标
    :param dataset_name: 数据集名称
    """
    print(f'\n=== 数据集: {dataset_name} ===')
    print('\n性能指标:')
    for metric, value in metrics.items():
        if metric != 'confusion_matrix':
            print(f'{metric}: {value:.4f}')
    
    # 打印混淆矩阵
    if 'confusion_matrix' in metrics:
        print('\n混淆矩阵:')
        cm = metrics['confusion_matrix']
        print('                预测真实    预测假新闻')
        print(f'真实新闻        {cm[0][0]:<6}        {cm[0][1]:<6}')
        print(f'假新闻        {cm[1][0]:<6}        {cm[1][1]:<6}')


def main():
    """
    主函数
    """
    # 配置
    data_dir = 'data'  # 数据文件夹路径
    output_file = 'results.txt'  # 结果输出文件
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    
    # 清空结果文件
    if os.path.exists(output_file):
        os.remove(output_file)
    
    # 加载分词器
    print('\n加载分词器...')
    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    
    # 加载数据集
    print('\n加载数据集...')
    datasets = load_all_datasets(data_dir)
    
    if not datasets:
        print('没有找到数据集')
        return
    
    # 对每个数据集进行处理
    for dataset_name, df in datasets.items():
        print(f'\n处理数据集: {dataset_name}')
        print('=' * 60)
        
        try:
            # 准备数据
            train_loader, val_loader, test_loader = prepare_data(
                df, tokenizer, max_length=512
            )
            
            # 初始化模型
            print('\n初始化模型...')
            model = SDC_ABiLSTM()
            
            # 训练模型
            print('\n训练模型...')
            history = train_model(
                model, train_loader, val_loader, epochs=20, device=device
            )
            
            # 加载最佳模型
            print('\n加载最佳模型...')
            model.load_state_dict(torch.load('best_model.pth'))
            
            # 评估模型
            print('\n评估模型...')
            metrics = evaluate_model(model, test_loader, device=device)
            
            # 打印结果
            print_metrics(metrics, dataset_name)
            
            # 保存结果
            save_results(metrics, dataset_name, output_file)
            
        except Exception as e:
            print(f'处理数据集 {dataset_name} 时出错: {e}')
            import traceback
            traceback.print_exc()
            continue
    
    print('\n' + '=' * 60)
    print('所有数据集处理完成！')
    print(f'结果已保存到 {output_file}')


if __name__ == '__main__':
    main()
