#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GAT + 对比学习子图推理模型
使用BGE生成实体初始embedding，通过GAT进行图结构学习，结合对比学习进行多跳推理
"""

import json
import csv
import ast
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sentence_transformers import SentenceTransformer
from collections import defaultdict
from typing import Dict, List, Tuple, Set, Optional
from tqdm import tqdm
import random

# 确保输出不被缓冲
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

# 配置
BASE_DIR = '/home/tomoyo/MedQA_cleaned/data/disease'
BGE_MODEL_PATH = f'{BASE_DIR}/main_model/BGE'
ENTITY2ID_FILE = f'{BASE_DIR}/entity2id.txt'
RELATION2ID_FILE = f'{BASE_DIR}/relation2id_chi.txt'
KG_FILE = f'{BASE_DIR}/kg_id.csv'

# 超参数
EMBEDDING_DIM = 512  # BGE模型的实际维度（会自动检测，这里设置默认值）
HIDDEN_DIM = 256
NUM_HEADS = 4
NUM_LAYERS = 2
DROPOUT = 0.1
LEARNING_RATE = 0.001
BATCH_SIZE = 8  # 每个样本独立处理，可以适当增大batch size
NUM_EPOCHS = 10
TEMPERATURE = 0.1  # InfoNCE温度参数
LAMBDA_CONTRASTIVE = 0.5  # 对比损失权重
MC_DROPOUT_SAMPLES = 10  # MC Dropout采样次数
UNCERTAINTY_THRESHOLD = 0.05  # 不确定性阈值，超过此值认为预测不可靠
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 全局变量
_bge_model = None
_entity_embeddings = None
_relation_embeddings = None
_entity2id = None
_id2entity = None
_relation2id = None
_id2relation = None


def load_entity_mapping():
    """加载实体映射"""
    global _entity2id, _id2entity
    _entity2id = {}
    _id2entity = {}
    with open(ENTITY2ID_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 2:
                entity_name, entity_id = parts[0], int(parts[1])
                _entity2id[entity_name] = entity_id
                _id2entity[entity_id] = entity_name
    return _entity2id, _id2entity


def load_relation_mapping():
    """加载关系映射"""
    global _relation2id, _id2relation
    _relation2id = {}
    _id2relation = {}
    with open(RELATION2ID_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 2:
                relation_name, relation_id = parts[0], int(parts[1])
                _relation2id[relation_name] = relation_id
                _id2relation[relation_id] = relation_name
    return _relation2id, _id2relation


def load_kg():
    """加载知识图谱"""
    kg = defaultdict(list)
    with open(KG_FILE, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) == 3:
                head_id, relation_id, tail_id = map(int, row)
                kg[head_id].append((relation_id, tail_id))
    return dict(kg)


def init_bge_model():
    """初始化BGE模型"""
    global _bge_model
    if _bge_model is None:
        print("加载BGE模型...")
        _bge_model = SentenceTransformer(BGE_MODEL_PATH)
        _bge_model.eval()
    return _bge_model


def generate_entity_embeddings():
    """使用BGE生成所有实体的初始embedding"""
    global _entity_embeddings, _id2entity
    if _entity_embeddings is not None:
        return _entity_embeddings
    
    print("生成实体初始embedding...")
    init_bge_model()
    
    # 检测BGE模型的输出维度
    test_emb = _bge_model.encode(['测试'], convert_to_numpy=True)
    actual_embedding_dim = test_emb.shape[1]
    print(f"检测到BGE模型embedding维度: {actual_embedding_dim}")
    
    entity_texts = []
    entity_ids = []
    for entity_id, entity_name in _id2entity.items():
        entity_texts.append(entity_name)
        entity_ids.append(entity_id)
    
    # 批量编码
    with torch.no_grad():
        embeddings = _bge_model.encode(entity_texts, convert_to_numpy=True, normalize_embeddings=True)
    
    # 构建映射（使用实际检测到的维度）
    max_id = max(entity_ids)
    _entity_embeddings = np.zeros((max_id + 1, actual_embedding_dim))
    for i, entity_id in enumerate(entity_ids):
        _entity_embeddings[entity_id] = embeddings[i]
    
    print(f"生成了 {len(entity_ids)} 个实体的embedding")
    return _entity_embeddings


def generate_relation_embeddings():
    """使用BGE生成所有关系的初始embedding"""
    global _relation_embeddings, _id2relation
    if _relation_embeddings is not None:
        return _relation_embeddings
    
    print("生成关系初始embedding...")
    init_bge_model()
    
    # 检测BGE模型的输出维度
    test_emb = _bge_model.encode(['测试'], convert_to_numpy=True)
    actual_embedding_dim = test_emb.shape[1]
    
    relation_texts = []
    relation_ids = []
    for relation_id, relation_name in _id2relation.items():
        relation_texts.append(relation_name)
        relation_ids.append(relation_id)
    
    # 批量编码
    with torch.no_grad():
        embeddings = _bge_model.encode(relation_texts, convert_to_numpy=True, normalize_embeddings=True)
    
    # 构建映射
    max_id = max(relation_ids) if relation_ids else 0
    _relation_embeddings = np.zeros((max_id + 1, actual_embedding_dim))
    for i, relation_id in enumerate(relation_ids):
        _relation_embeddings[relation_id] = embeddings[i]
    
    print(f"生成了 {len(relation_ids)} 个关系的embedding")
    return _relation_embeddings


class GATLayer(nn.Module):
    """图注意力网络层（融合关系嵌入：实体+关系相加）"""
    def __init__(self, in_dim, out_dim, num_heads, dropout=0.1, relation_dim=None):
        super(GATLayer, self).__init__()
        self.num_heads = num_heads
        self.out_dim = out_dim
        self.head_dim = out_dim // num_heads
        self.relation_dim = relation_dim
        
        # 实体线性变换层
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        
        # 关系线性变换层（如果提供关系嵌入）
        if relation_dim is not None:
            self.W_r = nn.Linear(relation_dim, out_dim, bias=False)
        else:
            self.W_r = None
        
        # 注意力参数（实体i + 实体j，关系信息通过相加融合到实体j中）
        self.a = nn.Parameter(torch.empty(size=(2 * self.head_dim, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)
        
    def forward(self, h, adj, relation_embeddings=None, relation_matrix=None):
        """
        h: [N, in_dim] 节点特征
        adj: [N, N] 邻接矩阵
        relation_embeddings: [max_relation_id+1, relation_dim] 关系嵌入矩阵
        relation_matrix: [N, N] 关系ID矩阵（如果adj[i,j]>0，则relation_matrix[i,j]是关系ID，否则为-1）
        """
        N = h.size(0)
        Wh = self.W(h)  # [N, out_dim]
        Wh = Wh.view(N, self.num_heads, self.head_dim)  # [N, num_heads, head_dim]
        
        # 如果有关系嵌入，将关系信息融合到邻居节点特征中
        if relation_embeddings is not None and relation_matrix is not None and self.W_r is not None:
            # 获取关系嵌入并投影
            relation_ids = relation_matrix.long()  # [N, N]
            max_rel_id = relation_embeddings.size(0) - 1
            relation_ids_clamped = torch.clamp(relation_ids, 0, max_rel_id)  # 防止越界
            
            # 获取关系嵌入：relation_embeddings[relation_ids_clamped]
            # relation_embeddings: [max_rel_id+1, relation_dim]
            # relation_ids_clamped: [N, N]
            # rel_emb: [N, N, relation_dim]
            rel_emb = relation_embeddings[relation_ids_clamped]  # [N, N, relation_dim]
            
            # 投影关系嵌入到out_dim
            # rel_emb: [N, N, relation_dim]
            # self.W_r: Linear(relation_dim, out_dim)
            # Wr: [N, N, out_dim]
            Wr = self.W_r(rel_emb)  # [N, N, out_dim]
            
            # Reshape为多头格式
            # 确保Wr的总元素数正确
            expected_elements = N * N * self.out_dim
            if Wr.numel() != expected_elements:
                raise RuntimeError(f"Wr element count mismatch: expected {expected_elements} elements "
                                 f"(shape [{N}, {N}, {self.out_dim}]), got {Wr.numel()} elements "
                                 f"(shape {Wr.shape}). rel_emb shape: {rel_emb.shape}, "
                                 f"relation_embeddings shape: {relation_embeddings.shape}, "
                                 f"relation_matrix shape: {relation_matrix.shape}")
            
            Wr = Wr.view(N, N, self.num_heads, self.head_dim)  # [N, N, num_heads, head_dim]
            
            # 将关系嵌入加到邻居节点特征上：Wh_j + Wr_ij
            # Wh: [N, num_heads, head_dim]
            # Wr: [N, N, num_heads, head_dim]
            Wh_with_relation = Wh.unsqueeze(0).expand(N, -1, -1, -1)  # [N, N, num_heads, head_dim]
            Wh_with_relation = Wh_with_relation + Wr  # [N, N, num_heads, head_dim]（关系信息融合到邻居）
        else:
            # 没有关系信息
            Wh_with_relation = Wh.unsqueeze(0).expand(N, -1, -1, -1)  # [N, N, num_heads, head_dim]
        
        # 构建注意力输入：实体i + (实体j + 关系ij)
        Wh1 = Wh.unsqueeze(1)  # [N, 1, num_heads, head_dim]
        Wh1_expanded = Wh1.expand(-1, N, -1, -1)  # [N, N, num_heads, head_dim]
        a_input = torch.cat([Wh1_expanded, Wh_with_relation], dim=-1)  # [N, N, num_heads, 2*head_dim]
        
        # 计算注意力分数 - 为每个头分别计算
        e = torch.zeros(N, N, self.num_heads, device=h.device, dtype=h.dtype)
        for head in range(self.num_heads):
            a_input_head = a_input[:, :, head, :]  # [N, N, 2*head_dim]
            e_head = torch.matmul(a_input_head, self.a).squeeze(-1)  # [N, N]
            e[:, :, head] = e_head
        
        e = self.leaky_relu(e)  # [N, N, num_heads]
        
        # 应用邻接矩阵掩码
        adj_expanded = adj.unsqueeze(-1).expand(-1, -1, self.num_heads)  # [N, N, num_heads]
        attention = torch.where(adj_expanded > 0, e, torch.tensor(-9e15, device=h.device, dtype=e.dtype))
        attention = F.softmax(attention, dim=1)  # [N, N, num_heads]
        attention = self.dropout(attention)
        
        # 聚合邻居信息（已经融合了关系信息）
        h_prime = torch.zeros(N, self.num_heads, self.head_dim, device=h.device, dtype=h.dtype)
        for head in range(self.num_heads):
            att_head = attention[:, :, head]  # [N, N]
            wh_with_rel_head = Wh_with_relation[:, :, head, :]  # [N, N, head_dim]（已融合关系）
            h_prime[:, head, :] = torch.sum(att_head.unsqueeze(-1) * wh_with_rel_head, dim=1)  # [N, head_dim]
        
        # 拼接多头输出
        h_prime = h_prime.view(N, self.out_dim)  # [N, out_dim]
        
        return h_prime


class QuestionEncoder(nn.Module):
    """问题编码器"""
    def __init__(self, embedding_dim, hidden_dim):
        super(QuestionEncoder, self).__init__()
        self.linear1 = nn.Linear(embedding_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(DROPOUT)
        
    def forward(self, q_emb):
        """q_emb: [batch_size, embedding_dim]"""
        h = F.relu(self.linear1(q_emb))
        h = self.dropout(h)
        h = self.linear2(h)
        return h


class AnchorFunction(nn.Module):
    """Anchor函数：结合问题和当前节点状态"""
    def __init__(self, hidden_dim):
        super(AnchorFunction, self).__init__()
        self.linear = nn.Linear(hidden_dim * 2, hidden_dim)
        
    def forward(self, v_q, h_node):
        """
        v_q: [batch_size, hidden_dim] 问题嵌入
        h_node: [batch_size, hidden_dim] 当前节点嵌入
        """
        combined = torch.cat([v_q, h_node], dim=-1)
        return F.relu(self.linear(combined))


class GATContrastiveReasoning(nn.Module):
    """GAT + 对比学习推理模型（融合关系嵌入）"""
    def __init__(self, embedding_dim, hidden_dim, num_heads, num_layers, relation_dim=None):
        super(GATContrastiveReasoning, self).__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.relation_dim = relation_dim
        
        # 实体embedding投影层
        self.entity_proj = nn.Linear(embedding_dim, hidden_dim)
        
        # GAT层（支持关系嵌入）
        self.gat_layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = hidden_dim if i == 0 else hidden_dim
            self.gat_layers.append(GATLayer(in_dim, hidden_dim, num_heads, DROPOUT, relation_dim=relation_dim))
        
        # 问题编码器
        self.question_encoder = QuestionEncoder(embedding_dim, hidden_dim)
        
        # Anchor函数
        self.anchor_func = AnchorFunction(hidden_dim)
        
    def forward(self, entity_embeddings, adj_matrix, question_emb, topic_entity_idx, 
                relation_embeddings=None, relation_matrix=None):
        """
        entity_embeddings: [N, embedding_dim] 实体初始embedding
        adj_matrix: [N, N] 邻接矩阵
        question_emb: [batch_size, embedding_dim] 问题embedding
        topic_entity_idx: [batch_size] 主题实体在子图中的索引
        relation_embeddings: [max_relation_id+1, relation_dim] 关系嵌入矩阵（可选）
        relation_matrix: [N, N] 关系ID矩阵（可选）
        """
        batch_size = question_emb.size(0)
        N = entity_embeddings.size(0)
        
        # 验证输入维度
        if adj_matrix.shape != (N, N):
            raise RuntimeError(f"adj_matrix shape mismatch: expected [{N}, {N}], "
                             f"got {adj_matrix.shape}. entity_embeddings shape: {entity_embeddings.shape}")
        if relation_matrix is not None and relation_matrix.shape != (N, N):
            raise RuntimeError(f"relation_matrix shape mismatch: expected [{N}, {N}], "
                             f"got {relation_matrix.shape}. adj_matrix shape: {adj_matrix.shape}, "
                             f"entity_embeddings shape: {entity_embeddings.shape}")
        if relation_embeddings is not None and relation_embeddings.dim() != 2:
            raise RuntimeError(f"relation_embeddings should be 2D [max_rel_id+1, relation_dim], "
                             f"got shape {relation_embeddings.shape}")
        
        # 投影实体embedding
        h = self.entity_proj(entity_embeddings)  # [N, hidden_dim]
        
        # GAT编码（融合关系嵌入）
        for gat_layer in self.gat_layers:
            h = gat_layer(h, adj_matrix, relation_embeddings, relation_matrix)
            h = F.relu(h)
        
        # 获取主题实体表示
        topic_embeddings = h[topic_entity_idx]  # [batch_size, hidden_dim]
        
        # 编码问题
        v_q = self.question_encoder(question_emb)  # [batch_size, hidden_dim]
        
        # 生成所有节点的最终表示
        node_embeddings = h  # [N, hidden_dim]
        
        return node_embeddings, v_q, topic_embeddings


class MedKGQADataset(Dataset):
    """医疗知识图谱问答数据集"""
    def __init__(self, json_file, entity_embeddings, entity2id, id2entity, relation2id, id2relation, kg, use_hard_negatives=False):
        with open(json_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        self.entity_embeddings = entity_embeddings
        self.entity2id = entity2id
        self.id2entity = id2entity
        self.relation2id = relation2id
        self.id2relation = id2relation
        self.kg = kg
        self.use_hard_negatives = use_hard_negatives
        
        # 加载原始JSON文件获取正确路径
        original_file = json_file.replace('_with_negatives', '')
        if os.path.exists(original_file):
            with open(original_file, 'r', encoding='utf-8') as f:
                self.original_data = {item['question_id']: item for item in json.load(f)}
        else:
            self.original_data = {}
        
        # 初始化BGE模型用于问题编码
        init_bge_model()
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        question = item['question']
        question_id = item['question_id']
        topic_entity_id = int(item['topic_entity_id'])
        answer_ids = [int(aid) for aid in item['answer_ids']] if isinstance(item['answer_ids'], list) else [int(item['answer_ids'])]
        
        # 解析路径构建子图（包含关系信息）
        paths_str = item.get('paths', '[]')
        subgraph_entities, graph_data = self._build_subgraph(paths_str, topic_entity_id)
        adj_matrix, relation_matrix, topic_idx = graph_data
        
        # 获取负样本（使用hard_negative_samples）
        if self.use_hard_negatives:
            negative_samples = item.get('hard_negative_samples', [])
        else:
            negative_samples = item.get('simple_negative_samples', [])
        if not isinstance(negative_samples, list):
            negative_samples = []
        
        # 编码问题
        with torch.no_grad():
            question_emb = _bge_model.encode([question], convert_to_numpy=True, normalize_embeddings=True)[0]
        
        # 获取正确路径（从原始数据）
        correct_paths = self._parse_correct_paths(question_id)
        
        return {
            'question': question,
            'question_id': question_id,
            'question_emb': question_emb,
            'topic_entity_id': topic_entity_id,
            'answer_ids': answer_ids,
            'subgraph_entities': subgraph_entities,
            'adj_matrix': adj_matrix,
            'relation_matrix': relation_matrix,
            'topic_idx': topic_idx,
            'negative_samples': negative_samples,
            'correct_paths': correct_paths
        }
    
    def _parse_correct_paths(self, question_id):
        """解析正确路径（从原始JSON的paths字段）"""
        if question_id not in self.original_data:
            return []
        
        item = self.original_data[question_id]
        paths_str = item.get('paths', '[]')
        
        try:
            paths = ast.literal_eval(paths_str)
            correct_paths = []
            for path in paths:
                if isinstance(path, str):
                    path = ast.literal_eval(path)
                # 提取实体ID序列
                entity_ids = []
                for i in range(0, len(path), 2):  # 每隔一个取实体（跳过关系）
                    entity_name = path[i]
                    if entity_name in self.entity2id:
                        entity_ids.append(self.entity2id[entity_name])
                if entity_ids:
                    correct_paths.append(entity_ids)
            return correct_paths
        except:
            return []
    
    def _build_subgraph(self, paths_str, topic_entity_id):
        """从路径字符串构建子图（包含关系信息）"""
        try:
            paths = ast.literal_eval(paths_str)
        except:
            paths = []
        
        # 收集所有实体和边（包含关系）
        entities = set([topic_entity_id])
        edges = []  # [(head_id, relation_id, tail_id), ...]
        
        for path_str in paths:
            if isinstance(path_str, str):
                # 解析 "(head,rel,tail);(head,rel,tail)" 格式
                for triple_str in path_str.split(';'):
                    triple_str = triple_str.strip().strip('()')
                    parts = triple_str.split(',')
                    if len(parts) == 3:
                        h, r, t = map(int, parts)
                        entities.add(h)
                        entities.add(t)
                        edges.append((h, r, t))
        
        # 构建实体索引映射
        entity_list = sorted(list(entities))
        entity_to_idx = {eid: idx for idx, eid in enumerate(entity_list)}
        
        # 构建邻接矩阵和关系矩阵
        N = len(entity_list)
        adj_matrix = np.zeros((N, N), dtype=np.float32)
        relation_matrix = np.full((N, N), -1, dtype=np.int32)  # -1表示没有关系
        
        for h, r, t in edges:
            if h in entity_to_idx and t in entity_to_idx:
                idx_h = entity_to_idx[h]
                idx_t = entity_to_idx[t]
                adj_matrix[idx_h][idx_t] = 1.0
                adj_matrix[idx_t][idx_h] = 1.0  # 无向图
                # 存储关系ID（如果有多个关系，保留第一个）
                if relation_matrix[idx_h][idx_t] == -1:
                    relation_matrix[idx_h][idx_t] = r
                    relation_matrix[idx_t][idx_h] = r  # 无向图，双向关系
        
        # 获取主题实体在子图中的索引
        topic_idx = entity_to_idx.get(topic_entity_id, 0)
        
        return entity_list, (adj_matrix, relation_matrix, topic_idx)


def collate_fn(batch):
    """批处理函数（每个样本独立处理，不合并子图，不padding）"""
    batch_size = len(batch)
    
    # 初始化batch数据
    question_embs = []
    topic_indices = []
    answer_ids_list = []
    subgraph_entity_lists = []  # 每个样本的实体列表
    adj_matrices = []
    relation_matrices = []
    negative_samples_list = []
    questions = []
    question_ids = []
    
    for item in batch:
        questions.append(item['question'])
        question_ids.append(item['question_id'])
        question_embs.append(item['question_emb'])
        topic_indices.append(item['topic_idx'])
        answer_ids_list.append(item['answer_ids'])
        subgraph_entity_lists.append(item['subgraph_entities'])
        
        # 直接使用原始矩阵，不padding（每个样本独立处理）
        adj = item['adj_matrix']
        rel_matrix = item['relation_matrix']
        adj_matrices.append(adj)
        relation_matrices.append(rel_matrix)
        
        negative_samples_list.append(item['negative_samples'])
    
    # 每个样本保持独立的子图，不合并，不padding
    # 返回时，adj_matrix和relation_matrix是batch_size个独立的矩阵，每个都有自己的大小
    
    return {
        'questions': questions,
        'question_ids': question_ids,
        'question_embs': torch.FloatTensor(np.array(question_embs)),
        'topic_indices': torch.LongTensor(topic_indices),
        'answer_ids_list': answer_ids_list,
        'subgraph_entity_lists': subgraph_entity_lists,  # 每个样本的实体列表
        'adj_matrices': adj_matrices,  # 每个样本的邻接矩阵列表（不同大小）
        'relation_matrices': relation_matrices,  # 每个样本的关系矩阵列表（不同大小）
        'negative_samples_list': negative_samples_list
    }


def compute_contrastive_loss(anchor, positive, negatives, temperature=TEMPERATURE):
    """计算InfoNCE对比损失"""
    # anchor: [batch_size, hidden_dim]
    # positive: [batch_size, hidden_dim]
    # negatives: [batch_size, num_negatives, hidden_dim]
    
    batch_size = anchor.size(0)
    
    # 计算正样本相似度
    pos_sim = F.cosine_similarity(anchor, positive, dim=-1)  # [batch_size]
    
    # 计算负样本相似度
    num_negatives = negatives.size(1)
    anchor_expanded = anchor.unsqueeze(1).expand(-1, num_negatives, -1)  # [batch_size, num_negatives, hidden_dim]
    neg_sim = F.cosine_similarity(anchor_expanded, negatives, dim=-1)  # [batch_size, num_negatives]
    
    # InfoNCE损失
    pos_exp = torch.exp(pos_sim / temperature)  # [batch_size]
    neg_exp = torch.sum(torch.exp(neg_sim / temperature), dim=-1)  # [batch_size]
    
    loss = -torch.log(pos_exp / (pos_exp + neg_exp + 1e-8))
    return loss.mean()


def train_epoch(model, dataloader, optimizer, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    total_contrastive_loss = 0
    total_main_loss = 0
    
    # 清理GPU缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    for batch in dataloader:
        batch_size = len(batch['questions'])
        question_embs = batch['question_embs'].to(device)  # [batch_size, embedding_dim]
        topic_indices = batch['topic_indices']  # List of topic indices
        subgraph_entity_lists = batch['subgraph_entity_lists']  # List of entity lists
        adj_matrices = batch['adj_matrices']  # List of adj matrices
        relation_matrices = batch['relation_matrices']  # List of relation matrices
        answer_ids_list = batch['answer_ids_list']
        negative_samples_list = batch['negative_samples_list']
        
        # 获取关系embedding（全局）
        relation_embs = None
        if _relation_embeddings is not None:
            relation_embs = torch.FloatTensor(_relation_embeddings).to(device)
        
        # 为每个样本单独处理（每个样本在自己的子图上推理）
        contrastive_loss_list = []
        main_loss_list = []
        
        for i in range(batch_size):
            # 获取当前样本的数据
            entities = subgraph_entity_lists[i]
            adj_matrix = torch.FloatTensor(adj_matrices[i]).to(device)  # [N, N]
            relation_matrix = torch.LongTensor(relation_matrices[i]).to(device) if relation_matrices[i] is not None else None  # [N, N]
            topic_idx = topic_indices[i]
            question_emb = question_embs[i:i+1]  # [1, embedding_dim]
            answer_ids = answer_ids_list[i]
            negative_samples = negative_samples_list[i]
            
            # 获取当前样本的实体embedding
            entity_embs = []
            for eid in entities:
                entity_embs.append(_entity_embeddings[eid])
            entity_embs = torch.FloatTensor(np.array(entity_embs)).to(device)  # [N, embedding_dim]
            
            # 前向传播（在当前样本的子图上）
            node_embeddings, v_q, topic_embeddings = model(
                entity_embs, adj_matrix, question_emb, torch.tensor([topic_idx], device=device),
                relation_embeddings=relation_embs, relation_matrix=relation_matrix
            )
            # node_embeddings: [N, hidden_dim]
            # v_q: [1, hidden_dim]
            # topic_embeddings: [1, hidden_dim]
            
            # 计算对比损失
            anchor = model.anchor_func(v_q, topic_embeddings)  # [1, hidden_dim]
            if answer_ids:
                # 找到答案实体在子图中的索引
                answer_idx = None
                for idx, eid in enumerate(entities):
                    if eid in answer_ids:
                        answer_idx = idx
                        break
                
                if answer_idx is not None:
                    positive = node_embeddings[answer_idx:answer_idx+1]  # [1, hidden_dim]
                    
                    # 获取负样本（优先使用hard_negative_samples，如果没有则使用simple_negative_samples）
                    negative_ids = negative_samples[:50] if isinstance(negative_samples, list) and len(negative_samples) > 0 else []
                    negative_indices = []
                    for nid in negative_ids:
                        for idx, eid in enumerate(entities):
                            if eid == nid:
                                negative_indices.append(idx)
                                break
                    
                    # 如果负样本不在子图中，从子图中随机选择非答案实体作为负样本
                    if not negative_indices and len(entities) > 1:
                        # 排除答案实体和主题实体
                        candidate_indices = [idx for idx, eid in enumerate(entities) 
                                            if eid not in answer_ids and idx != topic_idx]
                        if candidate_indices:
                            # 随机选择最多50个负样本
                            num_negatives = min(50, len(candidate_indices))
                            negative_indices = random.sample(candidate_indices, num_negatives)
                    
                    if negative_indices:
                        negatives = node_embeddings[negative_indices]  # [num_neg, hidden_dim]
                        negatives = negatives.unsqueeze(0)  # [1, num_neg, hidden_dim]
                        loss_i = compute_contrastive_loss(anchor, positive, negatives)
                        contrastive_loss_list.append(loss_i)
                    else:
                        # 如果没有负样本，添加一个小的损失值以避免完全为0
                        # 这种情况不应该发生，但为了调试，我们记录一下
                        pass
            
            # 计算主任务损失
            final_state = topic_embeddings  # [1, hidden_dim]
            
            # 计算与所有实体的相似度
            entity_scores = F.cosine_similarity(
                final_state.expand(len(entities), -1),
                node_embeddings,
                dim=-1
            )  # [num_entities]
            
            # 找到正确答案的索引
            answer_indices = []
            for aid in answer_ids:
                for idx, eid in enumerate(entities):
                    if eid == aid:
                        answer_indices.append(idx)
                        break
            
            if answer_indices:
                # 使用max-margin损失
                answer_scores = entity_scores[answer_indices]  # [num_answers]
                max_answer_score = answer_scores.max()
                
                # 获取负样本分数（排除正确答案）
                negative_mask = torch.ones(len(entities), dtype=torch.bool, device=device)
                for idx in answer_indices:
                    negative_mask[idx] = False
                negative_scores = entity_scores[negative_mask]
                
                if len(negative_scores) > 0:
                    max_negative_score = negative_scores.max()
                    margin = 0.5
                    loss_i = F.relu(margin - (max_answer_score - max_negative_score))
                    main_loss_list.append(loss_i)
            
            # 清理当前样本的中间变量
            del entity_embs, node_embeddings, v_q, topic_embeddings, adj_matrix
            if relation_matrix is not None:
                del relation_matrix
        
        # 聚合损失
        contrastive_loss = torch.stack(contrastive_loss_list).mean() if contrastive_loss_list else torch.tensor(0.0, device=device)
        main_loss = torch.stack(main_loss_list).mean() if main_loss_list else torch.tensor(0.0, device=device)
        
        # 总损失
        total_loss_batch = main_loss + LAMBDA_CONTRASTIVE * contrastive_loss
        
        # 反向传播
        optimizer.zero_grad()
        total_loss_batch.backward()
        optimizer.step()
        
        total_loss += total_loss_batch.item()
        total_contrastive_loss += contrastive_loss.item()
        total_main_loss += main_loss.item()
        
        # 清理GPU缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    return total_loss / len(dataloader), total_contrastive_loss / len(dataloader), total_main_loss / len(dataloader)


def mc_dropout_answer_generation(model, entity_embs, adj_matrix, question_emb, topic_idx,
                                  relation_embeddings=None, relation_matrix=None, 
                                  num_samples=MC_DROPOUT_SAMPLES, temperature=1.0):
    """
    基于MC Dropout的不确定性感知答案生成模块
    
    参数:
        model: 模型实例
        entity_embs: [N, embedding_dim] 实体embedding
        adj_matrix: [N, N] 邻接矩阵
        question_emb: [1, embedding_dim] 问题embedding
        topic_idx: 主题实体索引
        relation_embeddings: [max_relation_id+1, relation_dim] 关系嵌入（可选）
        relation_matrix: [N, N] 关系矩阵（可选）
        num_samples: MC Dropout采样次数 T
        temperature: softmax温度参数
    
    返回:
        mean_probs: [N] 平均概率分布
        final_probs: [N] 最终预测概率分布（对平均概率再次softmax）
        uncertainty_score: float 总的不确定性得分
        per_entity_variance: [N] 每个实体的预测方差
    """
    N = entity_embs.size(0)
    probs_list = []  # 存储T次前向传播的概率分布
    
    # 保存原始训练状态
    was_training = model.training
    
    # 设置为训练模式以启用Dropout（但不会更新参数）
    model.train()
    
    with torch.no_grad():  # 不计算梯度，只进行前向传播
        for t in range(num_samples):
            # 第t次前向传播（每次Dropout会随机采样不同的mask）
            node_embeddings, v_q, topic_embeddings = model(
                entity_embs, adj_matrix, question_emb, torch.tensor([topic_idx], device=entity_embs.device),
                relation_embeddings=relation_embeddings, relation_matrix=relation_matrix
            )
            
            # 计算所有实体的答案分数（使用余弦相似度）
            final_state = topic_embeddings  # [1, hidden_dim]
            entity_scores = F.cosine_similarity(
                final_state.expand(N, -1),
                node_embeddings,
                dim=-1
            )  # [N] logits
            
            # 转换为概率分布：probs_t = softmax(logits_t / temperature)
            probs_t = F.softmax(entity_scores / temperature, dim=0)  # [N]
            probs_list.append(probs_t)
    
    # 恢复原始训练状态
    model.train(was_training)
    
    # 堆叠所有概率分布: [T, N]
    probs_tensor = torch.stack(probs_list, dim=0)  # [T, N]
    
    # 计算平均概率分布: p̃ = (1/T) * Σ probs_t
    mean_probs = torch.mean(probs_tensor, dim=0)  # [N]
    
    # 最终预测概率分布: ỹ = softmax(p̃)
    # 注意：mean_probs已经是概率分布，但根据图片描述，我们再次应用softmax
    final_probs = F.softmax(mean_probs / temperature, dim=0)  # [N]
    
    # 计算每个类别的方差: Var_i = (1/T) * Σ (probs_t[i] - p̃[i])^2
    per_entity_variance = torch.mean((probs_tensor - mean_probs.unsqueeze(0)) ** 2, dim=0)  # [N]
    
    # 计算总的不确定性得分: Uncertainty_score = Σ Var_i
    uncertainty_score = torch.sum(per_entity_variance).item()
    
    return mean_probs, final_probs, uncertainty_score, per_entity_variance


def predict_path(model, node_embeddings, v_q, topic_idx, adj_matrix, relation_matrix, 
                unified_entities, id2entity, id2relation, max_hops=2):
    """预测推理路径（返回完整路径：实体-关系-实体-关系-实体）"""
    predicted_path = [unified_entities[topic_idx]]  # 实体ID列表
    predicted_path_with_relations = [id2entity.get(unified_entities[topic_idx], str(unified_entities[topic_idx]))]  # 完整路径（实体名-关系名-实体名...）
    current_idx = topic_idx
    
    for hop in range(max_hops):
        # 构建anchor
        anchor = model.anchor_func(v_q, node_embeddings[current_idx:current_idx+1])
        
        # 获取当前节点的邻居（包含关系信息）
        neighbors = []
        neighbor_indices = []
        neighbor_relations = []
        for j in range(len(unified_entities)):
            if adj_matrix[current_idx][j] > 0 and unified_entities[j] not in predicted_path:
                neighbors.append(node_embeddings[j:j+1])
                neighbor_indices.append(j)
                # 获取关系ID
                rel_id = relation_matrix[current_idx][j].item() if relation_matrix is not None else -1
                neighbor_relations.append(rel_id)
        
        if not neighbors:
            break
        
        # 计算与邻居的相似度
        neighbors_tensor = torch.cat(neighbors, dim=0)  # [num_neighbors, hidden_dim]
        similarities = F.cosine_similarity(anchor.expand(len(neighbors), -1), neighbors_tensor, dim=-1)
        
        # 选择相似度最高的邻居
        best_local_idx = torch.argmax(similarities).item()
        best_idx = neighbor_indices[best_local_idx]
        best_rel_id = neighbor_relations[best_local_idx]
        
        # 添加到路径
        predicted_path.append(unified_entities[best_idx])
        # 添加关系名和实体名到完整路径
        if best_rel_id >= 0 and best_rel_id in id2relation:
            predicted_path_with_relations.append(id2relation[best_rel_id])
        else:
            predicted_path_with_relations.append(f"关系{best_rel_id}")
        predicted_path_with_relations.append(id2entity.get(unified_entities[best_idx], str(unified_entities[best_idx])))
        
        current_idx = best_idx
    
    return predicted_path, predicted_path_with_relations


def evaluate(model, dataloader, device, entity2id, id2entity, id2relation):
    """评估模型（支持关系信息，集成MC Dropout不确定性感知）"""
    model.eval()
    all_predictions = []
    all_labels = []
    all_question_ids = []
    all_questions = []
    all_predicted_paths = []
    all_correct_paths = []
    all_path_correct = []  # 存储每个样本的路径是否正确
    ranks = []  # 存储每个问题的答案排名
    all_uncertainty_scores = []  # 存储每个样本的不确定性得分
    all_is_uncertain = []  # 存储每个样本是否被标记为不确定
    
    # 清理GPU缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    with torch.no_grad():
        for batch in dataloader:
            batch_size = len(batch['questions'])
            question_embs = batch['question_embs'].to(device)  # [batch_size, embedding_dim]
            topic_indices = batch['topic_indices']  # List of topic indices
            subgraph_entity_lists = batch['subgraph_entity_lists']  # List of entity lists
            adj_matrices = batch['adj_matrices']  # List of adj matrices
            relation_matrices = batch['relation_matrices']  # List of relation matrices
            answer_ids_list = batch['answer_ids_list']
            
            # 获取关系embedding（全局）
            relation_embs = None
            if _relation_embeddings is not None:
                relation_embs = torch.FloatTensor(_relation_embeddings).to(device)
            
            # 为每个样本单独处理（每个样本在自己的子图上推理）
            for i in range(batch_size):
                # 获取当前样本的数据
                entities = subgraph_entity_lists[i]
                adj_matrix = torch.FloatTensor(adj_matrices[i]).to(device)  # [N, N]
                relation_matrix = torch.LongTensor(relation_matrices[i]).to(device) if relation_matrices[i] is not None else None  # [N, N]
                topic_idx = topic_indices[i]
                question_emb = question_embs[i:i+1]  # [1, embedding_dim]
                answer_ids = answer_ids_list[i]
                
                # 获取当前样本的实体embedding
                entity_embs = []
                for eid in entities:
                    entity_embs.append(_entity_embeddings[eid])
                entity_embs = torch.FloatTensor(np.array(entity_embs)).to(device)  # [N, embedding_dim]
                
                # 前向传播（在当前样本的子图上）
                node_embeddings, v_q, topic_embeddings = model(
                    entity_embs, adj_matrix, question_emb, torch.tensor([topic_idx], device=device),
                    relation_embeddings=relation_embs, relation_matrix=relation_matrix
                )
                # node_embeddings: [N, hidden_dim]
                # v_q: [1, hidden_dim]
                # topic_embeddings: [1, hidden_dim]
                
                # 预测路径（返回完整路径：实体-关系-实体-关系-实体）
                try:
                    pred_path_ids, pred_path_full = predict_path(
                        model, node_embeddings, v_q, topic_idx, 
                        adj_matrix, relation_matrix, entities, 
                        id2entity, id2relation, max_hops=2
                    )
                    pred_path = pred_path_full  # 使用完整路径
                except Exception as e:
                    pred_path = [id2entity.get(entities[topic_idx], str(entities[topic_idx]))] if topic_idx < len(entities) else []
                    pred_path_ids = [entities[topic_idx]] if topic_idx < len(entities) else []
                
                # 使用MC Dropout进行不确定性感知的答案生成
                mean_probs, final_probs, uncertainty_score, per_entity_variance = mc_dropout_answer_generation(
                    model, entity_embs, adj_matrix, question_emb, topic_idx,
                    relation_embeddings=relation_embs, relation_matrix=relation_matrix,
                    num_samples=MC_DROPOUT_SAMPLES, temperature=1.0
                )
                
                # 根据最终概率分布获取排序后的实体ID（按概率降序）
                final_probs_np = final_probs.cpu().numpy()  # [num_entities]
                sorted_indices = np.argsort(final_probs_np)[::-1]
                predicted_entity_ids = [entities[idx] for idx in sorted_indices]
                
                # 如果不确定性得分过高，可以拒绝预测或标记为不确定
                is_uncertain = uncertainty_score > UNCERTAINTY_THRESHOLD
                
                # 检查预测是否正确
                correct_answer_ids = set(answer_ids if isinstance(answer_ids, list) else [answer_ids])
                predicted_answer_ids = set(predicted_entity_ids[:10])  # 取前10个作为预测答案
                
                # 计算指标
                is_correct = len(predicted_answer_ids & correct_answer_ids) > 0
                all_predictions.append(is_correct)
                all_labels.append(True)  # 所有问题都有正确答案
                
                # 计算排名
                rank = None
                for rank_idx, entity_id in enumerate(predicted_entity_ids, start=1):
                    if entity_id in correct_answer_ids:
                        rank = rank_idx
                        break
                
                all_question_ids.append(batch['question_ids'][i])
                all_questions.append(batch['questions'][i])
                all_predicted_paths.append(pred_path)
                all_correct_paths.append(answer_ids)
                
                # 检查路径是否正确（从数据集获取正确路径）
                path_correct = False
                question_id = batch['question_ids'][i]
                if hasattr(dataloader.dataset, 'original_data') and question_id in dataloader.dataset.original_data:
                    item = dataloader.dataset.original_data[question_id]
                    paths_str = item.get('paths', '[]')
                    try:
                        paths = ast.literal_eval(paths_str)
                        correct_paths = []
                        for path in paths:
                            if isinstance(path, str):
                                path = ast.literal_eval(path)
                            entity_ids = []
                            for j in range(0, len(path), 2):
                                entity_name = path[j]
                                if entity_name in entity2id:
                                    entity_ids.append(entity2id[entity_name])
                            if entity_ids:
                                correct_paths.append(entity_ids)
                        
                        # 检查预测路径是否与任何正确路径匹配
                        if pred_path and correct_paths:
                            # pred_path是完整路径（实体名-关系名-实体名...），提取实体序列
                            pred_entity_names = [pred_path[j] for j in range(0, len(pred_path), 2)]  # 只取实体（跳过关系）
                            for correct_path in correct_paths:
                                correct_entity_names = [id2entity.get(eid, f"实体{eid}") for eid in correct_path]
                                if len(pred_entity_names) == len(correct_entity_names) and all(p == c for p, c in zip(pred_entity_names, correct_entity_names)):
                                    path_correct = True
                                    break
                    except:
                        pass
                
                all_path_correct.append(1.0 if path_correct else 0.0)
                
                # 存储排名信息用于MRR计算
                ranks.append(rank if rank else float('inf'))
                
                # 存储不确定性信息
                all_uncertainty_scores.append(uncertainty_score)
                all_is_uncertain.append(is_uncertain)
                
                # 清理当前样本的中间变量
                del entity_embs, node_embeddings, v_q, topic_embeddings, adj_matrix
                if relation_matrix is not None:
                    del relation_matrix
        
        # 清理GPU缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # 计算指标
    predictions = np.array(all_predictions)
    labels = np.array(all_labels)
    
    accuracy = predictions.mean()  # 准确率：预测正确的比例
    
    # 计算F1（对于二分类）
    tp = predictions.sum()  # True positives
    fp = 0  # 没有负样本
    fn = (labels & ~predictions).sum()  # False negatives
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8) if (precision + recall) > 0 else 0.0
    
    # 计算Hits@1：预测路径的最后一个实体是否是正确答案
    hits_at_1_list = []
    for i, (pred_path, answer_ids) in enumerate(zip(all_predicted_paths, all_correct_paths)):
        correct_ids = set(answer_ids if isinstance(answer_ids, list) else [answer_ids])
        if pred_path:
            # pred_path是完整路径（实体名-关系名-实体名...），取最后一个元素（实体名）
            last_entity_name = pred_path[-1]
            # 将实体名转换为实体ID
            last_entity_id = entity2id.get(last_entity_name, -1)
            if last_entity_id in correct_ids:
                hits_at_1_list.append(1.0)
            else:
                hits_at_1_list.append(0.0)
        else:
            hits_at_1_list.append(0.0)
    hits_at_1 = np.mean(hits_at_1_list) if hits_at_1_list else 0.0
    
    # 计算Hits@10：前10个预测中是否包含正确答案
    hits_at_10 = accuracy  # 当前实现中已经检查了前10个
    
    # 计算MRR：基于排名
    reciprocal_ranks = []
    for rank in ranks:
        if rank != float('inf'):
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)
    mrr = np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0
    
    # 计算路径推理正确率
    path_correctness = np.mean(all_path_correct) if all_path_correct else 0.0
    
    # 计算不确定性统计
    avg_uncertainty = np.mean(all_uncertainty_scores) if all_uncertainty_scores else 0.0
    uncertain_ratio = np.mean(all_is_uncertain) if all_is_uncertain else 0.0
    
    # 计算不确定性低于阈值的问答对占比（Certain Ratio）
    certain_ratio = 1.0 - uncertain_ratio  # 即不确定性低于阈值的样本比例
    
    # 分析高不确定性样本的准确率
    uncertain_predictions = [pred for pred, is_unc in zip(all_predictions, all_is_uncertain) if is_unc]
    certain_predictions = [pred for pred, is_unc in zip(all_predictions, all_is_uncertain) if not is_unc]
    uncertain_accuracy = np.mean(uncertain_predictions) if uncertain_predictions else 0.0
    certain_accuracy = np.mean(certain_predictions) if certain_predictions else 0.0
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'hits@1': hits_at_1,
        'hits@10': hits_at_10,
        'mrr': mrr,
        'path_correctness': path_correctness,  # 路径推理正确率
        'avg_uncertainty': avg_uncertainty,  # 平均不确定性得分
        'uncertain_ratio': uncertain_ratio,  # 被标记为不确定的样本比例
        'certain_ratio': certain_ratio,  # 不确定性低于阈值的问答对占比
        'uncertain_accuracy': uncertain_accuracy,  # 高不确定性样本的准确率
        'certain_accuracy': certain_accuracy,  # 低不确定性样本的准确率
        'predictions': all_predictions,
        'labels': all_labels,
        'question_ids': all_question_ids,
        'questions': all_questions,
        'predicted_paths': all_predicted_paths,
        'correct_paths': all_correct_paths,
        'uncertainty_scores': all_uncertainty_scores,
        'is_uncertain': all_is_uncertain
    }


def find_examples(eval_results, dataset, entity2id, id2entity):
    """查找三种类型的示例"""
    examples = {
        'correct_path_correct_answer': None,
        'wrong_path_correct_answer': None,
        'wrong_path_wrong_answer': None
    }
    
    predictions = eval_results['predictions']
    labels = eval_results['labels']
    questions = eval_results['questions']
    question_ids = eval_results['question_ids']
    predicted_paths = eval_results['predicted_paths']
    answer_ids_list = eval_results['correct_paths']  # 这里存储的是answer_ids
    
    for i in range(len(predictions)):
        pred = predictions[i]
        label = labels[i]
        pred_path = predicted_paths[i]
        answer_ids = answer_ids_list[i] if isinstance(answer_ids_list[i], list) else [answer_ids_list[i]]
        
        # 获取正确路径（从数据集）
        question_id = question_ids[i]
        correct_paths = []
        if hasattr(dataset, 'original_data') and question_id in dataset.original_data:
            item = dataset.original_data[question_id]
            paths_str = item.get('paths', '[]')
            try:
                paths = ast.literal_eval(paths_str)
                for path in paths:
                    if isinstance(path, str):
                        path = ast.literal_eval(path)
                    entity_ids = []
                    for j in range(0, len(path), 2):
                        entity_name = path[j]
                        if entity_name in entity2id:
                            entity_ids.append(entity2id[entity_name])
                    if entity_ids:
                        correct_paths.append(entity_ids)
            except:
                pass
        
        # 检查答案是否正确
        answer_correct = (pred == 1 and label == 1)
        
        # 检查路径是否正确（检查预测路径的终点是否在正确答案中，或路径是否与正确路径匹配）
        path_correct = False
        if pred_path and correct_paths:
            # pred_path是完整路径（实体名-关系名-实体名...），取最后一个元素（实体名）
            last_entity_name = pred_path[-1]
            last_entity_id = entity2id.get(last_entity_name, -1)
            # 检查预测路径的最后一个实体是否在正确答案中
            if last_entity_id in answer_ids:
                path_correct = True
            # 或者检查预测路径是否与任何正确路径匹配（提取实体序列进行比较）
            pred_entity_names = [pred_path[i] for i in range(0, len(pred_path), 2)]  # 只取实体（跳过关系）
            for correct_path in correct_paths:
                correct_entity_names = [id2entity.get(eid, f"实体{eid}") for eid in correct_path]
                if len(pred_entity_names) == len(correct_entity_names) and all(p == c for p, c in zip(pred_entity_names, correct_entity_names)):
                    path_correct = True
                    break
        
        # 路径正确且答案正确
        if path_correct and answer_correct and examples['correct_path_correct_answer'] is None:
            correct_path_str = ' -> '.join([id2entity.get(eid, f"实体{eid}") for eid in correct_paths[0]]) if correct_paths else "无"
            # pred_path是完整路径（实体名-关系名-实体名...），直接使用
            pred_path_str = ' -> '.join(pred_path) if pred_path else "无"
            # 提取最后一个实体名（预测答案就是路径的最后一个实体）
            last_entity_name = pred_path[-1] if pred_path else None
            last_entity_id = entity2id.get(last_entity_name, -1) if last_entity_name else -1
            examples['correct_path_correct_answer'] = {
                'question_id': question_id,
                'question': questions[i],
                'predicted_path': pred_path_str,
                'correct_path': correct_path_str,
                'predicted_answer': [last_entity_name] if last_entity_name else [],
                'correct_answer': [id2entity.get(eid, f"实体{eid}") for eid in answer_ids],
                'prediction': bool(pred),
                'label': bool(label)
            }
        
        # 路径错误但答案正确
        if not path_correct and answer_correct and examples['wrong_path_correct_answer'] is None:
            correct_path_str = ' -> '.join([id2entity.get(eid, f"实体{eid}") for eid in correct_paths[0]]) if correct_paths else "无"
            pred_path_str = ' -> '.join(pred_path) if pred_path else "无"
            last_entity_name = pred_path[-1] if pred_path else None
            last_entity_id = entity2id.get(last_entity_name, -1) if last_entity_name else -1
            examples['wrong_path_correct_answer'] = {
                'question_id': question_id,
                'question': questions[i],
                'predicted_path': pred_path_str,
                'correct_path': correct_path_str,
                'predicted_answer': [last_entity_name] if last_entity_name else [],
                'correct_answer': [id2entity.get(eid, f"实体{eid}") for eid in answer_ids],
                'prediction': bool(pred),
                'label': bool(label)
            }
        
        # 路径错误且答案错误
        if not path_correct and not answer_correct and examples['wrong_path_wrong_answer'] is None:
            correct_path_str = ' -> '.join([id2entity.get(eid, f"实体{eid}") for eid in correct_paths[0]]) if correct_paths else "无"
            pred_path_str = ' -> '.join(pred_path) if pred_path else "无"
            last_entity_name = pred_path[-1] if pred_path else None
            last_entity_id = entity2id.get(last_entity_name, -1) if last_entity_name else -1
            examples['wrong_path_wrong_answer'] = {
                'question_id': question_id,
                'question': questions[i],
                'predicted_path': pred_path_str,
                'correct_path': correct_path_str,
                'predicted_answer': [last_entity_name] if last_entity_name else [],
                'correct_answer': [id2entity.get(eid, f"实体{eid}") for eid in answer_ids],
                'prediction': bool(pred),
                'label': bool(label)
            }
        
        # 如果都找到了，退出
        if all(v is not None for v in examples.values()):
            break
    
    return examples


def main():
    global _entity_embeddings, _relation_embeddings, _entity2id, _id2entity, _relation2id, _id2relation
    
    print("=" * 60)
    print("GAT + 对比学习子图推理模型（融合关系嵌入）")
    print("=" * 60)
    
    # 加载数据
    print("\n1. 加载数据...")
    load_entity_mapping()
    load_relation_mapping()
    kg = load_kg()
    
    # 生成实体embedding
    print("\n2. 生成实体初始embedding...")
    _entity_embeddings = generate_entity_embeddings()
    
    # 生成关系embedding
    print("\n3. 生成关系初始embedding...")
    _relation_embeddings = generate_relation_embeddings()
    
    # 创建数据集
    print("\n4. 创建数据集...")
    train_file = f'{BASE_DIR}/ds_processed_Train_with_negatives.json'
    val_file = f'{BASE_DIR}/ds_processed_Val_with_negatives.json'
    test_file = f'{BASE_DIR}/ds_processed_Test_with_negatives.json'
    
    train_dataset = MedKGQADataset(train_file, _entity_embeddings, _entity2id, _id2entity, 
                                   _relation2id, _id2relation, kg, use_hard_negatives=True)
    val_dataset = MedKGQADataset(val_file, _entity_embeddings, _entity2id, _id2entity,
                                 _relation2id, _id2relation, kg, use_hard_negatives=True)
    test_dataset = MedKGQADataset(test_file, _entity_embeddings, _entity2id, _id2entity,
                                 _relation2id, _id2relation, kg, use_hard_negatives=True)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    # 创建模型
    print("\n5. 创建模型...")
    # 从实体embedding中获取实际维度
    actual_embedding_dim = _entity_embeddings.shape[1]
    relation_dim = _relation_embeddings.shape[1] if _relation_embeddings is not None else None
    print(f"实体embedding维度: {actual_embedding_dim}")
    print(f"关系embedding维度: {relation_dim}")
    
    model = GATContrastiveReasoning(
        embedding_dim=actual_embedding_dim,
        hidden_dim=HIDDEN_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        relation_dim=relation_dim
    ).to(DEVICE)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # 训练
    print("\n6. 开始训练...", flush=True)
    print(f"设备: {DEVICE}", flush=True)
    print(f"训练集大小: {len(train_dataset)}", flush=True)
    print(f"验证集大小: {len(val_dataset)}", flush=True)
    print(f"测试集大小: {len(test_dataset)}", flush=True)
    print(f"Epochs: {NUM_EPOCHS}", flush=True)
    print(f"Batch size: {BATCH_SIZE}", flush=True)
    print(f"Learning rate: {LEARNING_RATE}", flush=True)
    print("=" * 60, flush=True)
    
    best_val_f1 = 0
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}", flush=True)
        train_loss, contrastive_loss, main_loss = train_epoch(model, train_loader, optimizer, DEVICE)
        print(f"Train Loss: {train_loss:.4f} (Contrastive: {contrastive_loss:.4f}, Main: {main_loss:.4f})", flush=True)
        
        # 验证
        val_results = evaluate(model, val_loader, DEVICE, _entity2id, _id2entity, _id2relation)
        print(f"Val - Accuracy: {val_results['accuracy']:.4f}, F1: {val_results['f1']:.4f}, "
              f"Hits@1: {val_results['hits@1']:.4f}, Hits@10: {val_results['hits@10']:.4f}, "
              f"MRR: {val_results['mrr']:.4f}, Path Correctness: {val_results['path_correctness']:.4f}", flush=True)
        print(f"Val - Avg Uncertainty: {val_results['avg_uncertainty']:.4f}, "
              f"Uncertain Ratio: {val_results['uncertain_ratio']:.4f}, "
              f"Certain Ratio: {val_results['certain_ratio']:.4f}, "
              f"Uncertain Acc: {val_results['uncertain_accuracy']:.4f}, "
              f"Certain Acc: {val_results['certain_accuracy']:.4f}", flush=True)
        
        if val_results['f1'] > best_val_f1:
            best_val_f1 = val_results['f1']
            torch.save(model.state_dict(), f'{BASE_DIR}/main_model/best_model.pt')
            print(f"保存最佳模型 (F1: {best_val_f1:.4f})", flush=True)
    
    # 测试
    print("\n7. 测试集评估...")
    model.load_state_dict(torch.load(f'{BASE_DIR}/main_model/best_model.pt'))
    test_results = evaluate(model, test_loader, DEVICE, _entity2id, _id2entity, _id2relation)
    
    print("\n" + "=" * 60)
    print("测试集结果:")
    print("=" * 60)
    print(f"Accuracy: {test_results['accuracy']:.4f}")
    print(f"F1: {test_results['f1']:.4f}")
    print(f"Hits@1: {test_results['hits@1']:.4f}")
    print(f"Hits@10: {test_results['hits@10']:.4f}")
    print(f"MRR: {test_results['mrr']:.4f}")
    print(f"Path Correctness: {test_results['path_correctness']:.4f}")
    print("\n不确定性分析:")
    print(f"平均不确定性得分: {test_results['avg_uncertainty']:.4f}")
    print(f"高不确定性样本比例: {test_results['uncertain_ratio']:.4f}")
    print(f"低不确定性样本比例（Certain Ratio）: {test_results['certain_ratio']:.4f}")
    print(f"高不确定性样本准确率: {test_results['uncertain_accuracy']:.4f}")
    print(f"低不确定性样本准确率: {test_results['certain_accuracy']:.4f}")
    
    # 查找示例
    print("\n7. 查找示例...")
    examples = find_examples(test_results, test_dataset, _entity2id, _id2entity)
    
    print("\n" + "=" * 60)
    print("示例1: 推理路径正确，答案也正确")
    print("=" * 60)
    if examples['correct_path_correct_answer']:
        ex = examples['correct_path_correct_answer']
        print(f"问题ID: {ex['question_id']}")
        print(f"问题: {ex['question']}")
        print(f"预测路径: {ex['predicted_path']}")
        print(f"正确路径: {ex['correct_path']}")
        print(f"预测答案: {', '.join(ex['predicted_answer']) if ex['predicted_answer'] else '无'}")
        print(f"正确答案: {', '.join(ex['correct_answer'])}")
    else:
        print("未找到此类示例")
    
    print("\n" + "=" * 60)
    print("示例2: 答案正确但推理路径错误")
    print("=" * 60)
    if examples['wrong_path_correct_answer']:
        ex = examples['wrong_path_correct_answer']
        print(f"问题ID: {ex['question_id']}")
        print(f"问题: {ex['question']}")
        print(f"预测路径: {ex['predicted_path']}")
        print(f"正确路径: {ex['correct_path']}")
        print(f"预测答案: {', '.join(ex['predicted_answer']) if ex['predicted_answer'] else '无'}")
        print(f"正确答案: {', '.join(ex['correct_answer'])}")
    else:
        print("未找到此类示例")
    
    print("\n" + "=" * 60)
    print("示例3: 推理路径错误，答案也错误")
    print("=" * 60)
    if examples['wrong_path_wrong_answer']:
        ex = examples['wrong_path_wrong_answer']
        print(f"问题ID: {ex['question_id']}")
        print(f"问题: {ex['question']}")
        print(f"预测路径: {ex['predicted_path']}")
        print(f"正确路径: {ex['correct_path']}")
        print(f"预测答案: {', '.join(ex['predicted_answer']) if ex['predicted_answer'] else '无'}")
        print(f"正确答案: {', '.join(ex['correct_answer'])}")
    else:
        print("未找到此类示例")
    
    # 保存结果
    results_file = f'{BASE_DIR}/main_model/test_results.json'
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump({
            'metrics': {
                'accuracy': float(test_results['accuracy']),
                'f1': float(test_results['f1']),
                'hits@1': float(test_results['hits@1']),
                'hits@10': float(test_results['hits@10']),
                'mrr': float(test_results['mrr']),
                'path_correctness': float(test_results['path_correctness']),
                'avg_uncertainty': float(test_results['avg_uncertainty']),
                'uncertain_ratio': float(test_results['uncertain_ratio']),
                'certain_ratio': float(test_results['certain_ratio']),
                'uncertain_accuracy': float(test_results['uncertain_accuracy']),
                'certain_accuracy': float(test_results['certain_accuracy'])
            },
            'examples': examples
        }, f, ensure_ascii=False, indent=2)
    
    print(f"\n结果已保存到: {results_file}")


if __name__ == '__main__':
    main()
