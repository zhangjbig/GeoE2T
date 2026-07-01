# config.py

# 数据路径
DATASET_PATH = 'data/processed/dataset.pt'

# 训练配置
NUM_SPLITS = 5
RUNS_PER_SPLIT = 3
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.001
HIDDEN_DIM = 64

# 选择模型
MODELS = ['GCN', 'GraphSAGE', 'GAT', 'GIN', 'GraphTransformer']

# 保存路径
RESULTS_DIR = 'results'

# 是否开启早停
USE_EARLY_STOPPING = True
EARLY_STOPPING_PATIENCE = 5

# 超参数搜索空间（留接口）
HYPERPARAM_SEARCH = False
