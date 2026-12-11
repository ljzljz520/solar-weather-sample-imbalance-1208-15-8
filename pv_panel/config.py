"""全局固定口径与路径。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
LIBRARY_PATH = DATA_DIR / "station_library.npz"
SHOWER_PATH = DATA_DIR / "shower_segments.npz"
REPORT_PATH = DATA_DIR / "acceptance_report.json"

# 日内时间网格：24h 按 15 分钟切分，共 96 点。
T_POINTS = 96
DT_MINUTES = 15
HOURS = [i * DT_MINUTES / 60.0 for i in range(T_POINTS)]

# 站点样本库：晴 1900 天 / 雨 100 天，严格 19:1。
SUNNY_DAYS = 1900
RAINY_DAYS = 100
DEFAULT_SUNNY_PER_RAIN = 19

# 20 场留出测试的短时阵雨片段（不进入样本库）。
N_SHOWERS = 20

# 分区席位与训练口径。
N_SEATS = 4
EPOCHS = 8
BATCH_DAYS = 16
LR = 3.0e-3
HIDDEN = (64, 64)

# 验收阈值（千瓦）。
EQUIV_GAP_KW = 0.03
TRAIN_TIME_LIMIT_S = 15.0
BENCH_CORES = 4

# 固定随机种子，保证三种摆法的初始权重与全局批次序列完全一致。
SEED_DATA = 20261211
SEED_SHOWER = 20261212
SEED_MIX = 7001
SEED_MODEL = 20260101
SEED_BATCH = 20260202

CAP_REF_KW = 150.0

FEATURE_NAMES = (
    "时刻正弦",
    "时刻余弦",
    "晴空辐照",
    "云量",
    "降雨强度",
    "装机归一",
    "晴空出力潜力kW",
)
N_FEATURES = len(FEATURE_NAMES)

# 6 个站点：装机容量、日出/日落时刻（小时）。
STATIONS = (
    {"id": "ST01", "name": "青山一号站", "capacity_kw": 90.0, "sunrise": 6.15, "sunset": 18.25},
    {"id": "ST02", "name": "东港二号站", "capacity_kw": 120.0, "sunrise": 5.95, "sunset": 18.45},
    {"id": "ST03", "name": "云岭三号站", "capacity_kw": 100.0, "sunrise": 6.30, "sunset": 18.10},
    {"id": "ST04", "name": "沙洲四号站", "capacity_kw": 150.0, "sunrise": 6.05, "sunset": 18.35},
    {"id": "ST05", "name": "溪口五号站", "capacity_kw": 70.0, "sunrise": 6.25, "sunset": 18.20},
    {"id": "ST06", "name": "临港六号站", "capacity_kw": 110.0, "sunrise": 6.00, "sunset": 18.50},
)

LAYOUT_CENTRAL = "central"
LAYOUT_RAIN_SEAT = "rain_concentrated"
LAYOUT_RAIN_SPLIT = "rain_even"

LAYOUT_LABELS = {
    LAYOUT_CENTRAL: "集中训练参照",
    LAYOUT_RAIN_SEAT: "摆法A：雨天全塞一个席位",
    LAYOUT_RAIN_SPLIT: "摆法B：雨天四席均分",
}
