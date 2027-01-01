"""在 AutoDL 实例内执行，使用数据盘保存模型、日志和权重。"""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finetune.launcher import AUTODL_WORK, main

if __name__ == "__main__":
    main(AUTODL_WORK, cloud=True)
