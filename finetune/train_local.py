"""本机 NVIDIA 单卡训练。"""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finetune.launcher import main
from finetune.prepare_data import DEFAULT_WORK

if __name__ == "__main__":
    main(DEFAULT_WORK, cloud=False)
