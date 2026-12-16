"""离线探针逐局追加一维 CPU 指标，汇总时保留原精度和行序。"""

import numpy as np


class MetricColumn:
    def __init__(self):
        self.data = bytearray()
        self.dtype = None

    def append(self, tensor):
        values = tensor.numpy()
        if values.ndim != 1 or (self.dtype is not None and self.dtype != values.dtype):
            raise ValueError("Expected a one-dimensional metric with a fixed dtype")
        self.dtype = values.dtype
        self.last_size = values.size
        # value_logit 等可能是跨步视图，只复制本列，放开整局共享的底层存储。
        self.data.extend(values.tobytes())

    def numpy(self):
        # 只在 report 内持有视图，返回给调用者的是已归约的统计。
        return np.frombuffer(self.data, dtype=self.dtype)
