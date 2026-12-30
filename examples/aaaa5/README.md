# AAAA5

AAAA5 将每张 RGB 复制四次，保留首帧锚点，使用最多 5 个 latent 的历史硬约束窗口，逐帧输出热图。

将 `aaaa5.py` 放在调用脚本旁，按原版方式创建 TherVideo 的 `pipe` 后，每段视频只初始化一次 `AAAA5`。

```python
from aaaa5 import AAAA5

stream = AAAA5(pipe)
for rgb in rgb_frames:  # 512×640×3，uint8 RGB
    thermal = stream.predict(rgb)
```

RTX 4090 上此前实测约 46 秒/帧，65 帧约 50 分钟（30 步采样，测试时使用 CPU 卸载）。
