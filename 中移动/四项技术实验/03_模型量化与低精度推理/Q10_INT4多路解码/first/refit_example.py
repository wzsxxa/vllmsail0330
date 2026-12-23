"""用两个非零权重演示一组 32 项的尺度重估。运行 python refit_example.py 即可。

只使用 Python 标准库，按实数近似手算，不模拟设备上的 FP16 和 BF16 舍入。
实际 Triton 代码在 int4_lab/refit4.py。
"""

from math import floor


def refit(weights, rms, rounds=3):
    if len(weights) != len(rms) or not weights:
        raise ValueError("输入权重和通道 RMS 需要一一对应")
    h = [max(a * a, 1e-10) for a in rms]
    scale = max(max(map(abs, weights)) / 7, 1e-7)
    for step in range(rounds + 1):
        # 每次都从同一组浮点权重开始，先取整，再按符号恢复。
        codes = [min(7, floor(abs(w) / scale + 0.5)) * (-1 if w < 0 else 1) for w in weights]
        restored = [scale * q for q in codes]
        errors = [(w - v) ** 2 for w, v in zip(weights, restored)]
        weighted = sum(a * e for a, e in zip(h, errors))
        yield step, scale, codes, restored, sum(errors), weighted
        if step == rounds:
            break
        # 固定当前整数编码，求使加权平方误差最小的组内新步长。
        top = sum(a * w * q for a, w, q in zip(h, weights, codes))
        bottom = sum(a * q * q for a, q in zip(h, codes))
        if bottom > 0:
            scale = max(top / bottom, 1e-7)


if __name__ == "__main__":
    weights = [0.70, 0.14] + [0.0] * 30
    rms = [1.0, 7.0] + [1.0] * 30
    print("轮次   scale       前两项编码    前两项还原值            误差平方和    加权误差平方和")
    for step, scale, q, restored, squared, weighted in refit(weights, rms):
        print(
            f"{step:>2}     {scale:.7f}   {str(q[:2]):12s}  "
            f"[{restored[0]:.6f}, {restored[1]:.6f}]    {squared:.7f}    {weighted:.7f}"
        )
