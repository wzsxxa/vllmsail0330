"""vLLM 通过 --worker-cls qwen_int4.worker.Int4Worker 加载这个类。"""

from vllm.v1.worker.gpu_worker import Worker


class Int4Worker(Worker):
    def init_device(self):
        result = super().init_device()
        # 先初始化设备，再在本 Worker 进程中注册自定义算子和线性层入口。
        from .linear import install

        install()
        return result

    def load_model(self, **kwargs):
        # 让 vLLM 负责读取 BF16 检查点、拼接 QKV 和 gate/up 等投影。
        result = super().load_model(**kwargs)
        from .quantize import convert_model

        # 到这里模型已经在卡上。转换发生在正式前向之前，原文件保持不变。
        convert_model(self.get_model())
        return result
