"""pytest 全局设置：测试里 import config 时，绝不许去复制真实机器上的缓存文件。"""
import os

os.environ.setdefault("ASHARE_SKIP_CACHE_MIGRATION", "1")
