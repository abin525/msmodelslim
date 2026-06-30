#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""共享测试夹具。skip 标记因 importlib 模式不可跨模块导入，各测试文件内联定义。"""

import tempfile

import pytest


@pytest.fixture
def tmp_disk_dir():
    """临时硬盘缓存目录。"""
    d = tempfile.mkdtemp(prefix="adaptive_ctx_test_")
    yield d
