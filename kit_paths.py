#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""kit_paths.py — 套件共用配置加载器。

约定：套件内所有脚本的绝对路径一律来自 configs/paths.yaml（复制自 paths.yaml.example）。
用法：
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from kit_paths import load_paths, get        # noqa: E402
    cfg = load_paths(args.config)                 # --config 缺省时自动找 configs/paths.yaml
    base = get(cfg, "models.qwen35_4b")           # 点号路径取值

安全：configs/paths.yaml 与 configs/ds_env.json 含本机路径/凭据，已被 .gitignore 排除，
绝不入库；本套件发布物中只有 *.example（不含任何密钥）。
"""
import os

KIT_ROOT = os.path.dirname(os.path.abspath(__file__))


def default_config_path():
    """优先 configs/paths.yaml；缺失时回退 paths.yaml.example（保证 clone 即能跑）。"""
    p = os.path.join(KIT_ROOT, "configs", "paths.yaml")
    if os.path.exists(p):
        return p
    return os.path.join(KIT_ROOT, "configs", "paths.yaml.example")


def load_paths(path=None):
    import yaml
    with open(path or default_config_path(), encoding="utf-8") as f:
        return yaml.safe_load(f)


def get(cfg, dotted, default=None):
    """按点号路径从配置树取值，如 get(cfg, 'data.mmit10m_raw_zh_en')。"""
    cur = cfg
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def kit_dir(*parts):
    """套件根目录下的路径拼接（用于把相对路径解析到套件内）。"""
    return os.path.join(KIT_ROOT, *parts)


def resolve_in_kit(p):
    """相对路径解析到套件根目录；绝对路径原样返回。"""
    if not p:
        return p
    return p if os.path.isabs(p) else kit_dir(p)
