#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SmartAfter v3.0 x 扣电视觉检测 集成模块
供 battery_inspection_v4.4_ui.py 导入使用

用法:
    from smartafter_integration import (
        SmartAfterClient, SmartAfterChatPanel,
        get_smartafter_client, push_ng_alarm, update_device_health,
    )
    push_ng_alarm(detect_type="隔膜检测", reason="隔膜偏移2.3mm")
    update_device_health(total=100, ok=95, ng=5)
"""

import json
import threading
import tkinter as tk
from tkinter import ttk, scrolledtext
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False
    import urllib.request
    import urllib.error

DEFAULT_BASE_URL = "http://localhost:5000"
DEVICE_ID = "coin-cell-assembly-01"

_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="smartafter_")


class SmartAfterClient:
    """SmartAfter API 客户端"""

    def __init__(self, base_url: str = DEFAULT_BASE_URL, timeout: int = 10):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session_id: Optional[str] = None
        self.device_id = DEVICE_ID

    def _post(self, path: str, data: dict) -> dict:
        url = f"{self.base_url}{path}"
        try:
            if HAS_REQUESTS:
                resp = requests.post(url, json=data, timeout=self.timeout)
                return resp.json()
            else:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(data).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"[SmartAfter] API调用失败: {url} - {e}")
            return {"code": -1, "message": str(e)}

    def _get(self, path: str) -> dict:
        url = f"{self.base_url}{path}"
        try:
            if HAS_REQUESTS:
                resp = requests.get(url, timeout=self.timeout)
                return resp.json()
            else:
                with urllib.request.urlopen(url, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"[SmartAfter] API调用失败: {url} - {e}")
            return {"code": -1, "message": str(e)}

    # ========== 告警推送 ==========

    def push_alarm(self, detect_type: str, reason: str, level: str = "P3") -> dict:
        return self._post("/api/v1/alarms/push", {
            "device_id": self.device_id,
            "detect_type": detect_type,
            "reason": reason,
            "level": level,
        })

    def push_alarm_async(self, **kwargs):
        _executor.submit(lambda: self.push_alarm(**kwargs))

    # ========== AI 对话 ==========

    def chat_stream(self, message: str, on_chunk=None, on_done=None, device_id: str = None):
        def _stream():
            if not HAS_REQUESTS:
                if on_done:
                    on_done("需要安装requests库", None)
                return

            url = f"{self.base_url}/api/v1/ai/chat"
            data = {
                "session_id": self.session_id,
                "message": message,
                "device_id": device_id or self.device_id,
            }
            full_text = ""
            try:
                resp = requests.post(url, json=data, timeout=60, stream=True)
                for line in resp.iter_lines():
                    if not line:
                        continue
                    line = line.decode("utf-8")
                    if line.startswith("data: "):
                        try:
                            event = json.loads(line[6:])
                            if event.get("type") == "result":
                                full_text = event.get("message", "")
                                if on_chunk:
                                    on_chunk(full_text)
                            elif event.get("type") == "done":
                                self.session_id = event.get("session_id")
                                if on_done:
                                    on_done(full_text, event)
                                break
                        except json.JSONDecodeError:
                            continue
            except Exception as e:
                print(f"[SmartAfter] 流式对话失败: {e}")
                if on_done:
                    on_done(f"连接失败: {e}", None)

        _executor.submit(_stream)

    # ========== 设备健康 ==========

    def update_health(self, score: float, total: int = 0, ok: int = 0, ng: int = 0) -> dict:
        return self._post(f"/api/v1/devices/{self.device_id}/health", {
            "health_score": score,
            "total_detected": total,
            "ok_count": ok,
            "ng_count": ng,
        })

    def update_health_async(self, **kwargs):
        _executor.submit(lambda: self.update_health(**kwargs))

    # ========== 健康检查 ==========

    def check_health(self) -> bool:
        try:
            result = self._get("/health")
            return result.get("status") == "healthy"
        except Exception:
            return False

    # ========== 知识检索 ==========

    def search_knowledge(self, query: str, top_k: int = 3) -> list:
        result = self._post("/api/v1/ai/rag/search", {
            "query": query,
            "device_type": "coin_cell_assembly",
            "top_k": top_k,
        })
        return result.get("data", {}).get("results", [])


# ========== 便捷函数 ==========

_client: Optional[SmartAfterClient] = None


def get_smartafter_client() -> SmartAfterClient:
    global _client
    if _client is None:
        _client = SmartAfterClient()
    return _client


def _auto_level(detect_type: str, reason: str) -> str:
    """根据缺陷类型自动判定告警级别"""
    r = reason.lower()
    hard_materials = ("极片", "垫片", "正极壳", "负极壳", "电池壳", "硬壳", "壳体")
    if "双份" in reason or "多份" in reason:
        if any(h in reason for h in hard_materials):
            return "P1"
        return "P3"
    if any(k in r for k in ("毁损", "卡死", "碰撞", "硬物")):
        return "P1"
    return "P3"


def push_ng_alarm(detect_type: str, reason: str, level: str = None):
    """非阻塞推送NG告警"""
    if level is None:
        level = _auto_level(detect_type, reason)

    def _do():
        result = get_smartafter_client().push_alarm(detect_type, reason, level)
        if result.get("code") == 0:
            print(f"[SmartAfter] 告警已推送: [{level}] {detect_type} - {reason}")
        else:
            print(f"[SmartAfter] 告警推送失败: {result.get('message')}")

    _executor.submit(_do)


def update_device_health(total: int, ok: int, ng: int):
    """非阻塞更新设备健康度"""
    if total > 0:
        score = min(100, max(0, int(80 + (ok / total) * 20 - ng * 2)))
    else:
        score = 100

    def _do():
        result = get_smartafter_client().update_health(score, total, ok, ng)
        if result.get("code") == 0:
            print(f"[SmartAfter] 健康度更新: {score}分 (OK={ok}, NG={ng})")

    _executor.submit(_do)


# ========== AI 运维助手面板 ==========

class SmartAfterChatPanel(tk.Frame):
    """SmartAfter AI运维助手面板（嵌入扣电GUI）"""

    def __init__(self, parent, client: SmartAfterClient = None, bg="white", **kw):
        kw.pop("bg", None)
        super().__init__(parent, bg=bg, **kw)
        self.client = client or get_smartafter_client()
        self._bg = bg
        self._build_ui()
        self._check_connection()

    def _build_ui(self):
        bg = self._bg

        # 标题栏
        header = tk.Frame(self, bg="#1a1a2e", height=40)
        header.pack(fill=tk.X)
        header.pack_propagate(False)

        tk.Label(header, text="SmartAfter AI运维助手",
                 font=("微软雅黑", 12, "bold"), fg="#409eff", bg="#1a1a2e"
                 ).pack(side=tk.LEFT, padx=10, pady=5)

        self.status_label = tk.Label(header, text="检查中...",
                                     font=("微软雅黑", 9), fg="#999", bg="#1a1a2e")
        self.status_label.pack(side=tk.RIGHT, padx=10, pady=5)

        # 对话区
        self.chat_box = scrolledtext.ScrolledText(
            self, wrap=tk.WORD, state=tk.DISABLED,
            bg="#f5f7fa", font=("微软雅黑", 10),
        )
        self.chat_box.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self._append_message("assistant",
            "您好！我是SmartAfter智能运维助手。\n\n"
            "我可以帮您：\n"
            "• 分析视觉检测NG的根因\n"
            "• 查询设备状态和维修SOP\n"
            "• 生成设备健康评估报告\n\n"
            "输入问题或点击下方快捷按钮开始。")

        # 快捷问题
        quick_frame = tk.Frame(self, bg=bg)
        quick_frame.pack(fill=tk.X, padx=5, pady=(0, 5))
        for q in ["这台设备健康吗？", "最近有什么告警？", "隔膜偏位怎么处理？", "电解液不足的原因"]:
            btn = tk.Button(quick_frame, text=q, font=("微软雅黑", 9),
                           relief=tk.GROOVE, cursor="hand2",
                           command=lambda x=q: self._ask(x))
            btn.pack(side=tk.LEFT, padx=2)

        # 输入区
        input_frame = tk.Frame(self, bg=bg)
        input_frame.pack(fill=tk.X, padx=5, pady=5)

        self.input_entry = tk.Entry(input_frame, font=("微软雅黑", 11), relief=tk.SOLID, bd=1)
        self.input_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        self.input_entry.bind("<Return>", lambda e: self._send())

        self.send_btn = tk.Button(input_frame, text="发送", font=("微软雅黑", 10, "bold"),
                                  bg="#409eff", fg="white", cursor="hand2",
                                  activebackground="#66b1ff", command=self._send)
        self.send_btn.pack(side=tk.RIGHT)

        self.footer_label = tk.Label(self, text="", font=("微软雅黑", 8), fg="#999", bg=bg, anchor=tk.W)
        self.footer_label.pack(fill=tk.X, padx=5, pady=(0, 2))

        self.chat_box.tag_config("user_prefix", foreground="#409eff",
                                 font=("微软雅黑", 9, "bold"))
        self.chat_box.tag_config("user_text", foreground="#333",
                                 font=("微软雅黑", 10))
        self.chat_box.tag_config("ai_prefix", foreground="#67c23a",
                                 font=("微软雅黑", 9, "bold"))
        self.chat_box.tag_config("ai_text", foreground="#333",
                                 font=("微软雅黑", 10))

    def _check_connection(self):
        def check():
            if self.client.check_health():
                self.status_label.config(text="● 在线", fg="#67c23a")
            else:
                self.status_label.config(text="● 离线", fg="#f56c6c")
        _executor.submit(check)

    def _ask(self, question: str):
        self.input_entry.delete(0, tk.END)
        self.input_entry.insert(0, question)
        self._send()

    def _send(self):
        question = self.input_entry.get().strip()
        if not question:
            return
        self.input_entry.delete(0, tk.END)
        self._append_message("user", question)
        self._append_message("assistant", "思考中...", tag="loading")
        self.send_btn.config(state=tk.DISABLED)
        self.footer_label.config(text="AI正在分析...")

        full_text = [""]

        def on_chunk(text):
            full_text[0] = text

        def on_done(text, event):
            self.after(0, lambda: self._finish_response(text, event))

        self.client.chat_stream(question, on_chunk=on_chunk, on_done=on_done)

    def _finish_response(self, text: str, event):
        self.send_btn.config(state=tk.NORMAL)
        self.chat_box.config(state=tk.NORMAL)
        last_idx = self.chat_box.index("end-2l")
        self.chat_box.delete(last_idx, tk.END)
        self._append_message_raw("assistant", text)
        self.chat_box.config(state=tk.DISABLED)
        self.chat_box.see(tk.END)

        duration = event.get("total_duration_ms", 0) if event else 0
        agents = event.get("agents_called", []) if event else []
        agent_names = ", ".join([a["name"] for a in agents]) if agents else "直接回复"
        self.footer_label.config(text=f"已调用: {agent_names} | 耗时: {duration}ms")

    def _append_message(self, role: str, text: str, tag: str = None):
        self.chat_box.config(state=tk.NORMAL)
        self._append_message_raw(role, text)
        self.chat_box.config(state=tk.DISABLED)
        self.chat_box.see(tk.END)

    def _append_message_raw(self, role: str, text: str):
        timestamp = datetime.now().strftime("%H:%M:%S")
        if role == "user":
            self.chat_box.insert(tk.END, f"[{timestamp}] 你:\n", "user_prefix")
            self.chat_box.insert(tk.END, f"{text}\n\n", "user_text")
        else:
            self.chat_box.insert(tk.END, f"[{timestamp}] AI:\n", "ai_prefix")
            self.chat_box.insert(tk.END, f"{text}\n\n", "ai_text")

    def show_ng_analysis(self, detect_type: str, reason: str):
        """检测到NG时自动触发AI分析"""
        msg = f"检测到NG: {detect_type} - {reason}"
        self._append_message("user", msg)
        question = f"扣电{detect_type}出现NG: {reason}。可能的原因是什么？如何处理？"

        def on_done(text, event):
            self.after(0, lambda: self._append_message("assistant", text))

        self.client.chat_stream(question, on_chunk=None, on_done=on_done)


if __name__ == "__main__":
    print("SmartAfter 集成模块测试")
    client = SmartAfterClient()
    print(f"健康检查: {client.check_health()}")
    print(f"告警推送: {client.push_alarm('test', '集成测试')}")
