# -*- coding: utf-8 -*-
"""
BatteryAgent - 扣式电池检测系统智能助手
基于本地 Qwen2.5-0.5B-Instruct 模型

功能模块：
  1. NG原因解释器
  2. 班末报告生成器
  3. 检测参数顾问
  4. 操作问答助手（RAG）
  5. 异常模式预警

使用方式：
  agent = BatteryAgent(model_path)
  explanation = agent.explain_ng(facts)
"""

import os
import re
import threading
import time
from typing import Dict, List, Optional, Tuple

# ===================== 后处理工具函数 =====================

# 生成终止标记列表（遇到这些就截断）
_STOP_MARKERS = [
    "<|endoftext|>",
    "Human:", "User:", "Assistant:",
    "人类：", "用户：", "助手：",
    "答案：", "回答：", "答：",
    "请注意我无法", "请查看图片", "请提供图片",
    "这是一个", "以下是一个", "根据以上信息",
    "希望对你有帮助", "如有疑问", "如有问题",
    "如果你需要", "如果你有任何",
]


def _clean_response(text: str, max_chars: int = 80) -> str:
    """
    清理LLM输出：
    1. 去掉模板标记 <|im_start|> <|im_end|> <|endoftext|>
    2. 截断到stop markers（防止模型继续胡说）
    3. 截断到第一句话
    4. 清理空白、限制长度
    """
    if not text:
        return ""
    
    # 去掉模板标记
    text = text.replace("<|im_start|>", "").replace("<|im_end|>", "")
    text = text.replace("<|im_start|", "").replace("<|im_end|", "")
    
    # 去掉系统预设的重复前缀
    text = re.sub(r"^(Human|User|Assistant|系统|用户|助手)[:：]\s*", "", text, flags=re.I)
    
    # 截断到stop markers
    for marker in _STOP_MARKERS:
        idx = text.find(marker)
        if idx >= 0:
            text = text[:idx]
            break
    
    # 去掉输入复述
    markers = ["检测结果显示", "检测事实", "数据：", "Input:", "输入：", "操作员问：", "相关知识："]
    for marker in markers:
        idx = text.find(marker)
        if idx > 5:
            text = text[:idx]
            break
    
    # 截断到列表标记（模型常胡编列表）
    list_markers = [" 1.", " 2.", " 3.", " (1)", " (2)", "①", "②", "③", "第一步", "第二步"]
    for marker in list_markers:
        idx = text.find(marker)
        if idx > 5:
            text = text[:idx]
            break
    
    # 截断到第一句话（只用中文标点，避免小数点"87.3"误判）
    sentence_ends = ["!", "?", "！", "？", "。", "；"]
    best_end = -1
    for end in sentence_ends:
        idx = text.rfind(end, 0, max_chars)
        if idx > best_end:
            best_end = idx
    
    # 如果没有中文标点，再尝试英文句号（但要排除数字后的小数点）
    if best_end < 0:
        # 找". "或句末的"."
        for m in re.finditer(r'(?<!\d)\.(?!\d)', text[:max_chars]):
            best_end = max(best_end, m.start())
    
    if best_end > 10:
        text = text[:best_end + 1]
    else:
        text = text[:max_chars]
    
    # 清理空白
    text = text.strip()
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" '"'"'"")
    
    return text


def _facts_to_text(facts: Dict) -> str:
    """将事实字典格式化为文本列表"""
    lines = []
    for k, v in facts.items():
        if v is None or v == "":
            continue
        # 中文键名转换
        name_map = {
            "material": "物料",
            "defect": "缺陷类型",
            "confidence": "置信度",
            "position": "位置偏差",
            "history_ng_rate": "近期NG率",
            "last_ok_time": "上次OK时间",
            "current_threshold": "当前阈值",
            "optimal_range": "建议阈值区间",
            "trend": "趋势",
            "total": "检测总数",
            "ok": "OK数量",
            "ng": "NG数量",
            "ng_breakdown": "NG分布",
            "top_problem": "主要问题",
            "shift": "班次",
            "operator": "操作员",
            "anomalies": "异常项",
        }
        name = name_map.get(k, k)
        lines.append(f"- {name}：{v}")
    return "\n".join(lines)


# ===================== 知识库管理 =====================

DEFAULT_KNOWLEDGE_BASE = """【隔膜检测】
- 标准阈值范围：0.70~0.80
- 对位偏移超过2mm判NG
- 常见NG原因：夹具定位销松动、来料歪斜、真空吸力不足、传送带速度不稳
- 处置步骤：先检查左侧定位销 → 查真空表读数 → 观察来料方向

【二维码检测】
- 要求：清晰可读，对比度大于50
- 模糊常见原因：打印头老化、相机焦距偏移、光源亮度不足
- 处置步骤：清洁打印头 → 重新调相机焦距 → 检查光源

【壳体检测】
- 凹陷标准：深度超过0.1mm判NG
- 常见原因：运输碰撞、模具磨损、抓取力度过大
- 处置步骤：检查上料机械手 → 观察模具表面

【垫片检测】
- 缺失判NG标准：真空吸盘未吸到物料
- 常见原因：振动盘送料异常、物料用完、双片叠放
- 处置步骤：检查振动盘振幅 → 确认料仓余量 → 调整分离吹气

【日保养】
- 每天早上开机后必须校准相机
- 检查光源亮度是否正常（标准值80%以上）
- 清理传送带上的碎屑和残留物
- 检查各传感器指示灯状态

【周保养】
- 清洁所有相机镜头
- 检查并紧固各夹具螺丝
- 校准所有定位销位置
- 备份检测参数配置

【常见误区】
- 不要频繁调整阈值，每次调整后至少观察20件再判断
- NG率高不一定是参数问题，先检查来料质量
- 连续NG时先停机检查，不要盲目继续检测
"""


def _load_knowledge_base(path: Optional[str] = None) -> str:
    """加载知识库，支持外部文件"""
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    return DEFAULT_KNOWLEDGE_BASE


# ===================== 历史统计 =====================

def _count_recent_defects(defect_keyword: str, days: int = 7, csv_path: Optional[str] = None) -> int:
    """
    统计最近N天内某缺陷出现的次数
    读取 inspection_history.csv（默认在用户目录下）
    """
    if csv_path is None:
        # 尝试多个常见位置
        search_paths = [
            os.path.join(os.getcwd(), "inspection_history.csv"),
            os.path.join(os.path.expanduser("~"), "inspection_history.csv"),
            os.path.join(os.path.expanduser("~"), "Desktop", "inspection_history.csv"),
            os.path.join(os.path.expanduser("~"), "agent生成", "inspection_history.csv"),
        ]
        csv_path = None
        for p in search_paths:
            if os.path.exists(p):
                csv_path = p
                break
        if csv_path is None:
            return 0
    
    try:
        import csv
        from datetime import datetime, timedelta
        cutoff = datetime.now() - timedelta(days=days)
        count = 0
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # 尝试多种时间列名
                time_str = row.get("时间", row.get("timestamp", row.get("date", "")))
                if not time_str:
                    continue
                try:
                    # 兼容 ISO 格式和常见格式
                    t = datetime.fromisoformat(time_str.replace("Z", "+00:00"))
                except Exception:
                    continue
                if t < cutoff:
                    continue
                # 检查缺陷列是否包含关键词
                defects = row.get("缺陷", row.get("defects", row.get("defect", "")))
                if defect_keyword in defects:
                    count += 1
        return count
    except Exception:
        return 0


# ===================== NG缺陷规则映射 =====================

REASON_MAP = {
    "对位偏移": {
        "reason": "吸嘴可能歪了或者老化，或真空泵吸力不足",
        "action": "检查吸嘴状态和泵吸力",
        "threshold": 3,
    },
    "二维码模糊": {
        "reason": "磨损大或者焦距偏移",
        "action": "检查清晰度，或检查正极壳磨损情况",
        "threshold": 3,
    },
    "壳体凹陷": {
        "reason": "弹夹卡顿或者物料来源问题",
        "action": "检查弹夹和来料质量",
        "threshold": 3,
    },
    "凹陷": {  # 别名
        "reason": "弹夹卡顿或者物料来源问题",
        "action": "检查弹夹和来料质量",
        "threshold": 3,
    },
    "缺失": {
        "reason": "振动盘送料异常或料仓已空",
        "action": "检查振动盘振幅和料仓余量",
        "threshold": 3,
    },
    "垫片缺失": {
        "reason": "振动盘送料异常或料仓已空",
        "action": "检查振动盘振幅和料仓余量",
        "threshold": 3,
    },
    "隔膜丢失": {
        "reason": "真空吸力不足或来料歪斜",
        "action": "查真空表读数，观察来料方向",
        "threshold": 3,
    },
    "正极片不规整": {
        "reason": "极片裁切尺寸超差或叠片时受力变形",
        "action": "检查极片裁切模具，或叠片工位压力",
        "threshold": 3,
    },
    "正极片缺损": {
        "reason": "来料边缘破损或搬运过程磕碰",
        "action": "检查上游极片外观，减少搬运碰撞",
        "threshold": 3,
    },
    "正极片缺失": {
        "reason": "吸嘴未吸起极片或料盒已空",
        "action": "检查真空吸嘴状态和料盒余量",
        "threshold": 3,
    },
}


def _retrieve_knowledge(query: str, knowledge_base: str, top_k: int = 5) -> str:
    """
    简单关键词检索（0.5B场景够用，无需向量数据库）
    使用单字匹配 + 标题章节加分，避免整句匹配不到或匹配过多的问题
    """
    # 提取所有中文字符作为关键词（去掉单字停用词）
    stop_chars = {"的", "了", "是", "在", "和", "吗", "怎", "么", "何", "为", "什", "请", "你", "我", "呢", "吗", "调", "查", "检", "处", "置", "要", "做", "怎", "办", "上", "下", "中", "有", "无", "不", "可", "能", "会", "需", "应", "该", "先", "后", "再", "时", "下", "内", "外"}
    chars = set(re.findall(r"[\u4e00-\u9fa5]", query)) - stop_chars
    
    if not chars:
        return "未找到相关知识。"
    
    # 逐行匹配：标题行参与评分（同主题条目获得章节加分）
    lines = knowledge_base.strip().split("\n")
    scored_lines = []
    section_score = 0
    
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("【"):
            # 标题行：计算章节匹配分，但不加入结果
            section_score = sum(1 for c in chars if c in line)
            continue
        
        score = sum(1 for c in chars if c in line)
        score += section_score  # 加上同章节匹配分
        
        if score > 0:
            scored_lines.append((score, line))
    
    # 按匹配度排序，取前top_k
    scored_lines.sort(key=lambda x: x[0], reverse=True)
    results = [line for _, line in scored_lines[:top_k]]
    
    return "\n".join(results) if results else "未找到相关知识。"


# ===================== 主类：BatteryAgent =====================

class BatteryAgent:
    """
    扣电检测智能助手
    
    使用示例：
        agent = BatteryAgent(r"E:\\models\\qwen2.5-0.5b-instruct-q4_k_m.gguf")
        
        # NG解释
        facts = {
            "material": "隔膜",
            "defect": "对位偏移",
            "confidence": 87.3,
            "position": "向左偏3mm",
        }
        print(agent.explain_ng(facts))
        
        # 班末报告
        report_facts = {
            "total": 342, "ok": 318, "ng": 24,
            "ng_breakdown": "对位偏移15件、二维码模糊9件",
            "top_problem": "隔膜对位偏移",
        }
        print(agent.generate_report(report_facts))
    """
    
    def __init__(
        self,
        model_path: str,
        knowledge_base_path: Optional[str] = None,
        threads: int = 4,
        max_tokens_default: int = 80,
    ):
        """
        参数:
            model_path: GGUF模型文件完整路径
            knowledge_base_path: 知识库txt文件路径（可选）
            threads: CPU推理线程数
            max_tokens_default: 默认最大生成token数
        """
        self.model_path = model_path
        self.model_dir = os.path.dirname(model_path)
        self.model_file = os.path.basename(model_path)
        self.threads = threads
        self.max_tokens_default = max_tokens_default
        
        # 状态
        self.llm = None
        self.llm_ready = False
        self.load_error = None
        
        # 知识库
        self.knowledge_base = _load_knowledge_base(knowledge_base_path)
        
        # 尝试同步加载（如果路径存在）
        if os.path.exists(model_path):
            self._load_model()
        else:
            self.load_error = f"模型文件不存在: {model_path}"
    
    def _load_model(self):
        """加载GPT4All模型"""
        try:
            from gpt4all import GPT4All
            self.llm = GPT4All(
                self.model_file,
                model_path=self.model_dir,
                allow_download=False,
            )
            self.llm_ready = True
        except ModuleNotFoundError:
            import sys
            self.load_error = (
                f"未找到 gpt4all 模块。当前Python: {sys.executable}\n"
                f"请用安装过gpt4all的Python运行，或执行: {sys.executable} -m pip install gpt4all"
            )
            self.llm_ready = False
        except Exception as e:
            self.load_error = str(e)
            self.llm_ready = False
    
    def reload(self):
        """重新加载模型（用于模型文件更新后）"""
        self._load_model()
    
    # ---------- 核心：Prompt构建与生成 ----------
    
    def _build_prompt(
        self,
        system_role: str,
        facts: Dict,
        instruction: str,
    ) -> str:
        """
        构建Qwen2.5-Instruct标准对话格式的prompt
        """
        facts_text = _facts_to_text(facts) if facts else ""
        
        if facts_text:
            user_content = f"检测事实：\n{facts_text}\n\n{instruction}"
        else:
            user_content = instruction
        
        return (
            f"<|im_start|>system\n{system_role}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    
    def _generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: float = 0.3,
        top_k: int = 40,
        clean_max_chars: int = 120,
    ) -> str:
        """
        调用LLM生成 + 后处理清理
        """
        if not self.llm_ready or self.llm is None:
            return f"[LLM未就绪: {self.load_error or '模型未加载'}]"
        
        try:
            max_tokens = max_tokens or self.max_tokens_default
            
            response = self.llm.generate(
                prompt,
                max_tokens=max_tokens,
                temp=temperature,
                top_k=top_k,
            )
            
            return _clean_response(response, max_chars=clean_max_chars)
        
        except Exception as e:
            return f"[生成失败: {str(e)}]"
    
    # ---------- 功能1：NG原因解释器 ----------
    
    def explain_ng(self, facts: Dict, max_chars: int = 80) -> str:
        """
        混合模式NG解释：
        1. 已知缺陷 → Python直接拼接结论（100%准确，零延迟）
        2. 未知缺陷 → LLM兜底推理
        """
        material = facts.get("material", "未知物料")
        defect = facts.get("defect", "未知缺陷")
        history_count = facts.get("history_count", 0)
        
        # ---------- 已知缺陷：Python直接拼接 ----------
        if defect in REASON_MAP:
            info = REASON_MAP[defect]
            # 避免 material 和 defect 重复（如 material="壳体" + defect="壳体凹陷"）
            if material in defect:
                desc = defect
            else:
                desc = f"{material}{defect}"
            result = f"{desc}，{info['reason']}，{info['action']}。"
            if history_count >= info["threshold"]:
                result += f"（本周已出现{history_count}次）"
            return result
        
        # ---------- 未知缺陷：不再走LLM，返回标准提示 ----------
        return f"未收录缺陷类型：{defect}，请检查设备及来料。"
    
    # ---------- 功能2：班末报告生成器 ----------
    
    def generate_report(self, facts: Dict, max_chars: int = 80) -> str:
        """
        班末报告：Python直接拼接模板，不走LLM（0.5B写总结会加废话）
        """
        shift = facts.get("shift", "本班")
        total = facts.get("total", 0)
        ok = facts.get("ok", 0)
        ng = facts.get("ng", 0)
        top = facts.get("top_problem", "")
        trend = facts.get("trend", "")
        ng_breakdown = facts.get("ng_breakdown", "")
        
        parts = [f"{shift}共检{total}件，NG{ng}件。"]
        
        if top:
            parts.append(f"主要是{top}。")
        elif ng_breakdown:
            parts.append(f"NG分布：{ng_breakdown}。")
        
        if trend:
            parts.append(f"趋势：{trend}。")
        
        # 根据top_problem推荐检查点
        check_map = {
            "对位偏移": "下一班先查吸嘴和泵吸力。",
            "二维码模糊": "下一班检查打印头和焦距。",
            "壳体凹陷": "下一班检查弹夹和来料。",
            "缺失": "下一班检查振动盘和料仓。",
            "隔膜丢失": "下一班查真空吸力和来料方向。",
        }
        for k, v in check_map.items():
            if k in (top or ng_breakdown):
                parts.append(v)
                break
        else:
            if ng > 0:
                parts.append("下一班留意主要问题。")
        
        result = "".join(parts)
        return result[:max_chars]
    
    # ---------- 功能3：检测参数顾问 ----------
    
    def advise_params(self, facts: Dict, max_chars: int = 80) -> str:
        """
        参数调整建议：Python直接拼接模板，不走LLM
        """
        material = facts.get("material", "")
        current = facts.get("current_threshold", "")
        optimal = facts.get("optimal_range", "")
        trend = facts.get("trend", "")
        direction = facts.get("suggested_direction", "")
        
        parts = []
        if material:
            parts.append(f"{material}")
        if direction:
            parts.append(f"阈值建议{direction}")
        elif current and optimal:
            parts.append(f"阈值建议从{current}调到{optimal}")
        elif current:
            parts.append(f"当前阈值{current}")
        
        if trend:
            parts.append(f"，{trend}")
        
        parts.append("，请观察后判断。")
        
        result = "".join(parts)
        return result[:max_chars]
    
    # ---------- 功能4：操作问答助手（RAG） ----------
    
    def answer_question(self, question: str, max_chars: int = 80) -> str:
        """
        回答操作员的常见问题（基于知识库RAG）
        
        0.5B模型在问答场景下instruction following极弱，容易胡编。
        因此采用"RAG检索 + 直接返回"策略，不走LLM生成，确保100%准确。
        
        示例:
            agent.answer_question("隔膜阈值怎么调？")
            agent.answer_question("早上开机要做什么？")
        """
        # RAG检索（只取最相关的1条，避免混入低分误匹配）
        knowledge = _retrieve_knowledge(question, self.knowledge_base, top_k=1)
        
        # 提取并清理知识条目
        knowledge_lines = [l.strip("- ").strip() for l in knowledge.split("\n") if l.strip()]
        if not knowledge_lines:
            return "请查阅《设备操作手册》或联系工艺工程师。"
        
        # 直接返回知识库内容（工厂场景下准确性优先于自然度）
        return " ".join(knowledge_lines)
    
    # ---------- 功能5：异常模式预警 ----------
    
    def warn_anomaly(self, facts: Dict, max_chars: int = 80) -> str:
        """
        异常预警：Python直接拼接，不走LLM
        """
        anomalies = facts.get("anomalies", "")
        material = facts.get("material", "")
        severity = facts.get("severity", "")
        
        parts = []
        if severity == "高":
            parts.append("【紧急】")
        elif severity == "中":
            parts.append("【注意】")
        
        if anomalies:
            parts.append(f"{anomalies}。")
        
        if material:
            parts.append(f"{material}检测异常，")
        
        parts.append("建议立即停机检查！")
        
        result = "".join(parts)
        return result[:max_chars]
    
    # ---------- 批量/便捷接口 ----------
    
    def quick_ng_explain(
        self,
        material: str,
        defect: str,
        confidence: float,
        **kwargs,
    ) -> str:
        """
        快捷接口：传入基本参数自动生成解释
        """
        facts = {
            "material": material,
            "defect": defect,
            "confidence": confidence,
        }
        facts.update(kwargs)
        return self.explain_ng(facts)
    
    def health_check(self) -> Tuple[bool, str]:
        """
        健康检查：返回 (是否就绪, 状态信息)
        """
        if self.llm_ready:
            return True, "Agent就绪（LLM+知识库）"
        if self.load_error:
            return True, f"Agent就绪（仅知识库问答，LLM未加载: {self.load_error})"
        return False, "Agent未就绪"


# ===================== 与v4.5集成接口 =====================

def create_agent_background(
    model_path: str,
    callback=None,
):
    """
    后台线程创建Agent（不阻塞UI）
    
    参数:
        model_path: 模型文件路径
        callback: 加载完成后的回调函数，接收agent实例
    
    使用示例:
        def on_ready(agent):
            if agent.ready:
                print("Agent加载成功")
            else:
                print("Agent加载失败")
        
        create_agent_background(r"E:\\models\\qwen2.5-0.5b.gguf", on_ready)
    """
    def _load():
        agent = BatteryAgent(model_path)
        if callback:
            callback(agent)
    
    thread = threading.Thread(target=_load, daemon=True)
    thread.start()
    return thread


# ===================== 独立测试入口 =====================

if __name__ == "__main__":
    import io
    import sys
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    
    # 默认模型路径（根据实际环境修改）
    DEFAULT_MODEL = r"C:\Users\32333\agent生成\models\qwen\Qwen2___5-0___5B-Instruct-GGUF\qwen2.5-0.5b-instruct-q4_k_m.gguf"
    
    print("=" * 70)
    print("BatteryAgent 功能验证")
    print("=" * 70)
    
    # 如果没有模型文件，用提示信息
    if not os.path.exists(DEFAULT_MODEL):
        print(f"\n[ERROR] 模型文件不存在: {DEFAULT_MODEL}")
        print("请先下载模型文件，或修改 DEFAULT_MODEL 路径")
        sys.exit(1)
    
    print("\n[1/5] 初始化Agent...")
    agent = BatteryAgent(DEFAULT_MODEL)
    ok, msg = agent.health_check()
    print(f"   状态: {msg}")
    
    if not ok:
        sys.exit(1)
    
    # 测试1: NG解释器
    print("\n[2/5] NG原因解释器")
    print("-" * 70)
    test_cases = [
        {"material": "隔膜", "defect": "对位偏移", "confidence": 87.3, "position": "向左偏3mm", "technical_reason": "夹具定位销可能松动"},
        {"material": "壳体", "defect": "凹陷", "confidence": 91.2, "history_ng_rate": "15%", "technical_reason": "上料机械手抓取力度可能过大"},
        {"material": "垫片", "defect": "缺失", "confidence": 95.8, "technical_reason": "振动盘送料异常或料仓已空"},
    ]
    for i, facts in enumerate(test_cases, 1):
        t0 = time.time()
        result = agent.explain_ng(facts)
        print(f"   {i}. [{facts['material']}-{facts['defect']}] {result}")
        print(f"      (耗时: {time.time()-t0:.2f}s)")
    
    # 测试2: 班末报告
    print("\n[3/5] 班末报告生成")
    print("-" * 70)
    report_facts = {
        "shift": "早班",
        "operator": "张三",
        "total": 342,
        "ok": 318,
        "ng": 24,
        "ng_breakdown": "对位偏移15件、二维码模糊9件",
        "top_problem": "隔膜对位偏移",
    }
    t0 = time.time()
    report = agent.generate_report(report_facts)
    print(f"   {report}")
    print(f"   (耗时: {time.time()-t0:.2f}s)")
    
    # 测试3: 参数顾问
    print("\n[4/5] 检测参数顾问")
    print("-" * 70)
    param_facts = {
        "material": "隔膜",
        "current_threshold": 0.75,
        "optimal_range": "0.78~0.82",
        "correlation": -0.42,
        "trend": "最近10次NG率上升8%",
    }
    t0 = time.time()
    advice = agent.advise_params(param_facts)
    print(f"   {advice}")
    print(f"   (耗时: {time.time()-t0:.2f}s)")
    
    # 测试4: 操作问答
    print("\n[5/5] 操作问答助手")
    print("-" * 70)
    questions = [
        "隔膜阈值怎么调？",
        "早上开机要做什么？",
        "二维码模糊怎么办？",
    ]
    for q in questions:
        t0 = time.time()
        ans = agent.answer_question(q)
        print(f"   Q: {q}")
        print(f"   A: {ans}")
        print(f"      (耗时: {time.time()-t0:.2f}s)")
    
    print("\n" + "=" * 70)
    print("验证完成")
    print("=" * 70)
