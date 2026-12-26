# -*- coding: utf-8 -*-
"""遥感影像时空智能分析系统 · 核心逻辑层（不依赖 Streamlit）

包含：
- call_qwen_vl             通义千问 VL 调用（超时 + 重试 + 结构化返回）
- compute_change_metrics   像素级变化指标（工具）
- search_knowledge         轻量知识检索（RAG 溯源）
- TOOLS / run_with_tools   工具调用协议与多步工具循环（Agent 执行器）
- verify_single / verify_change  规则校验（Agent 校验器）

app.py 只负责界面；本模块可单独单元测试。
"""
from __future__ import annotations

import base64
import json
import re
import time
from typing import Callable, Optional

import numpy as np
from PIL import Image

# ==========================================
# 0. 常量
# ==========================================
URL = (
    "https://dashscope.aliyuncs.com/api/v1/services/aigc/"
    "multimodal-generation/generation"
)
DEFAULT_MODEL = "qwen3.8-flash"

SINGLE_FIELDS = ("【主要地物】", "【空间分布】", "【时空推断】")
CHANGE_FIELDS = (
    "【定量估算】",
    "【水体变化】",
    "【植被/农田变化】",
    "【建筑/人造地物】",
    "【综合结论】",
)


# ==========================================
# 1. 模型调用
# ==========================================
def call_qwen_vl(
    api_key: str,
    model_name: str,
    image_bytes: bytes,
    prompt_text: str,
    max_retries: int = 2,
    timeout: float = 60.0,
    url: str = URL,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[Optional[str], Optional[str]]:
    """调用通义千问 VL，返回 (text, error)；成功时 error 为 None。

    429/5xx/网络异常按指数退避重试；4xx（鉴权、参数错误）不重试。
    """
    if not api_key or api_key.strip() in ("", "你的key"):
        return None, "未配置 DASHSCOPE_API_KEY"

    try:
        import requests
    except Exception as exc:  # 延迟导入，便于无 requests 环境跑单元测试
        return None, f"缺少 requests 依赖：{exc}"

    img_base64 = base64.b64encode(image_bytes).decode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
    }
    data = {
        "model": model_name,
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"image": f"data:image/jpeg;base64,{img_base64}"},
                        {"text": prompt_text},
                    ],
                }
            ]
        },
        "parameters": {"temperature": 0.2},
    }

    last_error = ""
    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=data, timeout=timeout)
            try:
                result = resp.json()
            except Exception:
                result = {}
            if resp.status_code == 200 and isinstance(result, dict) and "output" in result:
                content = result["output"]["choices"][0]["message"]["content"]
                if isinstance(content, list):
                    text = "\n".join(
                        str(c.get("text", ""))
                        for c in content
                        if isinstance(c, dict)
                    ).strip()
                else:
                    text = str(content).strip()
                if text:
                    return text, None
                last_error = "响应中没有文本内容"
            elif resp.status_code in (429, 500, 502, 503, 504):
                last_error = f"HTTP {resp.status_code}"
            else:
                detail = (
                    json.dumps(result, ensure_ascii=False)[:300]
                    if result
                    else resp.text[:300]
                )
                return None, f"API错误({resp.status_code})：{detail}"
        except requests.RequestException as exc:
            last_error = f"网络失败：{exc}"
        if attempt < max_retries:
            sleep_fn(1.5 * (2 ** attempt))
    return None, last_error or "未知错误"


# ==========================================
# 2. 像素级变化指标（工具）
# ==========================================
def compute_change_metrics(tile_a: Image.Image, tile_b: Image.Image) -> dict:
    """对两期切片做像素差分，给出供模型和校验器参考的定量指标。"""
    a = np.asarray(tile_a.convert("RGB"), dtype=np.float32)
    b = np.asarray(
        tile_b.convert("RGB").resize(tile_a.size), dtype=np.float32
    )
    diff = np.abs(a - b).mean(axis=2)
    exg_a = float((2 * a[..., 1] - a[..., 0] - a[..., 2]).mean())
    exg_b = float((2 * b[..., 1] - b[..., 0] - b[..., 2]).mean())
    return {
        "changed_pixel_ratio": round(float((diff > 30).mean() * 100), 2),
        "mean_abs_diff": round(float(diff.mean()), 2),
        "brightness_delta": round(float(b.mean() - a.mean()), 2),
        "vegetation_index_delta": round(exg_b - exg_a, 2),
    }


# ==========================================
# 3. 知识库与检索（RAG 溯源）
# ==========================================
KB = [
    {
        "id": "K1",
        "title": "华北10月物候",
        "source": "《中国农作物物候历》(节选)",
        "tags": ["北京", "河北", "10月", "物候", "农田", "玉米", "冬小麦"],
        "text": "华北平原10月为深秋：夏玉米已收获、冬小麦陆续播种，落叶阔叶林开始变黄，常绿针叶林保持深绿，农田多呈黄褐与绿色相间。",
    },
    {
        "id": "K2",
        "title": "渤海湾秋季水体",
        "source": "《近海海洋环境图集》(节选)",
        "tags": ["渤海", "10月", "秋季", "水体", "潮滩", "海岸带"],
        "text": "10月进入秋季枯水期，海面风浪减小，河口潮滩泥沙易淤积；近岸水体偏浅绿常与泥沙悬浮或藻类有关，河床可能局部出露。",
    },
    {
        "id": "K3",
        "title": "解译标志-建筑",
        "source": "《遥感解译标志手册》(自编)",
        "tags": ["建筑", "地物", "纹理", "阴影", "居住区", "厂房"],
        "text": "建筑区呈规则矩形几何、成片网格道路，屋顶多为彩色或灰白色斑块并带阴影；高层建筑有长阴影，工业厂房多为大跨度规整屋顶。",
    },
    {
        "id": "K4",
        "title": "解译标志-水体",
        "source": "《遥感解译标志手册》(自编)",
        "tags": ["水体", "河流", "湖泊", "光谱", "浑浊"],
        "text": "清水在近红外波段强吸收呈暗色，泥沙水体偏浅绿或浑浊；河流呈带状弯曲纹理，湖泊、水库边界较清晰且形状不规则。",
    },
    {
        "id": "K5",
        "title": "解译标志-农田",
        "source": "《遥感解译标志手册》(自编)",
        "tags": ["农田", "耕地", "纹理", "作物", "斑块"],
        "text": "农田多呈规则条带或矩形斑块，边界清晰、排列成网格，颜色随作物与季节变化；与林地的自然不规则纹理不同。",
    },
    {
        "id": "K6",
        "title": "解译标志-道路与交通走廊",
        "source": "《遥感解译标志手册》(自编)",
        "tags": ["道路", "高速公路", "铁路", "交通", "线性"],
        "text": "道路呈连续线性带状纹理，高速公路较宽且有立交节点，铁路多呈平滑长直线并伴随路基；交通走廊常切割农田或林地斑块。",
    },
    {
        "id": "K7",
        "title": "解译标志-林地与植被",
        "source": "《遥感解译标志手册》(自编)",
        "tags": ["林地", "植被", "森林", "绿化", "纹理"],
        "text": "林地多呈不规则片状、颜色随季节由深绿转为黄褐，山地林地常沿等高线分布；城市绿化呈人工规则斑块。",
    },
    {
        "id": "K8",
        "title": "解译标志-滩涂与裸地",
        "source": "《遥感解译标志手册》(自编)",
        "tags": ["滩涂", "裸地", "潮滩", "泥沙", "河床"],
        "text": "滩涂与裸地反射率高，呈灰白、灰褐色；河口潮滩上常可见潮沟水系纹理，枯水期河床大面积出露。",
    },
    {
        "id": "K9",
        "title": "黄河口湿地特征",
        "source": "《黄河三角洲湿地保护报告》(节选)",
        "tags": ["黄河口", "三角洲", "湿地", "10月", "芦苇", "枯水期"],
        "text": "黄河三角洲10月为秋季枯水期，河床大面积出露，潮滩淤积，滨海芦苇等植被开始枯黄，河口湿地与浅滩水体交错。",
    },
    {
        "id": "K10",
        "title": "福建丘陵与晚稻物候",
        "source": "《中国农作物物候历》(节选)",
        "tags": ["福建", "丘陵", "10月", "晚稻", "茶园", "柑橘"],
        "text": "福建10月晚稻处于灌浆至成熟期，茶园、柑橘园常绿，农田呈黄绿相间；丘陵地带常见梯田、茶园沿等高线分布。",
    },
    {
        "id": "K11",
        "title": "深圳城市扩张与植被",
        "source": "《珠三角城市遥感变化研究》(节选)",
        "tags": ["深圳", "城市扩张", "变化检测", "建筑", "填海"],
        "text": "深圳属亚热带季风气候植被常绿，季节差异相对较小；2000年前后建设速度极快，变化多来自城市扩张、填海造陆与新增建筑。",
    },
    {
        "id": "K12",
        "title": "长江流域秋季特征",
        "source": "《中国地理志》(节选)",
        "tags": ["长江", "上海", "10月", "水稻", "枯水期"],
        "text": "长江中下游10月为秋季，水稻收获，河湖逐渐进入枯水期，水体面积可能收缩，城市建成区与农田、河道交错分布。",
    },
    {
        "id": "K13",
        "title": "东北平原10月物候",
        "source": "《中国农作物物候历》(节选)",
        "tags": ["东北", "10月", "玉米", "水稻", "落叶林"],
        "text": "东北平原10月为深秋，玉米、水稻收获，落叶阔叶林大面积变黄，部分地块已秋翻或进入休耕。",
    },
    {
        "id": "K14",
        "title": "新疆绿洲10月特征",
        "source": "《中国地理志》(节选)",
        "tags": ["新疆", "绿洲", "10月", "棉花", "山地"],
        "text": "新疆温带大陆性气候10月昼夜温差大，绿洲农业进入收获后期，棉花吐絮呈白色斑块，山地林地开始变黄。",
    },
    {
        "id": "K15",
        "title": "遥感物候总则",
        "source": "《遥感解译基础》(自编讲义)",
        "tags": ["物候", "季节", "农田", "植被", "推断"],
        "text": "判断地物状态需结合拍摄月份：温带地区春秋季植被颜色变化明显，夏季以深绿为主，冬季北方农田多裸露或覆雪。",
    },
    {
        "id": "K16",
        "title": "Sentinel-2 空间分辨率",
        "source": "欧空局 Sentinel-2 用户手册",
        "tags": ["Sentinel-2", "分辨率", "10米", "多光谱"],
        "text": "Sentinel-2 多光谱影像可见光与近红外波段空间分辨率约 10 米，单景覆盖范围较大，适合区域级变化检测。",
    },
    {
        "id": "K17",
        "title": "云与云影的判读",
        "source": "《遥感解译基础》(自编讲义)",
        "tags": ["云", "云影", "遮挡", "影像质量"],
        "text": "云呈亮白色团块且边界较软，云影为紧邻云团一侧的暗色区域；小块云影可能被误判为水体变化，需结合形态判断。",
    },
    {
        "id": "K18",
        "title": "变化检测判读原则",
        "source": "《遥感变化检测技术指南》(节选)",
        "tags": ["变化检测", "水体变化", "植被变化", "建筑变化", "无明显变化"],
        "text": "两期影像对比应逐类判断水体、植被/农田、建筑/人造地物的变化，并注意季节因素造成的植被颜色变化不等同于真实地表变化。",
    },
    {
        "id": "K19",
        "title": "面积估算与像素换算",
        "source": "《遥感影像量测方法》(自编讲义)",
        "tags": ["面积", "像素", "估算", "换算", "GSD"],
        "text": "变化面积可用变化像素数乘以地面分辨率（GSD）的平方估算；未知 GSD 时应以变化像素占比表述，避免虚构绝对面积。",
    },
    {
        "id": "K20",
        "title": "多光谱与雷达互补",
        "source": "《遥感传感器概论》(节选)",
        "tags": ["SAR", "雷达", "光学", "全天候", "云雨"],
        "text": "光学影像受云雨影响较大，合成孔径雷达（SAR）可全天候成像，对水体、建筑结构敏感，二者融合可提升变化检测可靠性。",
    },
]


def _bigrams(text: str) -> set:
    s = re.sub(r"\s+", "", text or "")
    return {s[i:i + 2] for i in range(len(s) - 1)}


def search_knowledge(query: str, top_k: int = 3) -> list[dict]:
    """基于字符二元组重合度的轻量检索，返回带来源的条目。"""
    q = _bigrams(query)
    if not q:
        return []
    scored = []
    for item in KB:
        doc = item["title"] + item["text"] + "".join(item["tags"])
        t = _bigrams(doc)
        if not t:
            continue
        score = len(q & t) / len(q)
        if score > 0:
            scored.append((score, item))
    scored.sort(key=lambda x: -x[0])
    return [
        {**item, "score": round(score, 3)} for score, item in scored[:top_k]
    ]


def format_rag_block(hits: list[dict]) -> str:
    """把检索结果格式化成注入 prompt 的文本块。"""
    if not hits:
        return "（无匹配知识）"
    return "\n".join(
        f"[{h['id']}] {h['title']}（来源：{h['source']}）：{h['text']}"
        for h in hits
    )


# ==========================================
# 4. 工具与工具循环
# ==========================================
def tool_change_metrics(args: dict, state: dict) -> dict:
    if not state.get("tile_b"):
        return {"error": "当前为单时相模式，无两期影像，无法计算变化指标"}
    return compute_change_metrics(state["tile_a"], state["tile_b"])


def tool_estimate_area(args: dict, state: dict) -> dict:
    ratio = float(args.get("ratio", 0))
    w, h = state["tile_a"].size
    return {
        "tile_w": w,
        "tile_h": h,
        "changed_pixel_ratio": ratio,
        "changed_pixels": round(w * h * ratio / 100, 1),
        "note": "面积=变化像素数×地面分辨率²；未给 GSD 时请以占比表述",
    }


def tool_search_knowledge(args: dict, state: dict) -> list[dict]:
    return [
        {"id": h["id"], "title": h["title"], "source": h["source"], "text": h["text"]}
        for h in search_knowledge(args.get("query", ""), top_k=3)
    ]


TOOLS = {
    "change_metrics": tool_change_metrics,
    "estimate_area": tool_estimate_area,
    "search_knowledge": tool_search_knowledge,
}

TOOL_PROTOCOL = """
【工具调用协议】如需工具，只输出一行 JSON，例如：
{"tool":"change_metrics","args":{}}
{"tool":"estimate_area","args":{"ratio":12.5}}
{"tool":"search_knowledge","args":{"query":"华北 10月 物候"}}
系统执行后会把结果发给你；不需要工具时，直接输出最终分析文本。
"""


def extract_json(text: Optional[str]) -> Optional[dict]:
    """从模型输出中提取 JSON 对象（支持代码块、前后废话）。"""
    if not text:
        return None
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S).strip()
    i, j = t.find("{"), t.rfind("}")
    if i == -1 or j == -1:
        return None
    try:
        obj = json.loads(t[i:j + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def run_with_tools(
    image_bytes: bytes,
    prompt: str,
    state: dict,
    call_fn: Callable[[bytes, str], tuple[Optional[str], Optional[str]]],
    max_steps: int = 3,
) -> tuple[Optional[str], list[dict], Optional[str]]:
    """工具循环：模型输出工具请求 → 系统执行 → 结果回填 → 继续，直到给出最终答案。

    返回 (final_text, trace, error)。
    """
    trace: list[dict] = []
    full_prompt = prompt + TOOL_PROTOCOL
    for step in range(max_steps):
        raw, err = call_fn(image_bytes, full_prompt)
        if err:
            return None, trace, err
        call = extract_json(raw)
        if not (call and "tool" in call):
            return raw, trace, None
        name = call.get("tool")
        if name not in TOOLS:
            full_prompt += f"\n模型请求了不存在的工具 {name}，请从可用工具中重新选择。"
            continue
        result = TOOLS[name](call.get("args", {}) or {}, state)
        trace.append(
            {
                "step": step + 1,
                "tool": name,
                "args": call.get("args", {}) or {},
                "result": result,
            }
        )
        full_prompt += (
            f"\n[工具返回 {name}] {json.dumps(result, ensure_ascii=False)}"
            "\n请基于结果继续。"
        )
    raw, err = call_fn(
        image_bytes, full_prompt + "\n请直接输出最终分析结果，不要再调用工具。"
    )
    return raw, trace, err


# ==========================================
# 5. 规则校验（Agent 校验器）
# ==========================================
def verify_single(text: Optional[str]) -> list[str]:
    """单时相结果校验：必填字段是否齐全。"""
    issues = []
    for field in SINGLE_FIELDS:
        if field not in (text or ""):
            issues.append(f"缺少字段 {field}")
    return issues


def verify_change(text: Optional[str], metrics: Optional[dict]) -> list[str]:
    """变化检测结果校验：必填字段 + 与工具指标的一致性。"""
    issues = []
    for field in CHANGE_FIELDS:
        if field not in (text or ""):
            issues.append(f"缺少字段 {field}")
    if metrics:
        ratio = metrics.get("changed_pixel_ratio", 0)
        if ratio and ratio > 25 and (text or "").count("无明显变化") >= 3:
            issues.append(
                f"工具指标显示变化像素占比 {ratio}%，"
                "但水体/植被/建筑三项均称无明显变化"
            )
    return issues
