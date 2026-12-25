# -*- coding: utf-8 -*-
import io
import os

import streamlit as st
from PIL import Image, ImageEnhance

from rs_core import (
    call_qwen_vl,
    compute_change_metrics,
    format_rag_block,
    run_with_tools,
    search_knowledge,
    verify_change,
    verify_single,
)

# ==========================================
# 0. 全局配置
# ==========================================
st.set_page_config(page_title="遥感时空智能分析系统", layout="wide")

def _get_config(key, default=""):
    """优先读 Streamlit Secrets，其次读环境变量，最后用默认值。"""
    try:
        value = st.secrets[key]
        if value:
            return str(value).strip()
    except Exception:
        pass
    return (os.getenv(key) or default).strip()


API_KEY = _get_config("DASHSCOPE_API_KEY", "")
MODEL_NAME = _get_config("QWEN_MODEL", "qwen3.8-flash") or "qwen3.8-flash"

if not API_KEY or "你的" in API_KEY:
    st.error(
        "未检测到有效的 API Key。\n\n"
        "请在本项目目录下创建 `.streamlit/secrets.toml`，写入：\n\n"
        '`DASHSCOPE_API_KEY = "sk-你的Key"`\n\n'
        '`QWEN_MODEL = "qwen3.8-flash"`\n\n'
        "保存后刷新本页面。"
    )
    st.stop()

TILE_SIZE = 512

# ==========================================
# 1. 侧边栏（模式选择）
# ==========================================
with st.sidebar:
    st.header("⚙️ 控制面板")
    analysis_mode = st.radio(
        "请选择分析模式",
        ["模式一：单时单像解析 (空间)", "模式二：多时相变化检测 (时间)"],
    )
    max_tiles = st.number_input(
        "最大切片数（0=全部）",
        min_value=0,
        max_value=2000,
        value=0,
        step=50,
        help="大图全图遍历会按切片数调用模型，可先用此限制做小规模测试。",
    )
    st.info("💡 提示：上传影像后，系统将自动进行切片处理并调用大模型进行深度解析。")

# 网页主标题
st.title("🛰️ 遥感影像时空智能分析系统")
st.divider()


def _safe_call(image_bytes, prompt):
    return call_qwen_vl(API_KEY, MODEL_NAME, image_bytes, prompt)


def _tile_blocks(width, height, tile_size=TILE_SIZE):
    return [
        (i, j)
        for i in range(0, width, tile_size)
        for j in range(0, height, tile_size)
    ]


def _show_sources(hits, text):
    cited = [h for h in hits if f"[{h['id']}]" in (text or "")]
    for h in cited:
        st.caption(f"来源 [{h['id']}] {h['title']} · {h['source']}")


# ==========================================
# 2. 模式一：单时单像（空间切片）
# ==========================================
if analysis_mode == "模式一：单时单像解析 (空间)":
    st.subheader("单幅影像切片解析")

    col1, col2 = st.columns(2)
    with col1:
        location = st.text_input("拍摄地点", "北京", key="loc1")
    with col2:
        capture_time = st.text_input("拍摄时间", "2026年10月", key="time1")

    file_single = st.file_uploader("上传影像", type=["jpg", "png"], key="single")
    use_enhance = st.checkbox("🚀 开启图像增强算法 (对比测试)", value=False)

    if file_single is not None:
        col_img, col_res = st.columns([1, 1.5])

        with col_img:
            st.image(file_single, caption="上传的影像", use_container_width=True)
            btn = st.button("开始切片识别", key="btn_single", use_container_width=True)

        with col_res:
            if btn:
                with st.spinner("正在切片并识别中..."):
                    img = Image.open(file_single).convert("RGB")
                    if use_enhance:
                        img = ImageEnhance.Contrast(img).enhance(1.5)

                    cols = (img.width + TILE_SIZE - 1) // TILE_SIZE
                    rows = (img.height + TILE_SIZE - 1) // TILE_SIZE
                    blocks = _tile_blocks(img.width, img.height)
                    total_tiles = len(blocks)
                    st.info(
                        f"影像 {img.width}×{img.height}px，切片 {TILE_SIZE}px，"
                        f"共 {cols}列×{rows}行={total_tiles} 片，全图 100% 覆盖"
                    )
                    if max_tiles and total_tiles > max_tiles:
                        st.warning(f"已限制只解析前 {max_tiles} 片（全图共 {total_tiles} 片）")
                        blocks = blocks[: max_tiles]

                    st.caption(
                        "Agent 计划：① 检索时空知识 → ② 全图切片 → "
                        "③ 工具辅助推理 → ④ 校验复核 → ⑤ 汇总"
                    )
                    hits = search_knowledge(f"{location} {capture_time} 季节 物候")
                    rag_block = format_rag_block(hits)

                    progress = st.progress(0.0)
                    all_trace = []
                    n_done = 0

                    for k, (i, j) in enumerate(blocks, start=1):
                        tile = img.crop(
                            (
                                i,
                                j,
                                min(i + TILE_SIZE, img.width),
                                min(j + TILE_SIZE, img.height),
                            )
                        )
                        bytes_io = io.BytesIO()
                        tile.save(bytes_io, format="JPEG")
                        img_bytes = bytes_io.getvalue()

                        prompt = f"""你是一位资深遥感解译专家。
【检索到的知识（引用时句末标注 [Kx]）】
{rag_block}
【任务】这是 {location} 在 {capture_time} 的第 {k}/{total_tiles} 个切片，左上角像素坐标 [X:{i}, Y:{j}]。
如需定量或检索，请先按协议调用工具，然后严格按以下格式输出：
1. 【主要地物】：（列出识别到的地物，如建筑、水体、农田等）
2. 【空间分布】：（描述这些地物在切片中的位置关系或纹理特征）
3. 【时空推断】：（结合 {capture_time} 的季节和 {location} 的地理特点，推测地物当前状态）
4. 【引用】：列出用到的知识编号（如 [K1]）
请保持语言专业简练，不要编造图中看不到的细节。"""

                        state = {"tile_a": tile, "tile_b": None}
                        res, trace, err = run_with_tools(
                            img_bytes, prompt, state, _safe_call
                        )
                        if err:
                            st.error(f"切片 {k} 失败：{err}")
                            progress.progress(k / len(blocks))
                            continue

                        issues = verify_single(res)
                        if issues:
                            fix_prompt = (
                                prompt
                                + "\n【校验反馈】"
                                + "；".join(issues)
                                + "\n请补全后重新输出。"
                            )
                            res2, trace2, _ = run_with_tools(
                                img_bytes, fix_prompt, state, _safe_call
                            )
                            if res2:
                                res, trace = res2, trace + trace2
                            else:
                                st.caption(f"校验复核未成功：{'；'.join(issues)}")

                        all_trace.extend(trace)
                        n_done += 1

                        with st.expander(
                            f"切片 {k} [X:{i},Y:{j}] 识别结果", expanded=True
                        ):
                            st.write(res)
                            _show_sources(hits, res)
                            if trace:
                                st.json(trace)

                        progress.progress(k / len(blocks))

                    st.success(f"完成 {n_done}/{len(blocks)} 个切片")
                    with st.expander(
                        f"Agent 运行轨迹（工具调用 {len(all_trace)} 次）",
                        expanded=False,
                    ):
                        st.json(all_trace)

# ==========================================
# 3. 模式二：多时相变化检测（时间）
# ==========================================
else:
    st.subheader("多时相变化检测")
    location = st.text_input("拍摄地点", "北京", key="loc2")

    colA, colB = st.columns(2)
    with colA:
        time_A = st.text_input("时间A (前期)", "2026年7月", key="timeA")
        file_A = st.file_uploader("上传时间A影像", type=["jpg", "png"], key="fileA")
        if file_A:
            st.image(file_A, caption="前期影像", use_container_width=True)

    with colB:
        time_B = st.text_input("时间B (后期)", "2026年12月", key="timeB")
        file_B = st.file_uploader("上传时间B影像", type=["jpg", "png"], key="fileB")
        if file_B:
            st.image(file_B, caption="后期影像", use_container_width=True)

    st.divider()

    if file_A is not None and file_B is not None:
        if st.button("开始变化检测", key="btn_time", use_container_width=True):
            with st.spinner("正在拼接切片并检测变化..."):
                img_A = Image.open(file_A).convert("RGB")
                img_B = Image.open(file_B).convert("RGB")

                if img_A.size != img_B.size:
                    st.warning(
                        f"两期影像尺寸不一致（{img_A.size} vs {img_B.size}），"
                        "已将后期缩放到与前期一致"
                    )
                    img_B = img_B.resize(img_A.size)

                cols = (img_A.width + TILE_SIZE - 1) // TILE_SIZE
                rows = (img_A.height + TILE_SIZE - 1) // TILE_SIZE
                blocks = _tile_blocks(img_A.width, img_A.height)
                total_tiles = len(blocks)
                st.info(
                    f"影像 {img_A.width}×{img_A.height}px，切片 {TILE_SIZE}px，"
                    f"共 {cols}列×{rows}行={total_tiles} 片，全图 100% 覆盖"
                )
                if max_tiles and total_tiles > max_tiles:
                    st.warning(f"已限制只解析前 {max_tiles} 片（全图共 {total_tiles} 片）")
                    blocks = blocks[: max_tiles]

                st.caption(
                    "Agent 计划：① 检索时空知识 → ② 全图切片与像素差分 → "
                    "③ 工具辅助推理 → ④ 校验复核 → ⑤ 汇总"
                )
                hits = search_knowledge(f"{location} {time_A} {time_B} 季节 水体 植被")
                rag_block = format_rag_block(hits)

                progress = st.progress(0.0)
                all_trace = []
                n_done = 0

                for k, (i, j) in enumerate(blocks, start=1):
                    tile_A = img_A.crop(
                        (
                            i,
                            j,
                            min(i + TILE_SIZE, img_A.width),
                            min(j + TILE_SIZE, img_A.height),
                        )
                    )
                    tile_B = img_B.crop(
                        (
                            i,
                            j,
                            min(i + TILE_SIZE, img_B.width),
                            min(j + TILE_SIZE, img_B.height),
                        )
                    )

                    gap = 6
                    w = tile_A.width + gap + tile_B.width
                    h = max(tile_A.height, tile_B.height)
                    combined_img = Image.new("RGB", (w, h), (255, 255, 255))
                    combined_img.paste(tile_A, (0, 0))
                    combined_img.paste(tile_B, (tile_A.width + gap, 0))

                    bytes_io = io.BytesIO()
                    combined_img.save(bytes_io, format="JPEG")
                    img_bytes = bytes_io.getvalue()

                    metrics = compute_change_metrics(tile_A, tile_B)

                    prompt = f"""你是一位专业的遥感变化检测专家。
【检索到的知识（引用时句末标注 [Kx]）】
{rag_block}
【任务】地点 {location}，对比时期【{time_A}】→【{time_B}】。
左图为前期，右图为后期，中间分隔线仅为区分，不属于影像内容。
这是第 {k}/{total_tiles} 个切片，左上角坐标 [X:{i}, Y:{j}]。
请先调用 change_metrics 工具获取像素级变化指标，再按以下格式输出：
1. 【定量估算】：可调用 estimate_area 换算面积占比
2. 【水体变化】
3. 【植被/农田变化】
4. 【建筑/人造地物】
5. 【综合结论】：一句话总结
6. 【引用】：列出用到的知识编号（如 [K1]）
某项无变化写"无明显变化"。"""

                    state = {"tile_a": tile_A, "tile_b": tile_B}
                    res, trace, err = run_with_tools(
                        img_bytes, prompt, state, _safe_call
                    )
                    if err:
                        st.error(f"切片 {k} 失败：{err}")
                        progress.progress(k / len(blocks))
                        continue

                    issues = verify_change(res, metrics)
                    if issues:
                        fix_prompt = (
                            prompt
                            + "\n【校验反馈】"
                            + "；".join(issues)
                            + "\n请结合工具结果复核并重新输出。"
                        )
                        res2, trace2, _ = run_with_tools(
                            img_bytes, fix_prompt, state, _safe_call
                        )
                        if res2:
                            res, trace = res2, trace + trace2
                        else:
                            st.caption(f"校验复核未成功：{'；'.join(issues)}")

                    all_trace.extend(trace)
                    n_done += 1

                    with st.expander(
                        f"切片 {k} [X:{i},Y:{j}] 变化检测结果", expanded=True
                    ):
                        st.write(res)
                        st.caption(
                            f"工具指标：变化像素占比 {metrics['changed_pixel_ratio']}%，"
                            f"亮度变化 {metrics['brightness_delta']:+.1f}，"
                            f"植被指数变化 {metrics['vegetation_index_delta']:+.1f}"
                        )
                        _show_sources(hits, res)
                        if trace:
                            st.json(trace)

                    progress.progress(k / len(blocks))

                st.success(f"完成 {n_done}/{len(blocks)} 个切片")
                with st.expander(
                    f"Agent 运行轨迹（工具调用 {len(all_trace)} 次）",
                    expanded=False,
                ):
                    st.json(all_trace)
