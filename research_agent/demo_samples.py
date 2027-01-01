"""Evidence-backed sample projects. The curated notes refer to public primary sources."""

from dataclasses import dataclass

from .documents import add_document


@dataclass(frozen=True)
class SampleSource:
    title: str
    url: str
    content: str = ""


@dataclass(frozen=True)
class SampleProject:
    title: str
    question: str
    sources: tuple[SampleSource, ...]
    questions: tuple[tuple[str, str], ...] = ()


HYBRID_RECAST_QUESTIONS = (
    ("解码层分配", "Hybrid-Recast 把 Qwen3-8B 转成混合模型后，有多少解码层保留 GQA，有多少改成 Mamba2？"),
    ("蒸馏通信", "Hybrid-Recast 蒸馏时跨设备传输什么？学生端用什么投影重建教师 logits？"),
    ("模型维度", "Hybrid-Recast 的表 2 中，隐藏维度和 MLP 中间维度分别是多少？"),
    ("图 2 读图", "Hybrid-Recast 的 Figure 2 右图中，接近水平的绿色缓存容量曲线在图例里对应哪种序列混合器？"),
    (
        "蒸馏与缓存",
        "请分别回答 Hybrid-Recast 的两个问题：① 哪个蒸馏阶段使用学生自己生成的回应前缀？② 表 9 中，缓存 8,192 个 token 时，混合模型每请求的缓存是多少 MiB？",
    ),
)

HYBRID_RECAST_URL = "https://arxiv.org/pdf/2612.04818v1"

SAMPLE_PROJECTS = (
    SampleProject(
        "实验课题 · Qwen3 混合架构与缓存效率（Hybrid-Recast）",
        HYBRID_RECAST_QUESTIONS[0][1],
        (
            SampleSource(
                "Hybrid-Recast · 第 2 页：解码层分配",
                HYBRID_RECAST_URL + "#page=2",
                "Hybrid-Recast 将 Qwen3-8B 转为 Qwen3-Hybrid-Mamba2-8B。"
                "模型有 36 个解码层，其中 19 层仍采用分组查询注意力 GQA，另有 17 层改成 Mamba2。",
            ),
            SampleSource(
                "Hybrid-Recast · 第 2–3 页：在线策略蒸馏（OPD）的回应前缀",
                HYBRID_RECAST_URL + "#page=2",
                "在线策略蒸馏（On-policy distillation，OPD）使用学生模型自己生成的回应前缀，"
                "由教师对这些前缀给出反馈。与使用固定参考文本的阶段相比，"
                "此阶段关注学生模型在推断时实际产生的前缀。",
            ),
            SampleSource(
                "Hybrid-Recast · 第 6 页 §4.3：跨设备蒸馏的隐藏状态传输",
                HYBRID_RECAST_URL + "#page=6",
                "跨设备蒸馏时，教师端只发送隐藏状态，"
                "学生端用教师输出投影的副本对这些隐藏状态投影，在本地重建完整的教师 logits。",
            ),
            SampleSource(
                "Hybrid-Recast · 第 6 页表 2：隐藏维度与 MLP 中间维度",
                HYBRID_RECAST_URL + "#page=6",
                "论文表 2 给出的 Hybrid-Recast 混合模型隐藏维度为 4,096，MLP 中间维度为 12,288。"
                "这两个数分别描述解码层的隐藏状态和 MLP 的中间层宽度。",
            ),
            SampleSource(
                "Hybrid-Recast · 第 3 页图 2：绿色缓存容量曲线",
                HYBRID_RECAST_URL + "#page=3",
                "论文图 2 的右图比较两种序列混合器的缓存容量。"
                "接近水平的绿色曲线在图例中对应 Mamba2 SSD；它表示固定大小的状态缓存。"
                "这张图比较独立混合器，整套混合模型的每请求缓存应查表 9。",
            ),
            SampleSource(
                "Hybrid-Recast · 第 11 页表 9：每请求缓存容量",
                HYBRID_RECAST_URL + "#page=11",
                "论文表 9 的 8,192 个缓存 token 一行显示，原始 Qwen3-8B 每请求缓存为 1,152.0 MiB，"
                "Hybrid-Recast 混合模型每请求缓存为 625.6 MiB。混合模型的数字包含固定的 Mamba2 状态。",
            ),
        ),
        questions=HYBRID_RECAST_QUESTIONS,
    ),
)


def seed_sample_projects(store) -> list[str]:
    ids = []
    existing = {project["title"]: project for project in store.projects() if project.get("demo")}
    for sample in SAMPLE_PROJECTS:
        if project := existing.get(sample.title):
            ids.append(project["id"])
            continue
        project = store.create_project(
            sample.title,
            sample.question,
            "预置示例课题。材料为公开来源的中文整理或据公开数据重绘的图表，仅用于演示循证问答。",
        )
        pid = project["id"]
        for source in sample.sources:
            add_document(
                store,
                pid,
                {"title": source.title, "kind": "text", "content": source.content, "url": source.url},
            )
        fields = {"demo": True}
        if sample.questions:
            fields["sample_questions"] = [
                {"label": label, "question": question} for label, question in sample.questions
            ]
        store.update_project(pid, fields)
        ids.append(pid)
    return ids
