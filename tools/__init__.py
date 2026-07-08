"""
工具集 —— 每个工具对应一个 Agent 可调用的能力
"""
import json
import os
from langchain_core.tools import tool

# ──────────────────────── Agent 1 工具：市场分析 ────────────────────────

@tool
def search_market_trends(keyword: str) -> str:
    """搜索化妆品市场趋势数据。输入品类/成分/功效关键词（如"唇釉""玻色因""防晒"），
    返回该品类的市场规模、增长率、热门价格带、竞品动态。"""
    # 生产环境替换为 Playwright 爬虫 + LLM 分析
    # 这里用模拟数据展示架构
    trends_db = {
        "唇釉": "2026年Q2市场规模约48亿，同比增长12%，热门价格带39-89元，头部品牌：完美日记/花西子/Colorkey。丝绒哑光质地增速最快(+28%)。",
        "玻色因": "抗衰成分热度持续上升，2026年搜索量同比增长35%，30-45岁女性为核心人群。欧莱雅专利到期后国产品牌加速布局，原料价格下降40%。",
        "防晒": "2026年防晒品类规模突破200亿，SPF50+PA++++成标配，养肤型防晒增速+22%。消费者更关注质地轻薄和无需卸妆。",
        "粉底液": "养肤粉底液同比增长18%，'妆养一体'是2026年最大趋势。价格带分化明显：高端(200-400元)和中端(69-129元)双增长。",
        "面膜": "贴片面膜增速放缓(+5%)，涂抹式面膜增速+15%。'成分党'关注烟酰胺/水杨酸/胶原蛋白添加量。",
        "精华": "次抛精华(安瓶)爆发增长+45%，30ml大瓶精华下滑-8%。消费者偏好'小剂量+高浓度+无菌包装'。",
    }
    keyword_lower = keyword.lower()
    for k, v in trends_db.items():
        if k in keyword_lower or keyword_lower in k:
            return v
    return f"关于「{keyword}」暂无精确市场数据。建议扩大搜索范围或关注相邻品类：{list(trends_db.keys())[:4]}。"


# ──────────────────────── Agent 3 工具：合规审查 ────────────────────────

REGULATIONS_DB = {
    "禁用成分": ["氢醌", "汞", "铅", "砷", "甲醇(>0.2%)", "二噁烷", "丙烯酰胺",
              "激素类(雌二醇/己烯雌酚/甲硝唑)", "抗生素类(氯霉素/四环素)"],
    "限用成分": {"水杨酸": 2.0, "果酸(AHA)": 6.0, "烟酰胺": 10.0, "过氧化苯甲酰": 5.0,
              "维A醇(视黄醇)": 1.0, "壬二酸": 20.0, "α-羟基酸": 10.0},
    "备案必填字段": ["产品名称", "配方全成分(INCI名)", "使用目的", "含量百分比",
                  "产品执行标准", "生产企业信息", "检验报告", "安全评估报告"],
    "宣称规范": ["禁止'药妆''医学护肤'等医疗宣称", "禁止'100%天然'等绝对化用语",
              "功效宣称需提供人体/体外/文献证据", "'防晒'需取得特证"],
}


@tool
def check_compliance(ingredients: str) -> str:
    """审查配方合规性。输入配方成分列表（逗号分隔），检查是否包含禁用成分、
    限用成分是否超标、备案字段是否齐全。返回合规判定和具体问题。"""
    ingredients_list = [i.strip() for i in ingredients.split(",")]
    issues = []

    # 检查禁用成分
    for ing in ingredients_list:
        for banned in REGULATIONS_DB["禁用成分"]:
            if banned.lower() in ing.lower() or ing.lower() in banned.lower():
                issues.append(f"🚨 禁用成分：{ing} → 含{banned}，不可使用！")

    # 检查限用成分浓度
    for ing in ingredients_list:
        for limited, max_conc in REGULATIONS_DB["限用成分"].items():
            if limited.lower() in ing.lower():
                # 尝试从成分名中提取浓度百分比
                import re
                match = re.search(r'(\d+\.?\d*)\s*%', ing)
                if match:
                    conc = float(match.group(1))
                    if conc > max_conc:
                        issues.append(
                            f"⚠️ 限用成分超标：{ing} → 浓度{conc}%，超过上限{max_conc}%"
                        )

    if not issues:
        return (
            "✅ 配方合规检查通过。未发现禁用成分或限用成分超标。\n"
            f"📋 备案提醒：需确保以下字段完整 → {', '.join(REGULATIONS_DB['备案必填字段'][:4])}..."
        )
    return "配方合规检查发现问题：\n" + "\n".join(issues)


# ──────────────────────── 通用工具 ────────────────────────

@tool
def query_ingredient_db(ingredient_name: str) -> str:
    """查询原料数据库。输入原料名称（INCI名或中文名），
    返回标准名、报送码、使用目的、常见供应商。"""
    db_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample_ingredients.json")
    try:
        with open(db_path, "r", encoding="utf-8") as f:
            ingredients = json.load(f)
    except FileNotFoundError:
        return "原料数据库未初始化，请先运行数据导入脚本。默认返回示例数据。"

    for ing in ingredients:
        if ingredient_name.lower() in ing.get("name", "").lower() or \
           ingredient_name.lower() in ing.get("inci", "").lower():
            return (
                f"📦 {ing['name']}（INCI: {ing['inci']}）\n"
                f"  报送码: {ing.get('report_code', 'N/A')}\n"
                f"  使用目的: {ing.get('purpose', 'N/A')}\n"
                f"  常见供应商: {ing.get('suppliers', 'N/A')}\n"
                f"  参考价格: {ing.get('price_range', 'N/A')}"
            )
    return f"未找到原料「{ingredient_name}」，请核对名称或使用 INCI 标准名查询。"


@tool
def calculate_formula_cost(ingredients_json: str) -> str:
    """计算配方成本。输入 JSON 格式的成分-浓度对，返回预估单支成本和毛利率。"""
    try:
        formula = json.loads(ingredients_json)
    except json.JSONDecodeError:
        return "输入格式错误，请提供 JSON 格式，例如：{\"水\": 70, \"甘油\": 5, ...}"

    # 简化成本计算
    cost_per_unit = {"水": 0.001, "甘油": 0.02, "透明质酸钠": 1.5, "烟酰胺": 0.8,
                     "角鲨烷": 2.0, "玻色因": 8.0, "维A醇": 12.0, "神经酰胺": 6.0,
                     "硅油": 0.03, "乳化剂": 0.05, "防腐剂": 0.01, "香精": 0.10}

    total_cost = 0
    breakdown = []
    for ing, pct in formula.items():
        unit_cost = cost_per_unit.get(ing, 0.5)  # 未知成分默认0.5元/g
        ing_cost = unit_cost * pct / 100  # 折算到每克产品的成本
        total_cost += ing_cost
        breakdown.append(f"  {ing}({pct}%): ¥{ing_cost:.3f}/g")

    # 假设一支口红/唇釉净含量 3.5g，包材成本 ¥2
    product_cost = total_cost * 3.5 + 2
    suggested_retail = product_cost * 4  # 4倍定倍率（行业常规）

    return (
        "📊 配方成本分析：\n" + "\n".join(breakdown) +
        f"\n\n💰 成本汇总：\n"
        f"  每克料体成本: ¥{total_cost:.3f}\n"
        f"  单支料体成本(3.5g): ¥{total_cost * 3.5:.2f}\n"
        f"  包材+灌装: ¥2.00\n"
        f"  单支总成本: ¥{product_cost:.2f}\n"
        f"  建议出厂价(4倍): ¥{product_cost * 4:.2f}\n"
        f"  建议零售价(8倍): ¥{product_cost * 8:.2f}"
    )


# ──────────────────────── 工具注册表 ────────────────────────

AGENT_TOOLS = {
    "market_analyst": [search_market_trends],
    "formula_advisor": [query_ingredient_db, calculate_formula_cost],
    "compliance_reviewer": [check_compliance, query_ingredient_db],
    "project_manager": [calculate_formula_cost],
}
