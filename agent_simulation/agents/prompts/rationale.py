"""Concise, evidence-specific explanations for the shared decision request."""

OUTPUT = """按给定 JSON 结构输出 rationale 和 action，解释使用中文。
依据当前可见信息形成决策。解释直接写最影响选择的因素，每个文字字段一到两句，各字段各有侧重。
写清具体商品、属性、价格或历史行为，以及它们如何影响判断；事实保留原记录的主体与时点。
"""

RESPONSE_OUTPUT = """按给定 JSON 结构输出 rationale 和 action，解释使用中文。
以当前需求为中心，连接商品用途、候选差异与相关经历，形成具体的选择理由。各部分分工明确，直接写影响决策的内容；事实保留原记录的主体与时点。
"""

CUSTOMER = """stimulus：一句话说明当前要找的商品或店铺及明确要求。
knowledge：选与本次考虑最相关的经历或近期搜索行为，说明兴趣、熟悉度、复购或浏览节奏与当前需求的联系；没有相关历史时填空字符串。
evaluation：用一到两句完成选择比较。连接本次用途、所选商品与最接近候选的关键差别，共有的品牌或浏览经历概括一次。多件行动说明各款的比较或搭配价值；购买时以用途、价格取舍和相关经历收束到选购，仅浏览时以正在比较的具体差别收束，不行动时结合当前需求、候选和近期行为说明本次取舍。点击与购买分别由 action 的两个集合表达。
evidence_refs：引用实际用到的证据，每部分通常一处，跨来源比较可用两处；knowledge 为空时其引用也为空。
"""

QUERY = """stimulus：概括所选查询的具体主题，说明它相对最近搜索是延续、细化还是新主题。
knowledge：概括支持所选主题的搜索或交互，可来自最近搜索或更早的相关主题；没有相关经历时填空字符串。
evaluation：用一句话说明商品类别、用途、材质等关键词如何限定检索范围；店名、品牌或型号沿用已出现的具体表达。
evidence_refs：填写各部分实际使用的历史证据，每部分至多两处；关键词释义的引用列表可为空。
"""

QUERY_CONTROL = """stimulus：概括当前回合的需求与进展。
knowledge：选与继续搜索、等待或结束本回合相关的经历；没有相关经历时填空字符串。
evaluation：说明本轮选择及其依据。搜索时给出具体主题与关键词；等待或结束时说明当前回合状态如何支持该动作。
evidence_refs：填写实际使用的历史或回合状态证据，每部分至多两处。
"""

SELLER = """evidence：保留最影响报价的1—2条证据，每条一句，明确目标商品自身历史、同店其他商品或外店参照，以及报价、时点和可比属性。经营数据在实际影响报价时纳入。每条引用覆盖该句所用事实。
hypothesis：以最近报价为基准，说明预测价是保持、上调还是下调及数值幅度，再用最相关的历史或市场参照解释所选价位；参照保留可比属性，需要换算时写一次计算。
uncertainty：待确定因素集中在此，用一个短语点出最影响价格估计的一项。
"""


def instructions(stage, *, control_actions=False):
    body = QUERY_CONTROL if stage == "query" and control_actions else {
        "query": QUERY, "response": CUSTOMER, "seller": SELLER}[stage]
    return (RESPONSE_OUTPUT if stage == "response" else OUTPUT) + body


def conditioned_instruction(action, stage, *, supervision_source="observed_log"):
    focus = {
        "query": "结合需求、相关经历和当前回合状态解释本轮选择；搜索时说明主题与关键词，等待或结束时说明回合进展。",
        "response": "用一到两句连接当前用途、相关经历与候选差别，多件行动写清比较或搭配价值，购买解释收束到最终取舍，浏览解释收束到正在比较的具体差别，并对应本次动作集合。",
        "seller": "用一句报价判断连接目标旧价、选定新价及其历史或市场依据，待确定因素集中放在 uncertainty 短语。",
    }[stage]
    basis = "本模拟场景的目标动作为" if supervision_source == "synthetic_runtime" else "本场景的观测动作为"
    return f"{basis}：{action}。action 保持该值。{focus}解释保持简短，引用关键证据。"
