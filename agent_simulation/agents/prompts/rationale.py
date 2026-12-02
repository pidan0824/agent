"""Concise, evidence-specific explanations for the shared decision request."""

OUTPUT = """按给定 JSON 结构输出 rationale 和 action，解释使用中文。
依据当前可见信息预测这次日志中的行为。解释只写最影响选择的因素，每个文字字段一到两句，各字段各有侧重。
写清具体商品、属性、价格或历史行为，以及它们如何影响判断；事实保留原记录的主体与时点。
"""

RESPONSE_OUTPUT = """按给定 JSON 结构输出 rationale 和 action，解释使用中文。
以当前需求为中心，连接商品事实与有用的历史，形成具体的候选评价。文字简短，篇幅随信息量变化；事实保留原记录的主体与时点。
"""

CUSTOMER = """stimulus：一句话说明当前要找的商品或店铺及明确要求。
knowledge：选与本次考虑最相关的经历或近期搜索行为，说明兴趣、熟悉度、复购或浏览节奏与当前需求的联系；没有相关历史时填空字符串。
evaluation：围绕需求和候选差异，说明哪些商品值得查看、哪些商品被选购，以及支持各自选择的关键因素。多件行动概括各款的比较或搭配价值，购买其中部分时说明选定它们的依据。价格比较写清对应商品和高低关系，历史联系写清当时的行动与本次选择。点击与购买分别由 action 的两个集合表达，解释集中在商品选择及当前行为依据。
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
hypothesis：从目标商品的最近报价出发，说明选定新价位的依据。使用历史价或其他商品参照时，说明它与目标商品的对应关系；需要换算时写一次计算。保持报价时说明原价仍适用的依据。
uncertainty：用一个短语填写最影响价格估计的待确定因素。
"""


def instructions(stage, *, control_actions=False):
    body = QUERY_CONTROL if stage == "query" and control_actions else {
        "query": QUERY, "response": CUSTOMER, "seller": SELLER}[stage]
    return (RESPONSE_OUTPUT if stage == "response" else OUTPUT) + body


def conditioned_instruction(action, stage):
    focus = {
        "query": "结合近期搜索和交互线索，解释本次查询主题及关键词的选择。",
        "response": "围绕当前需求与相关经历，说明各个被查看或选购商品的关键依据，并对应本次动作集合。",
        "seller": "从目标商品最近报价出发，结合自身历史、经营数据与其他商品参照，解释选定价位的依据。",
    }[stage]
    return f"本场景的观测动作为：{action}。action 保持该值。{focus}解释保持简短，引用关键证据。"
