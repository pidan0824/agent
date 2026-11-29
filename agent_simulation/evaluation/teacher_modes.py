"""Per-scene decoding contracts and explicit teacher-only answer conditioning."""
from copy import deepcopy
import json
import re
from agent_simulation.data.common import require
from agent_simulation.agents.schemas import validate_arguments

MODES = ("blind", "answer_conditioned")
LEAK_PATTERN = re.compile(r"真实|标签|答案|已知结果|ground[\s_-]*truth|gold[\s_-]*(?:label|action|answer)|known outcome|provided answer", re.I)

def constrained_schema(schema, context):
    result = deepcopy(schema)
    rationale = result.get("properties", {}).get("rationale")
    if not rationale:
        return result
    if context.get("_readable_view_version") == "customer-v3":
        from agent_simulation.evaluation.customer_readable import reference_map
        ids = sorted(reference_map(context))
        for stage in ("stimulus", "knowledge", "evaluation"):
            rationale["properties"]["evidence_refs"]["properties"][stage]["items"] = {"type":"string","enum":ids}
    elif context.get("seller_view_version") == "seller-readable-v1":
        from agent_simulation.evaluation.seller_readable import reference_map
        ids = sorted(reference_map(context))
        require(ids, "No visible Seller references")
        rationale["properties"]["evidence"]["items"] = {
            "type":"object","properties":{"reference":{"type":"string","enum":ids},
            "statement":{"type":"string","minLength":1}},
            "required":["reference","statement"],"additionalProperties":False}
    return result

def seller_citation_note():
    return "\n本版本每条evidence是对象，包含reference和statement；reference只能选本次显示的引用名，statement写对应的简短证据解释，不在statement里写方括号引用。"

def prepare_teacher_request(student_request, target, *, role, mode="blind"):
    require(mode in MODES, "Unknown generation mode")
    require(role in ("customer", "seller"), "Unknown teacher role")
    request = deepcopy(student_request)
    require(not request.get("tools"), "Conditioned comparison requires frozen tool-free inputs")
    if mode == "blind":
        return request
    validate_arguments(target, request["final_schema"]["properties"]["action"])
    if request.get("rationale_protocol") == "evidence-assessment-v1":
        from agent_simulation.evaluation.evidence_assessment import teacher_request
        return teacher_request(request, target, role)
    task = (
        "对指定动作写对比解释：选商品时比较最强备选；无动作时讨论所有候选为何不足以促成点击，"
        "但不能仅因未选就编造负面属性。点击和购买分别判断，购买可以没有记录点击。"
        "信息不足以区分时直接写“信息不足以区分”，不要编造不存在的差异。"
        if role == "customer" else
        "对指定报价说明维持、上涨或下跌的依据，引用实际可见quote/shop/market。证据不支持时写“证据不足”，不要编造需求、成本或竞争变化。")
    request["messages"].append({"role":"user","content":
        "仅供教师的动作条件；此消息不会提供给学生。\n指定动作："+json.dumps(target,ensure_ascii=False,separators=(",",":"))+
        "\n"+task+"\n输出action必须等于指定动作。解释不得出现“真实”“标签”“答案”“已知结果”或对应英文措辞；不要描述收到本条说明。"})
    return request

def leakage_hits(rationale):
    return sorted(set(LEAK_PATTERN.findall(json.dumps(rationale,ensure_ascii=False))))

def student_training_messages(trajectory, target):
    """Validate teacher/student separation; never rewrite the original assistant text."""
    mode = trajectory.get("generation_mode", "blind")
    require(mode in MODES, "Unknown generation mode")
    messages = trajectory["messages"]
    require(messages[-1]["role"] == "assistant", "Missing original teacher output")
    value = json.loads(messages[-1]["content"])
    require(value["action"] == target == trajectory["final_action"], "Teacher action differs from observed target")
    require(value["rationale"] == trajectory["rationale"], "Teacher rationale changed")
    require(not leakage_hits(value["rationale"]), "Teacher rationale exposes supervision")
    if mode == "blind":
        return deepcopy(messages)
    student = trajectory["student_request"]
    expected = prepare_teacher_request(student,target,role=trajectory["role"],mode=mode)
    require(messages[:-1] == expected["messages"], "Teacher-only appendix mismatch")
    require(trajectory.get("student_messages") == student["messages"], "Student prompt mismatch")
    validate_arguments(value,student["final_schema"])
    if student.get("rationale_protocol") == "evidence-assessment-v1":
        from agent_simulation.evaluation.evidence_assessment import check_assessment, scene_gate, visible_input
        require(check_assessment(trajectory)["accepted"], "Assessment claims/text rejected")
        require(scene_gate(visible_input(student), target, trajectory["role"])["status"] == "explainable",
                "Ambiguous assessment is diagnostic only; retain observed action supervision")
    return deepcopy(student["messages"])+[deepcopy(messages[-1])]
