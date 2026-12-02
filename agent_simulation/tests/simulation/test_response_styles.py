"""Runtime output-style routing and CoT search/wait/exit settlement."""
import io,json,tempfile,unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from agent_simulation import PROJECT_ROOT
from agent_simulation.simulation.run import parser,run,resolve_response_styles
from agent_simulation.tests.fixtures import TokenizerFixture,keep_prices

def adapter(root,role,objective):
    folder=root/role/"adapter";folder.mkdir(parents=True)
    (folder.parent/"run_config.json").write_text(json.dumps({"identity":{
        "role":role,"supervision":{"objective":objective}}}))
    return folder

class ResponseStyleTests(unittest.TestCase):
    def test_local_training_style_routes_roles_independently(self):
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT/"tmp") as directory:
            root=Path(directory)
            args=SimpleNamespace(response_style="auto",
                customer_adapter=adapter(root,"customer","cot"),
                seller_adapter=adapter(root,"seller","action_only"))
            self.assertEqual(resolve_response_styles(args),{"customer":"cot","seller":"direct"})
            args.customer_response_style="direct"
            self.assertEqual(resolve_response_styles(args)["customer"],"direct")
        args=SimpleNamespace(response_style="auto",customer_served_model="remote")
        with self.assertRaisesRegex(ValueError,"customer output style"):
            resolve_response_styles(args)
        args.customer_response_style="cot"
        self.assertEqual(resolve_response_styles(args),{"customer":"cot","seller":"direct"})

    def test_cot_adapters_run_search_wait_exit_and_submit_only_actions(self):
        class Model:
            generator_id="fixture-cot"
            max_new_tokens=512
            tokenizer=TokenizerFixture()
            query_actions=[]
            def __init__(self):self.query_actions=[];self.roles=set()
            def complete(self,request,*,call_id):
                if "memory_generation_method" in request:
                    return {"role":"assistant","content":'{"action":"no_update"}'}
                role=request["agent_role"];self.roles.add(role)
                assert "rationale" in request["final_schema"]["properties"]
                if role=="seller":
                    action=keep_prices(request)
                    rationale=dict(evidence=[dict(reference="current_state",statement="沿用当前报价")],
                                   hypothesis="保持报价",uncertainty="后续需求")
                else:
                    if request["decision_stage"]=="query":
                        action=({"query":"水杯"},{"action":"no_action"},{"action":"exit"})[len(self.query_actions)]
                        self.query_actions.append(action)
                        assert "等待或结束" in request["messages"][0]["content"]
                    else:
                        action=dict(clicked_item_ids=[],purchased_item_ids=[])
                    rationale=dict(stimulus="当前回合需求",knowledge="",evaluation="按当前回合状态选择动作",
                                   evidence_refs=dict(stimulus=[],knowledge=[],evaluation=[]))
                return {"role":"assistant","content":json.dumps(dict(rationale=rationale,action=action),ensure_ascii=False)}
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT/"tmp") as directory:
            root=Path(directory);out=root/"episode"
            args=parser().parse_args(["--catalog",str(PROJECT_ROOT/"data/kuaisearch/lite/source/catalog"),
                "--model","fixture","--output",str(out),"--sellers","6","85","--customers","1",
                "--ticks","4","--history-retrieval","structured",
                "--customer-adapter",str(adapter(root,"customer","cot")),
                "--seller-adapter",str(adapter(root,"seller","cot"))])
            model=Model()
            with redirect_stdout(io.StringIO()):run(args,load_model=lambda args:(model,{}))
            report=json.loads((out/"report.json").read_text())
            self.assertEqual(report["status"],"complete")
            self.assertEqual(report["response_styles"],{"customer":"cot","seller":"cot"})
            self.assertEqual(model.query_actions,[{"query":"水杯"},{"action":"no_action"},{"action":"exit"}])
            self.assertEqual(model.roles,{"customer","seller"})
            state=json.loads((out/"final_state.json").read_text())
            self.assertEqual(state["clock"]["termination_reason"],"all_customers_exited")
            self.assertFalse(state["pending"])
