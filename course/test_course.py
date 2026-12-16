"""脱网验证 Agent 检索与复用保护条件，另用真实采集记录检查基线一致性。"""
import csv
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import agent
import analyze
import replay

ROOT=Path(__file__).resolve().parent


class Discovery(unittest.TestCase):
    def test_dedup(self):
        sample=[("Low-Light Image Enhancement","https://example.com", "2026","ddim inversion"),
                ("Low light image enhancement","https://example.org", "2026","attention injection")]
        with patch.object(agent,"search",return_value=sample):
            d=agent.collect(agent.read(ROOT/"topic.json"),1,3)["docs"]
        self.assertEqual(len(d),1)
        self.assertIn("反演",d[0]["hits"])
        self.assertIn("注意力替换",d[0]["hits"])

    def test_fail(self):
        with patch.object(agent,"search",side_effect=TimeoutError),patch.object(agent.time,"sleep"):
            r=agent.collect(agent.read(ROOT/"topic.json"),1,3)
        self.assertIn("不能得出查新结论",agent.report(r,[]))

    def test_planner(self):
        cfg=agent.read(ROOT/"topic.json")
        cfg["seeds"]=[]
        topic,word,_=agent.plan(cfg,{"a":{"hits":{"反演":[]}}},[])
        self.assertEqual(word,"attention injection")
        self.assertNotEqual(agent.plan(cfg,{},[dict(topic=topic,term=word,added=0)])[0],topic)

    def test_snapshots(self):
        runs=[(p,agent.read(ROOT/p/"search.json")) for p in ("efficiency","evidence")]
        self.assertEqual(len(analyze.rank(runs)),187)


class Replay(unittest.TestCase):
    def setUp(self):
        self.module=SimpleNamespace(t=41,res=2,block=0,place_in_unet="up",
                                    attn_name_value="attn1",training=False,residual_connection=False,
                                    to_out=[lambda x: 2*x, lambda x: x], rescale_output_factor=1)
        self.model=SimpleNamespace(attention_feature_buffer={})
        self.x=torch.randn(1,10,8)

    def test_gate(self):
        m=self.module
        self.assertTrue(replay.eligible(m,self.x,None,None))
        self.assertFalse(replay.eligible(m,self.x.repeat(2,1,1),None,None))
        self.assertFalse(replay.eligible(m,self.x,self.x,None))
        self.assertFalse(replay.eligible(m,self.x,None,self.x))
        for name,val in [("training",True),("residual_connection",True),("attn_name_value","attn2")]:
            with patch.object(m,name,val):
                self.assertFalse(replay.eligible(m,self.x,None,None))

    def test_consume(self):
        def capture(module,x,*args):
            self.model.attention_feature_buffer[replay.key(module)]=x
            return 2*x
        def inject(module,x,*args):
            return 2*self.model.attention_feature_buffer[replay.key(module)]
        hooks=SimpleNamespace(attention_feature_capture=capture,attention_feature_injection=inject)
        with patch.dict(sys.modules,{"main_utils":hooks}):
            for mode in ("pre","projected"):
                with replay.replay(self.model,mode) as stats:
                    hooks.attention_feature_capture(self.module,self.x)
                    y=hooks.attention_feature_injection(self.module,self.x+1)
                    self.assertTrue(torch.equal(y,2*self.x))
                    self.assertEqual(stats["hits"],1)
                self.assertFalse(self.model.attention_feature_buffer)
                self.assertIs(hooks.attention_feature_injection,inject)

    def test_missing_pair(self):
        def capture(module,x,*args):
            self.model.attention_feature_buffer[replay.key(module)]=x
            return 2*x
        hooks=SimpleNamespace(attention_feature_capture=capture,attention_feature_injection=None)
        with patch.dict(sys.modules,{"main_utils":hooks}):
            with self.assertRaises(RuntimeError):
                with replay.replay(self.model,"projected"):
                    hooks.attention_feature_capture(self.module,self.x)
            self.assertIs(hooks.attention_feature_capture,capture)

    def test_gpu_logs(self):
        for split,n,methods in [("v1",15,3),("v2",100,2)]:
            with (ROOT/"results"/split/"run.csv").open(encoding="utf8") as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),n*methods)
            self.assertEqual(len({r["name"] for r in rows}),n)
            for name in {r["name"] for r in rows}:
                group=[r for r in rows if r["name"]==name]
                self.assertEqual(len(set(r["method"] for r in group)),methods)
                self.assertEqual(len(set(r["sha256"] for r in group)),1)
                self.assertTrue(all(int(r["hits"])==225 for r in group if r["method"]!="base"))


if __name__=="__main__":
    unittest.main(verbosity=2)
