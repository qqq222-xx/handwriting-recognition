import json
d = json.loads(open("手写识别训练集/models/eval_v3cap_tta.json", encoding="utf-8").read())
pc = d["per_class"]; n = sum(v["n"] for v in pc.values())
NO  = set("CcOoSsUuVv")
WEAK= set("WwXxZzKkPpIl")
rest = {c:v for c,v in pc.items() if c not in NO and c not in WEAK}
n_rest = sum(v["n"] for v in rest.values())
c_rest = sum(v["n"]*v["acc"] for v in rest.values())
print(f"其余类别 {n_rest} 张，准确率 {c_rest/n_rest*100:.2f}%")
print(f"若提到 98% 可多对 {n_rest*0.98-c_rest:.0f} 张 = +{(n_rest*0.98-c_rest)/n*100:.2f}pp")
print()
worst = sorted(rest.items(), key=lambda kv: kv[1]["acc"])[:14]
print("其余类别里最差的 14 个：")
for c,v in worst:
    print(f"   {c}   {v['acc']*100:5.1f}%   n={v['n']}")
hit = sum(v["n"]*(1-v["acc"]) for v in rest.values())
lost_top = sum(v["n"]*(1-v["acc"]) for c,v in worst)
print(f"\n这 14 个类贡献了 {lost_top:.0f}/{hit:.0f} = {lost_top/hit*100:.0f}% 的其余类别错误")
