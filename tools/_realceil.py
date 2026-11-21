import json
d = json.loads(open("手写识别训练集/models/eval_v3cap_tta.json", encoding="utf-8").read())
pc = d["per_class"]; n = sum(v["n"] for v in pc.values())

# 所有 26 组字母对，逐一算「无信息时的贝叶斯上限」
letters = [chr(c) for c in range(ord('A'), ord('Z')+1)]
pairs = []
for A in letters:
    a = A.lower()
    if A in pc and a in pc:
        nA, na = pc[A]["n"], pc[a]["n"]
        # 当前实际正确数
        cur = nA*pc[A]["acc"] + na*pc[a]["acc"]
        bayes = max(nA, na)
        pairs.append((A, nA, na, cur, bayes))

tot_n = sum(p[1]+p[2] for p in pairs)
tot_cur = sum(p[3] for p in pairs)
tot_bayes = sum(p[4] for p in pairs)
digit_n = sum(v["n"] for c,v in pc.items() if c.isdigit())
digit_cur = sum(v["n"]*v["acc"] for c,v in pc.items() if c.isdigit())
print(f"字母合计 {tot_n} 张：当前对 {tot_cur:.0f}，无信息上限 {tot_bayes:.0f}")
print(f"数字 {digit_n} 张：当前对 {digit_cur:.0f}（{digit_cur/digit_n*100:.2f}%）")
print()
print("若字母对全部达到各自的『全猜多数类』上限，且数字保持现状，总体：")
ceiling = (tot_bayes + digit_cur) / n
print(f"   = {ceiling*100:.2f}%")
print()
print("当前总体 89.61%，距这个上限还有 "
      f"{(ceiling - 0.89606)*100:.2f} 个百分点")
print()
print("提升空间最大的 8 组（当前 vs 上限，按可涨张数排）：")
gap = [(A, cur, bayes, (bayes-cur)) for A,nA,na,cur,bayes in pairs]
for A, cur, bayes, g in sorted(gap, key=lambda x:-x[3])[:8]:
    a = A.lower()
    nA, na = pc[A]["n"], pc[a]["n"]
    print(f"   {A}/{a}  当前 {cur:5.0f}  上限 {bayes:5.0f}  可涨 {g:5.0f} 张"
          f"  (n: {A}={nA}, {a}={na})")
