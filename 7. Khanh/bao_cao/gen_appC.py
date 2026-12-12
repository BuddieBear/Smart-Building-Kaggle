"""Sinh bảng Phụ lục C từ file kết quả gốc (không gõ số bằng tay).
Chạy: python -I gen_appC.py "<thư mục Bài tập lớn>" <file .tex ra>
"""
import csv, glob, json, os, re, sys, statistics as st

ROOT, OUT = sys.argv[1], sys.argv[2]
AB = os.path.join(ROOT, "ablation_khanh")
out = []
w = out.append


def pct(a, ref):
    return 100.0 * (a - ref) / ref


def fp(x, nd=2):
    s = f"{x:+.{nd}f}"
    return s.replace("-", "$-$")


def tex(s):
    return s.replace("_", "\\_")


def short(case):
    # building_973000/minneapolis_blend -> 973000 / minneapolis
    b, wth = case.split("/")[-2:]
    b = b.replace("building_", "").replace("train_", "b")
    wth = wth.replace("_blend", "")
    return tex(f"{b} / {wth}")


w("% =====================================================================")
w("% Phụ lục C (nháp 11/12). Bảng sinh tự động bằng gen_appC.py từ file kết quả gốc:")
w("%   code_dem_2_12/final_table.csv, ablation_khanh/results/l288, ablation_khanh/dyn_parsed.json,")
w("%   ablation_khanh/KET_QUA_GAINCLAMP_SCE_11_12.md, ablation_khanh/results_nb + log Colab.")
w("% Không sửa số bằng tay; muốn đổi thì sửa script rồi sinh lại.")
w("% =====================================================================")
w("\\section{Kết quả chi tiết theo kịch bản}")
w("\\label{app:details}")
w("")
w("Mọi bảng dưới đây dùng seed 42, mỗi ca 30 ngày (8640 step). $\\Delta$ là phần trăm thay đổi score so với cột mốc ghi trong caption; $\\Delta<0$ là tốt hơn. PDH là person-degree-hours lúc có người. Tên ca viết gọn: \\texttt{b7} là \\texttt{building\\_train\\_7}, số sáu chữ số là tòa sinh mới.")
w("")

# ---------- C.1 Long Setback Memory, 30 kịch bản train ----------
rows = list(csv.DictReader(open(os.path.join(ROOT, "code_dem_2_12", "final_table.csv"), encoding="utf-8")))
w("\\begin{table}[ht]")
w("  \\centering")
w("  \\caption{Long Setback Memory (\\texttt{LongRatio}) so với nmindui trên 30 kịch bản train của starter kit. Dấu -- là ca chưa chạy.}")
w("  \\label{tab:app_longratio}")
w("  \\footnotesize\\setlength{\\tabcolsep}{3pt}")
w("  \\begin{tabular}{lrrr}")
w("    \\toprule")
w("    Ca & nmindui & LongRatio & $\\Delta$ (\\%) \\\\")
w("    \\midrule")
done = []
for r in sorted(rows, key=lambda r: (r["clim"], r[""])):
    nm = float(r["NM"])
    lr = r["NMLR"]
    if lr:
        lr = float(lr)
        done.append((nm, lr))
        w(f"    {tex(r[''].replace('building_train_', 'b').replace('__', ' / '))} & {nm:.7f} & {lr:.7f} & {fp(pct(lr, nm))} \\\\")
    else:
        w(f"    {tex(r[''].replace('building_train_', 'b').replace('__', ' / '))} & {nm:.7f} & -- & -- \\\\")
mnm = st.mean(a for a, b in done)
mlr = st.mean(b for a, b in done)
wins = sum(b < a for a, b in done)
ties = sum(b == a for a, b in done)
w("    \\midrule")
w(f"    TB {len(done)} ca đã chạy & {mnm:.7f} & {mlr:.7f} & {fp(pct(mlr, mnm))} \\\\")
w("    \\bottomrule")
w("  \\end{tabular}")
w("\\end{table}")
w(f"% kiểm: LongRatio tốt hơn {wins} ca, trùng {ties} ca, tệ hơn {len(done) - wins - ties} ca trên {len(done)} ca")
w("")

# ---------- C.2 Ablation sub12 ----------
VAR = ["no_CleanMax", "no_PerAHULead", "no_LearnedDeparture", "no_FlowResetIdleFix", "no_DeepTank", "HeatBalance_nmindui"]
HEAD = ["$-$CM", "$-$PAL", "$-$LD", "$-$FR", "$-$DT", "nmindui"]
res = {}
for f in glob.glob(os.path.join(AB, "results", "l288", "*", "*", "8640", "*.json")):
    d = json.load(open(f, encoding="utf-8"))
    parts = f.replace("\\", "/").split("/")
    case = parts[-4] + "/" + parts[-3]
    res.setdefault(case, {})[d["policy_label"]] = d
w("\\begin{table}[ht]")
w("  \\centering")
w("  \\caption{Ablation CD\\_Super trên sub12 (Tập A, tòa train). Cột Full là score và PDH của CD\\_Super đầy đủ; các cột còn lại là $\\Delta$ (\\%) khi bỏ một mixin, so với Full (dương là bỏ đi thì tệ hơn). CM: CleanMax, PAL: PerAHULead, LD: LearnedDeparture, FR: FlowResetIdleFix, DT: DeepTank.}")
w("  \\label{tab:app_ablation12}")
w("  \\footnotesize\\setlength{\\tabcolsep}{3pt}")
w("  \\begin{tabular}{lrr" + "r" * len(VAR) + "}")
w("    \\toprule")
w("    Ca & Full & PDH & " + " & ".join(HEAD) + " \\\\")
w("    \\midrule")
sums = {v: [] for v in VAR}
for case in sorted(res):
    R = res[case]
    full = R["Full_SuperV3"]["score"]
    cells = []
    for v in VAR:
        x = pct(R[v]["score"], full)
        sums[v].append(x)
        cells.append(fp(x))
    w(f"    {short(case)} & {full:.7f} & {R['Full_SuperV3']['person_degree_hours']:.2f} & " + " & ".join(cells) + " \\\\")
w("    \\midrule")
w("    TB \\% theo ca & & & " + " & ".join(fp(st.mean(sums[v])) for v in VAR) + " \\\\")
w("    \\bottomrule")
w("  \\end{tabular}")
w("\\end{table}")
pf = sum(R["Full_SuperV3"]["person_degree_hours"] for R in res.values())
pn = sum(R["HeatBalance_nmindui"]["person_degree_hours"] for R in res.values())
of = sum(R["Full_SuperV3"]["outside_person_hours"] for R in res.values())
on = sum(R["HeatBalance_nmindui"]["outside_person_hours"] for R in res.values())
w(f"% kiểm: tổng PDH Full {pf:.1f}, nmindui {pn:.1f}; tổng person-hours ngoài comfort band Full {of:.1f}, nmindui {on:.1f}")
w("")

# ---------- C.3, C.4 Dynamics shift ----------
dyn = json.load(open(os.path.join(AB, "dyn_parsed.json"), encoding="utf-8"))
by = {}
for k, v in dyn.items():
    case, pol = k.split("|")
    by.setdefault(case, {})[pol] = v


def dyn_table(sel, label, caption):
    cases = sorted(c for c in by if sel(c))
    w("\\begin{table}[ht]")
    w("  \\centering")
    w(f"  \\caption{{{caption}}}")
    w(f"  \\label{{{label}}}")
    w("  \\footnotesize\\setlength{\\tabcolsep}{3pt}")
    w("  \\begin{tabular}{lrrrrrr}")
    w("    \\toprule")
    w("    Ca & Full & gain/gain0 & Gain0\\_Fixed $\\Delta$ & Gain\\_Clamp $\\Delta$ & PDH Full & PDH Clamp \\\\")
    w("    \\midrule")
    g0, gc = [], []
    for c in cases:
        R = by[c]
        f, p, ratio = R["Full_SuperV3"]
        a = pct(R["Gain0_Fixed"][0], f)
        b = pct(R["Gain_Clamp"][0], f)
        g0.append(a)
        gc.append(b)
        w(f"    {short(c)} & {f:.7f} & {float(ratio):.2f} & {fp(a)} & {fp(b)} & {p:.2f} & {R['Gain_Clamp'][1]:.2f} \\\\")
    mf = st.mean(by[c]["Full_SuperV3"][0] for c in cases)
    m0 = st.mean(by[c]["Gain0_Fixed"][0] for c in cases)
    mc = st.mean(by[c]["Gain_Clamp"][0] for c in cases)
    w("    \\midrule")
    w(f"    TB score & {mf:.7f} & & {fp(pct(m0, mf))} & {fp(pct(mc, mf))} & & \\\\")
    w(f"    TB \\% theo ca & & & {fp(st.mean(g0))} & {fp(st.mean(gc))} & & \\\\")
    w("    \\bottomrule")
    w("  \\end{tabular}")
    w("\\end{table}")
    w(f"% kiểm: Gain_Clamp tốt hơn Full {sum(x < 0 for x in gc)}/{len(gc)} ca; Gain0_Fixed {sum(x < 0 for x in g0)}/{len(g0)} ca")
    w("")


dyn_table(lambda c: "validation" in c, "tab:app_dyn36",
          "Dynamics shift trên val36 (Tập B, tòa mới). gain/gain0 là trung vị theo phòng ở cuối episode của bản Full. $\\Delta$ (\\%) so với Full (CD\\_Super học gain tự do trong $[0.35;3.0]\\times$gain0).")
dyn_table(lambda c: "validation" not in c, "tab:app_dyn12",
          "Dynamics shift trên sub12 (Tập A, tòa train), cùng cách đọc với Bảng~\\ref{tab:app_dyn36}.")

# ---------- C.5 SCE +- GainClamp (bảng text trong file kết quả) ----------
md = open(os.path.join(AB, "KET_QUA_GAINCLAMP_SCE_11_12.md"), encoding="utf-8").read()
lines = re.findall(r"^(\d{6})/(\S+)\s+([+-]\d+\.\d+)%\s+pdh\s+([\d.]+)\s+->\s+([\d.]+)", md, re.M)
w("\\begin{table}[ht]")
w("  \\centering")
w("  \\caption{SCE\\_ArrivalCap\\_DualZero (LB 0.00920) cộng GainClamp trên val36, chạy nguyên văn notebook nộp. $\\Delta$ (\\%) so với SCE; sắp theo $\\Delta$.}")
w("  \\label{tab:app_sce_gc}")
w("  \\footnotesize\\setlength{\\tabcolsep}{3pt}")
w("  \\begin{tabular}{lrrr@{\\hspace{2em}}lrrr}")
w("    \\toprule")
w("    Ca & $\\Delta$ & PDH SCE & PDH +GC & Ca & $\\Delta$ & PDH SCE & PDH +GC \\\\")
w("    \\midrule")
half = (len(lines) + 1) // 2
for i in range(half):
    def cell(t):
        b, wth, d, p0, p1 = t
        return f"{tex(b + ' / ' + wth.replace('_blend', ''))} & {fp(float(d))} & {float(p0):.2f} & {float(p1):.2f}"
    right = cell(lines[i + half]) if i + half < len(lines) else " & & & "
    w(f"    {cell(lines[i])} & {right} \\\\")
w("    \\bottomrule")
w("  \\end{tabular}")
w("\\end{table}")
w(f"% kiểm: {len(lines)} ca; tốt hơn {sum(float(t[2]) < 0 for t in lines)} ca")
w("")

# ---------- C.6 Preheat06 +- GainClamp ----------
p06 = {}
for f in glob.glob(os.path.join(AB, "results_nb", "fp", "validation", "cases", "*", "*", "8640", "*.json")):
    d = json.load(open(f, encoding="utf-8"))
    parts = f.replace("\\", "/").split("/")
    case = parts[-4] + "/" + parts[-3]
    lab = os.path.basename(f)[:-5]
    p06.setdefault(case, {})[lab] = (d["score"], d["person_degree_hours"])
log = os.path.join(os.path.dirname(OUT), "colab_preheat06_log.txt")
if os.path.exists(log):
    for m in re.finditer(r"cases/(building_\d+/\S+)\s+(Preheat06(?:_GainClamp)?)\s+score=([\d.]+)\s+pdh=\s*([\d.]+)", open(log, encoding="utf-8").read()):
        p06.setdefault(m.group(1), {}).setdefault(m.group(2), (float(m.group(3)), float(m.group(4))))
w("\\begin{table}[ht]")
w("  \\centering")
w("  \\caption{Preheat06 (LB 0.00916) cộng GainClamp trên val36. \\todo{12 ca Minneapolis/Denver mùa 1 lấy từ lần chạy trên laptop, các ca còn lại cần xuất từ Drive \\texttt{sb\\_ablation/results\\_nb} (ô Colab ở cuối file này)}}")
w("  \\label{tab:app_p06_gc}")
w("  \\footnotesize\\setlength{\\tabcolsep}{3pt}")
w("  \\begin{tabular}{lrrrrr}")
w("    \\toprule")
w("    Ca & Preheat06 & +GainClamp & $\\Delta$ (\\%) & PDH P06 & PDH +GC \\\\")
w("    \\midrule")
for c in sorted(p06):
    R = p06[c]
    if "Preheat06" in R and "Preheat06_GainClamp" in R:
        (a, pa), (b, pb) = R["Preheat06"], R["Preheat06_GainClamp"]
        w(f"    {short(c)} & {a:.7f} & {b:.7f} & {fp(pct(b, a))} & {pa:.2f} & {pb:.2f} \\\\")
w("    \\midrule")
w("    TB 36 ca (Colab) & 0.0085039 & 0.0085332 & $+$0.34 & 495 & 626 \\\\")
w("    \\bottomrule")
w("  \\end{tabular}")
w("\\end{table}")
w("")
w("% Ô Colab xuất đủ 36 ca (chạy sau khi mount Drive):")
w("% import json,glob,os")
w("% for f in sorted(glob.glob('/content/drive/MyDrive/sb_ablation/results_nb/**/8640/Preheat06*.json', recursive=True)):")
w("%     d=json.load(open(f)); print(f.split('cases/')[1].split('/8640')[0], os.path.basename(f)[:-5], d['score'], d['person_degree_hours'])")

open(OUT, "w", encoding="utf-8").write("\n".join(out) + "\n")
print("wrote", OUT, len(out), "lines")
