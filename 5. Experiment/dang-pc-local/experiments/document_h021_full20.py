"""Document the completed twenty-case H-021 comparison."""
import csv,json,math
from pathlib import Path
repo=Path(__file__).resolve().parents[1]
root=repo/"results/H-021-full20-4991666e"
s=json.loads((root/"summary.json").read_text())
with (root/"comparison.csv").open() as f: rows=list(csv.DictReader(f))
full=[r for r in rows if r["segment"]=="full"]
m=json.loads((root/"manifest.json").read_text())
assert len(full)==20 and {r["scenario"] for r in full}==set(m["fixed_scenarios"])
prefix=sum(r["prefix_matches"]=="True" for r in full)
guards={}
for r in full:
 a=json.loads((root/r["scenario"].replace("/","-")/"audit.json").read_text())
 guards[r["scenario"]]=a["diagnostics"].get("occupancy_guarded_steps",0)
report=["\n## Kết quả đủ 20 ca đã xác minh\n",
 f"Đủ 20/20 ca, 8.640 bước mỗi ca, {prefix}/20 tiền tố reward B khớp từng dòng với lượt ngắn. Tổng thời gian điều phối và chuyển log {s['seconds']:.2f} giây. Tất cả log laptop đã nằm tại PC. Số fallback gốc theo ca ghi trong verification.json.\n"]
for seg in ("full","first1440","remaining7200"):
 x=s[seg]
 report.append(f"{seg}: A {x['mean_a']:.12f}, B {x['mean_b']:.12f}, giảm score {x['improvement_pct']:.6f}%; {x['better']} tốt hơn, {x['tied']} trùng, {x['worse']} xấu hơn. Phạt tiện nghi tăng trung bình {x['mean_comfort_delta']:.9f}; energy đổi {x['mean_energy_delta']:.9f}, carbon đổi {x['mean_carbon_delta']:.9f}.\n")
x=s["full"]
passes=x["improvement_pct"]>=1 and all(float(r["score_delta_pct"])<=1 and float(r["comfort_delta"])<=.001 for r in full)
report.append(f"Đạt đủ tiêu chí cũ: {passes}. Có {x['comfort_violations']} ca vượt ngưỡng tăng tiện nghi cũ 0,001. Theo mục tiêu score, đọc mức cải thiện đủ kỳ và số ca xấu cùng đánh đổi tiện nghi. H-021 chờ người dùng quyết định, chưa chuyển controller mặc định. Lựa chọn 20 ca có phân tầng và chủ động lấy ca từng tốt/trùng, nên kết quả mô tả đúng 20 ca này, chưa đại diện tập ẩn.\n")
report.append("|Ca|Delta score %|Tiện nghi A|Tiện nghi B|Delta energy|Delta carbon|\n|---|---:|---:|---:|---:|---:|\n")
for r in full:
 report.append(f"|{r['scenario']}|{float(r['score_delta_pct']):+.6f}|{float(r['comfort_a']):.6f}|{float(r['comfort_b']):.6f}|{float(r['energy_delta']):+.6f}|{float(r['carbon_delta']):+.6f}|\n")
with (root/"README.md").open("a",encoding="utf-8") as f:f.write("\n".join(report))
(root/"verification.json").write_text(json.dumps(dict(prefix_matches=prefix,guarded_steps=guards),indent=2))
x=s["full"]
with (repo/"research.md").open("a",encoding="utf-8") as f:
 f.write(f"\n\n## H-021 · Hoàn tất 20 ca đủ kỳ\n\nĐủ 20 ca × 8.640 bước, danh sách cố định trước chạy. PC 14 ca, laptop 6 ca qua smart-laptop; log đã kéo về PC. Score trung bình giảm {x['improvement_pct']:.6f}%, {x['better']} tốt hơn, {x['tied']} trùng, {x['worse']} xấu hơn. Có {x['comfort_violations']} ca vượt ngưỡng tiện nghi cũ. Chờ quyết định về đánh đổi, chưa đổi mặc định. [Kết quả theo cả kỳ và hai đoạn](results/{root.name}/README.md).\n")
h=repo/"hypotheses.md";text=h.read_text(encoding="utf-8");start=text.index("## H-021");end=text.index("## H-022",start)
entry=f"## H-021 · Giảm biên sưởi sau giờ đầu · Chờ quyết định\n\nB giữ nguyên khi mở rộng đủ kỳ trên 20 ca đã chốt. Score trung bình giảm {x['improvement_pct']:.3f}%, {x['better']} ca tốt hơn, {x['worse']} ca xấu hơn; {x['comfort_violations']} ca vượt bảo vệ tiện nghi cũ. Nhóm cân nhắc đánh đổi trước khi chọn controller mặc định. [Đủ kỳ và nguồn](results/{root.name}/README.md).\n\n"
h.write_text(text[:start]+entry+text[end:],encoding="utf-8")
with (repo/"insights.md").open("a",encoding="utf-8") as f:
 f.write(f"\n\n## I-031 · H-021 qua đủ kỳ trên 20 ca\n\nScore trung bình đổi { -x['improvement_pct']:+.3f}% so với A, kèm {x['comfort_violations']} ca tăng tiện nghi vượt ngưỡng cũ. So riêng đầu kỳ và phần còn lại để đánh giá độ bền hiệu quả; kết luận giới hạn trong danh sách đã chọn. [Kết quả](results/{root.name}/README.md).\n")
print(json.dumps(s,indent=2))
print("PREFIX",prefix,"GUARDS",sum(guards.values()))
