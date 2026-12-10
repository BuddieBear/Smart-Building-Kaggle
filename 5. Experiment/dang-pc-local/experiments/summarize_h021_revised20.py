import csv,json,math
from pathlib import Path
from datetime import datetime
repo=Path(__file__).resolve().parents[3]/"outputs/ML-Competition"
results=repo/"results"
first=results/"H-021-full20-4991666e";extra=results/"H-021-extra3-ddc99504"
root=results/"H-021-final20-revised"
root.mkdir(exist_ok=True)
rows=[];timings=[];sources={}
for batch in (first,extra):
 for path in sorted(batch.glob("building_train_*/comparison.json")):
  values=json.loads(path.read_text())
  audit=json.loads((path.parent/"audit.json").read_text())
  assert audit["num_steps"]==8640 and audit["seed"]==42
  assert audit["simulator_commit"]=="1fb75606d12e016463fbc63de704967c5b2bf9d5"
  rows.extend(values);name=audit["scenario"];sources[name]=str(path.parent)
  start=(batch/(name.replace("/","-")+"-command.json")).stat().st_mtime
  end=path.stat().st_mtime
  timings.append(dict(scenario=name,machine=values[0]["machine"],simulation_export_seconds=audit["seconds"],
       launch_to_verified_seconds=end-start,started_local=datetime.fromtimestamp(start).isoformat(),
       finished_local=datetime.fromtimestamp(end).isoformat(),guarded_steps=audit["diagnostics"].get("occupancy_guarded_steps",0)))
full=[r for r in rows if r["segment"]=="full"]
assert len(full)==len(sources)==20
assert all(r["prefix_matches"] for r in full)
for file,data in (("comparison.csv",rows),("timings.csv",timings)):
 with (root/file).open("w",newline="") as f:
  w=csv.DictWriter(f,data[0]);w.writeheader();w.writerows(data)
summary={}
for seg in ("full","first1440","remaining7200"):
 group=[r for r in rows if r["segment"]==seg];assert len(group)==20
 a=math.fsum(r["score_a"] for r in group)/20;b=math.fsum(r["score_b"] for r in group)/20
 x=dict(mean_a=a,mean_b=b,improvement_pct=100*(1-b/a),better=sum(r["score_b"]<r["score_a"] for r in group),
        worse=sum(r["score_b"]>r["score_a"] for r in group),tied=sum(r["score_b"]==r["score_a"] for r in group),
        comfort_violations=sum(r["comfort_delta"]>.001 for r in group))
 for metric in ("comfort","energy","carbon"):
  x[metric+"_a"]=math.fsum(r[metric+"_a"] for r in group)/20
  x[metric+"_b"]=math.fsum(r[metric+"_b"] for r in group)/20
  x[metric+"_delta"]=x[metric+"_b"]-x[metric+"_a"]
 x["worst"]=max(group,key=lambda r:r["score_delta_pct"])
 summary[seg]=x
(root/"summary.json").write_text(json.dumps(summary,indent=2))
(root/"manifest.json").write_text(json.dumps(dict(status="20 completed; 3 laptop cancelled by user",
 sources=sources, original_manifest=str(first/"manifest.json"),extra_manifest=str(extra/"manifest.json"),
 cancelled=["building_train_5/atlanta_6","building_train_5/phoenix_1","building_train_5/singapore_4"],
 selection_caveat="User revised list after partial results; original fixed list retained",
 prefix_matches=20),indent=2))
text=["# H-021 · 20 ca đủ kỳ theo danh sách điều chỉnh",
"Người dùng dừng ba ca tòa 5 trên laptop và dùng ba ca PC bổ sung. Danh sách cuối gồm 17 ca từ lô cố định ban đầu và ba ca bổ sung đã duyệt. Một số kết quả đã biết khi điều chỉnh, cần giữ giới hạn này khi diễn giải. Không thay mã B hoặc controller mặc định.",
"Đủ 20/20 ca × 8.640 bước; 20 tiền tố B khớp từng dòng với log B ngắn. PC 17 ca và laptop 3 ca. Các log đủ kỳ laptop đã kéo về PC. Ba ca dừng không có reward/timeseries hoàn tất vì runner ghi cuối lượt. Hồ sơ dừng và lệnh gốc được bảo toàn ở lô đầu.",
"[Score, tiện nghi, năng lượng, carbon theo ca và đoạn](comparison.csv) · [Thời gian từng ca theo máy](timings.csv) · [Manifest cuối và nguồn log](manifest.json)"]
for seg,x in summary.items():
 text.append(f"{seg}: A {x['mean_a']:.12f}, B {x['mean_b']:.12f}, score tốt hơn {x['improvement_pct']:.6f}%. Có {x['better']} tốt hơn, {x['tied']} trùng, {x['worse']} xấu. Trung bình phạt tiện nghi {x['comfort_a']:.9f} → {x['comfort_b']:.9f}; năng lượng {x['energy_a']:.9f} → {x['energy_b']:.9f}; carbon {x['carbon_a']:.9f} → {x['carbon_b']:.9f}.")
x=summary["full"]
text.append(f"Theo tiêu chí cũ, cần giảm score ít nhất 1%, từng ca xấu tối đa 1%, tiện nghi tăng tối đa 0,001. Có {x['comfort_violations']} ca vượt ngưỡng tiện nghi cũ. Theo mục tiêu score, đánh giá mức giảm tổng hợp cùng số ca xấu và đánh đổi tiện nghi; chờ người dùng quyết định, không tự loại H.")
text.append("Phân phối ban đầu chạy đồng thời từ 14:44:46. Gán cố định sáu ca cho laptop làm PC hoàn tất phần việc trước, khiến lịch chưa tối ưu. Tòa 4 laptop mỗi ca khoảng 55,6 phút, trong khi A cùng tòa trước đó trên PC khoảng 18 phút; khác controller/tải nên chưa phải benchmark. Chưa có lượt đối chứng toàn lô chỉ PC để tính chính xác thời gian tiết kiệm. Từ lượt sau mặc định chỉ PC theo yêu cầu mới.")
text.append("|Ca|Máy|Score A|Score B|Delta score %|Tiện nghi A|Tiện nghi B|Delta energy|Delta carbon|\n|---|---|---:|---:|---:|---:|---:|---:|---:|")
for r in sorted(full,key=lambda r:r["scenario"]):
 text.append(f"|{r['scenario']}|{r['machine']}|{r['score_a']:.9f}|{r['score_b']:.9f}|{r['score_delta_pct']:+.4f}|{r['comfort_a']:.6f}|{r['comfort_b']:.6f}|{r['energy_delta']:+.6f}|{r['carbon_delta']:+.6f}|")
(root/"README.md").write_text("\n\n".join(text),encoding="utf-8")
with (repo/"research.md").open("a",encoding="utf-8") as f:
 f.write(f"""

## H-021 · Đủ 20 ca sau điều chỉnh lịch

Đã dừng ba ca laptop theo yêu cầu và thu file hiện có; hoàn tất ba ca PC bổ sung. Tổng 20 ca đủ 8.640 bước, 17 PC + 3 laptop, mọi tiền tố B khớp log ngắn. Score trung bình giảm {x['improvement_pct']:.6f}%, {x['better']} tốt hơn, {x['tied']} trùng, {x['worse']} xấu; {x['comfort_violations']} ca vượt tiện nghi cũ. Danh sách đã đổi theo yêu cầu khi có kết quả một phần, manifest cũ giữ nguyên. Chờ quyết định. [Đối chứng và thời gian theo máy](results/{root.name}/README.md).
""")
h=repo/"hypotheses.md";s=h.read_text(encoding="utf-8");a=s.index("## H-021");b=s.index("## H-022",a)
h.write_text(s[:a]+f"""## H-021 · Giảm biên sưởi sau giờ đầu · Chờ quyết định

Đủ kỳ trên 20 ca theo danh sách điều chỉnh, score trung bình tốt hơn {x['improvement_pct']:.3f}%; {x['better']} ca tốt hơn, {x['tied']} trùng. Có {x['comfort_violations']} ca vượt ngưỡng tiện nghi cũ. Danh sách thay đổi theo yêu cầu sau một phần kết quả. [Chi tiết và nguồn](results/{root.name}/README.md).

"""+s[b:],encoding="utf-8")
with (repo/"insights.md").open("a",encoding="utf-8") as f:
 f.write(f"""

## I-031 · H-021 còn lợi ích ở phần sau kỳ

Lô 20 ca điều chỉnh có score đủ kỳ tốt hơn {x['improvement_pct']:.3f}%, phần sau tốt hơn {summary['remaining7200']['improvement_pct']:.3f}%. Tiện nghi có đánh đổi; kết luận giới hạn theo danh sách đã đổi sau một phần kết quả. [Bằng chứng](results/{root.name}/README.md).
""")
print(json.dumps(summary,indent=2))
print("TIMINGS")
for r in timings:print(r["scenario"],r["machine"],round(r["simulation_export_seconds"],1),round(r["launch_to_verified_seconds"],1))



