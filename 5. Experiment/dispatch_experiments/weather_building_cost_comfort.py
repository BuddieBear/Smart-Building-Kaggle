"""Join paired full-month controls to actual floor area, building config, and weather."""
from pathlib import Path
import array,ast,json,re,struct
from statistics import mean
p=Path(__file__).resolve().parent
kit=p.parents[1]/"2. Simulator kit/starter-kit-main/smart_buildings/training_scenarios"
def read(f): return json.loads(f.read_text(encoding="utf8"))
def area(f):
    with f.open("rb") as s:
        assert s.read(8)==b"\x93NUMPY\x01\x00"
        header=ast.literal_eval(s.read(int.from_bytes(s.read(2),"little")).decode())
        values=array.array({"<f8":"d","<f4":"f","|u1":"B"}[header["descr"]]);values.frombytes(s.read())
        return values.count(0)
rows=[]
for w in read(p/"v2safe_weather_gap.json")["rows"]:
    case=w["scenario"];folder=kit/case;gin=(folder/"config.gin").read_text()
    def param(k):return float(re.search("^"+k+r" = ([\d.]+)",gin,re.M)[1])
    cd=read(p/"cleandrift_a5d_month"/case/"V2Safe_CleanDrift.json")
    f=p/"hotcd_selective_results"/case/"control.json"
    hot=read(f if f.exists() else p/"combined_results"/case/"8640/V2Safe_HotCD_Final.json")
    assert cd["scenario"]==hot["scenario"]==case and cd["steps"]==hot["steps"]==8640 and abs(cd["person_hours"]-hot["person_hours"])<1e-5
    r=dict(case=case,b=int(w["building"].split("_")[-1]),city=w["station"],temp=w["mean_c"],area=area(folder/"floor_plan.npy")*(param("control_volume_cm")/100)**2,ahu=len(re.findall(r"^ahu_\d+_rooms =",gin,re.M)),people_per_zone=param("work_occupancy"),person=cd["person_hours"],peak=cd["worst"]["excursion_K"])
    for pre,d in (("",cd),("h_",hot)):
        for k,field in (("e","electricity_energy_cost"),("g","natural_gas_energy_cost")): r[pre+k]=d["components"][field]
        for k,field in (("score","score"),("out","outside_person_hours"),("pdh","person_degree_hours")):r[pre+k]=d[field]
    rows.append(r)
assert len(rows)==30
for key in ("city","b"):
    for v in sorted({r[key] for r in rows}):
        a=[r for r in rows if r[key]==v]
        def tot(k):return sum(r[k] for r in a)
        def delta(k):return 100*(tot("h_"+k)/tot(k)-1)
        print(v,"temp range",*[round(f(r['temp'] for r in a),1) for f in [min,max]],"area/ahu/pz",a[0]['area'],a[0]['ahu'],a[0]['people_per_zone'],"CD mean elec/gas/bill per m2/bill per 100personh/score/out%/PDH/peak",*[round(x,5) for x in [tot("e")/len(a),tot("g")/len(a),(tot("e")+tot("g"))/tot("area"),100*(tot("e")+tot("g"))/tot("person"),tot("score")/len(a),100*tot("out")/tot("person"),tot("pdh"),max(r["peak"] for r in a)]],"hot delta bill/out/pdh/score",*[round(x,2) for x in [100*((tot("h_e")+tot("h_g"))/(tot("e")+tot("g"))-1),delta("out"),delta("pdh"),delta("score")]])
print("top PDH",[(r["case"],round(r["temp"],1),round(r["pdh"],2),round(r["h_pdh"],2),round(r["peak"],2)) for r in sorted(rows,key=lambda r:-r["pdh"])[:7]])
(p/"weather_building_cost_comfort.json").write_text(json.dumps(rows,indent=2))
