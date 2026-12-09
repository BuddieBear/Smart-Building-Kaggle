"""Screen whole-day occupancy reconstruction on StableCoolingEconomizer."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from combined_experiments import run_case
from cleandrift_a5d_month import ComfortTrace

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parents[2] / "0. HVAC/StableCoolingEconomizer - Kaggle submission.ipynb"
OUT = HERE / "daily_occupancy_flow_results"


def remaining_cost(events, zones, capacity, exact=False, intervals=None):
    """Lower bound on the additional fit cost of leaving a person in each room."""
    n = len(events)
    room_in = n + np.arange(zones)
    room_out = room_in + zones
    source, dest, costs, caps = [], [], [], []

    def arcs(a, b, cost, cap):
        source.extend(np.broadcast_to(a, (zones,)))
        dest.extend(np.broadcast_to(b, (zones,)))
        costs.extend(np.broadcast_to(cost, (zones,)))
        caps.extend(np.broadcast_to(cap, (zones,)))

    for j, (count, strength, reliable) in enumerate(events):
        # Difference in squared residual for k people versus k-1. A disturbed
        # sensor supplies no evidence for allocating or excluding a person.
        for k in range(1, min(capacity, abs(count))+1):
            cost = np.where(reliable, np.clip(2*k-1-2*strength, -3., 3.), 0.)
            if intervals is not None:
                lower,upper=intervals[j]
                # Spurious compulsory departures were the dominant Denver
                # error. A downward step alone cannot force a person to leave.
                cost=(k>upper).astype(float)-((count>0)&(k<=lower)).astype(float)
            if count > 0:
                arcs(j, room_in, cost, 1)
            else:
                arcs(room_out, j, cost, 1)
    arcs(room_in, room_out, 0., capacity)
    arcs(room_out, n+2*zones, 0., capacity)
    m = len(costs)
    edges = coo_matrix((np.r_[np.ones(m), -np.ones(m)],
                       (source+dest, np.tile(np.arange(m),2))), shape=(n+2*zones+1,m)).tocsr()
    rhs = np.r_[[e[0] for e in events],np.zeros(2*zones)]
    res = linprog(costs, A_eq=edges[:-1], b_eq=rhs, bounds=np.column_stack((np.zeros(m),caps)),
                  method="highs")
    if not res.success:
        return np.zeros(zones)
    violations=0.
    if intervals is not None:
        violations=res.fun+sum(lo.sum() for (lo,_),(n,_,_) in zip(intervals,events) if n>0)
        if violations>1.000001:
            return np.zeros(zones)
    if exact:
        # One extra person in a room closes a cycle in the optimal residual
        # network. The cheapest return path includes assignments that must be
        # undone elsewhere, which a single LP edge's reduced cost can miss.
        src, dst = np.asarray(source), np.asarray(dest)
        reduced = costs - edges.T @ np.r_[res.eqlin.marginals,0.]
        forward, reverse = res.x < np.asarray(caps)-1e-7, res.x > 1e-7
        a, b = np.r_[src[forward],dst[reverse]], np.r_[dst[forward],src[reverse]]
        weight = np.maximum(0., np.r_[reduced[forward],-reduced[reverse]])
        order = np.lexsort((weight,b,a))
        a,b,weight = a[order],b[order],weight[order]
        keep = np.r_[True, (a[1:]!=a[:-1]) | (b[1:]!=b[:-1])]
        nodes = edges.shape[0]
        graph = coo_matrix((weight[keep],(a[keep],b[keep])),shape=(nodes,nodes)).tocsr()
        distance = dijkstra(graph,directed=True,indices=nodes-1)
        return np.where(res.x[-zones:] < 1e-7, violations+reduced[-zones:]+distance[room_out],0.)
    return np.where(res.x[-zones:] < 1e-7, res.lower.marginals[-zones:], 0.)


def policy(candidate):
    scope = {}
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"][2:-1]:
        exec("".join(cell["source"]),scope)
    parent = scope["StableCoolingEconomizer"]
    if not candidate:
        return parent
    if candidate=="all_empty":
        class OracleAllVacantAfternoon(parent):
            """Evaluation only: previous measured vacancy, same four-degree setback."""
            def _targets(self,obs,estimate,hour,day):
                low,high,now,engaged=super()._targets(obs,estimate,hour,day)
                self.extra=np.zeros(self.nz,bool)
                if now and engaged and hour>=13.1 and self.leaving and not self.day_off:
                    lo,hi=self.comfort[0]-4.,self.comfort[1]+4.
                    self.extra=self.last_measured_empty & ~self.released & ((low>lo)|(high<hi))
                    low[self.extra]=np.minimum(low[self.extra],lo)
                    high[self.extra]=np.maximum(high[self.extra],hi)
                return low,high,now,engaged
        return OracleAllVacantAfternoon

    class DailyOccupancyFlow(parent):
        def reset(self):
            super().reset()
            self.events = []
            self.day_key = None
            self.inferred = np.zeros(self.nz,dtype=bool)
            self.extra = self.inferred.copy()
            self.solve_count = 0
            self.infeasible = 0
            self.null_noise = np.full(self.nz,.2)
            self.null_updates = np.zeros(self.nz,int)
            self.event_bounds = []

        def _sense(self,obs):
            previous,older = self.count_1,self.count_2
            q,prev = self.cd_q_cur,self.cd_q_prev
            delta = 0 if previous is None or older is None else int(round(previous-older))
            hour,_ = self._clock(obs)
            if self.day_key is None or hour < self.day_key:
                self.events.clear()
                self.event_bounds.clear()
                self.inferred.fill(False)
            self.day_key = hour
            if delta and hour >= self.day_start:
                good = ~self.cd_disturbed if q is not None and prev is not None and self.cd_mode_cur else np.zeros(self.nz,bool)
                strength = np.zeros(self.nz)
                if good.sum() >= 4:
                    drift = np.where(self.cd_has_drift,self.cd_drift,0.)
                    scale = np.median(self.samples) if self.samples else 1.
                    strength = np.sign(delta)*self._ahu_demean_clean((q-prev-drift)/self.PERSON_W,good)/max(.3,scale)
                    good = good & np.isfinite(strength)
                else:
                    good = np.zeros(self.nz,bool)
                self.events.append((delta,strength,good))
                if candidate in ("feasible","tolerant"):
                    m = abs(delta)
                    tol = np.maximum(.8, 5*self.null_noise)
                    trust = good & (self.null_updates>=12) & (strength>=-tol) & (strength<=m+tol)
                    lower=np.where(trust,np.ceil(np.maximum(0.,strength-tol)),0.)
                    upper=np.where(trust,np.floor(np.minimum(m,np.maximum(0.,strength+tol))),m)
                    self.event_bounds.append((lower,upper))
            elif candidate in ("feasible","tolerant") and delta==0 and q is not None and prev is not None and self.cd_mode_cur:
                good=~self.cd_disturbed
                if good.sum()>=4:
                    signal=self._ahu_demean_clean((q-prev-np.where(self.cd_has_drift,self.cd_drift,0.))/self.PERSON_W,good)
                    scale=max(.3,float(np.median(self.samples))) if self.samples else 1.
                    self.null_noise[good]=.95*self.null_noise[good]+.05*np.abs(signal[good]/scale)
                    self.null_updates[good]+=1
            super()._sense(obs)
            if self.sense_dead or self.day_off or hour < 13 or not self.count_1 or delta > 0:
                self.inferred.fill(False)
            elif delta < 0 and sum(e[0] for e in self.events) == previous:
                self.solve_count += 1
                if candidate=="feasible":
                    mask=necessarily_empty(self.events,self.event_bounds,self.nz,max(2,self._capacity()))
                    self.infeasible += int(mask is None)
                    self.inferred = np.zeros(self.nz,bool) if mask is None else mask
                elif candidate=="tolerant":
                    self.inferred=remaining_cost(self.events,self.nz,max(2,self._capacity()),True,
                                                 self.event_bounds)>1.000001
                else:
                    self.inferred = remaining_cost(self.events,self.nz,max(2,self._capacity()),exact=candidate in ("exact","verified")) > .75

        def _targets(self,obs,estimate,hour,day):
            low,high,now,engaged = super()._targets(obs,estimate,hour,day)
            self.extra.fill(False)
            if now and engaged and hour >= 13.1 and self.leaving and not self.day_off:
                lo,hi = self.comfort[0]-4.,self.comfort[1]+4.
                self.extra = self.inferred & ~self.released & ((low>lo)|(high<hi))
                if candidate=="verified":
                    self.extra &= self.last_measured_empty
                low[self.extra] = np.minimum(low[self.extra],lo)
                high[self.extra] = np.maximum(high[self.extra],hi)
            return low,high,now,engaged

    if isinstance(candidate,str):
        DailyOccupancyFlow.__name__ = {"exact":"ExactDailyOccupancyFlow","feasible":"FeasibleDailyOccupancyFlow",
                                       "verified":"OracleVerifiedDailyFlow","tolerant":"FaultTolerantDailyFlow"}[candidate]
    return DailyOccupancyFlow


def necessarily_empty(events,bounds,zones,capacity):
    """Maximum possible final occupancy under interval evidence, via residual reachability."""
    n=len(events)
    room_in=n+np.arange(zones)
    room_out=room_in+zones
    sink=n+2*zones
    source=[]; dest=[]
    for j,(count,_,_) in enumerate(events):
        source.extend(np.full(zones,j) if count>0 else room_out)
        dest.extend(room_in if count>0 else np.full(zones,j))
    source=np.r_[source,room_in,room_out].astype(int)
    dest=np.r_[dest,room_out,np.full(zones,sink)].astype(int)
    m=len(source)
    matrix=coo_matrix((np.r_[np.ones(m),-np.ones(m)],(np.r_[source,dest],np.tile(np.arange(m),2))),
                      shape=(sink+1,m)).tocsr()
    lo=np.concatenate([v[0] for v in bounds]+[np.zeros(2*zones)])
    hi=np.concatenate([v[1] for v in bounds]+[np.full(2*zones,capacity)])
    rhs=np.r_[[e[0] for e in events],np.zeros(2*zones)]
    res=linprog(np.zeros(m),A_eq=matrix[:-1],b_eq=rhs,bounds=np.column_stack((lo,hi)),method="highs")
    if not res.success:
        return None
    forward=res.x<hi-1e-7
    reverse=res.x>lo+1e-7
    a=np.r_[source[forward],dest[reverse]]
    b=np.r_[dest[forward],source[reverse]]
    graph=coo_matrix((np.ones(len(a)),(a,b)),shape=(sink+1,sink+1)).tocsr()
    reached=np.isfinite(dijkstra(graph,indices=sink,unweighted=True))
    return (res.x[-zones:]<1e-7) & ~reached[room_out]


class Audit(ComfortTrace):
    def initialize(self,env,p,steps):
        super().initialize(env,p,steps)
        self.policy = p
        self.groups = [env.building.simulator.hvac.get_zones_for_vav(z) for z in p.zones]
        self.extra = self.false = 0
        if p.__class__.__name__ in ("OracleVerifiedDailyFlow","OracleAllVacantAfternoon"):
            p.last_measured_empty=np.zeros(p.nz,bool)

    def record(self,i,env,info,action):
        super().record(i,env,info,action)
        for z in np.flatnonzero(getattr(self.policy,"extra",False)):
            self.extra += 1
            self.false += int(any(info.zone_reward_infos[r].average_occupancy>0 for r in self.groups[z]))
        if hasattr(self.policy,"last_measured_empty"):
            self.policy.last_measured_empty=np.array([all(info.zone_reward_infos[r].average_occupancy==0 for r in rooms)
                                                      for rooms in self.groups])


def run(job):
    case,variant,steps = job
    cls = policy(variant)
    path = OUT / case / str(steps) / (cls.__name__+".json")
    if path.exists():
        return
    trace = Audit()
    row = run_case(case,cls,steps,trace)
    assert row["guarded"]==0 and trace.n==row["steps"]==steps
    row.update(digest=trace.digest.hexdigest(),worst=trace.worst, extra=trace.extra,
               occupied_extra=trace.false, solves=getattr(trace.policy,"solve_count",0),
               infeasible=getattr(trace.policy,"infeasible",0),parent_sha256=hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest())
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(row,indent=2))
    temp.replace(path)
    print(case,cls.__name__,row["score"],trace.extra,trace.false,flush=True)


def diagnose(case,steps):
    """Check event alignment and which thermal bounds exclude the actual movement."""
    learner=policy("feasible")
    class Observer(learner):
        def _sense(self,obs):
            prev,older=self.count_1,self.count_2
            super()._sense(obs)
            delta=0 if prev is None or older is None else int(round(prev-older))
            self.measured_event=(delta,self.event_bounds[-1] if delta and self.event_bounds else None)

        def _targets(self,obs,estimate,hour,day):
            return super(learner,self)._targets(obs,estimate,hour,day)

    class EventTrace(Audit):
        def initialize(self,env,p,steps):
            super().initialize(env,p,steps)
            self.events=[]
            self.actual=[]
        def record(self,i,env,info,action):
            super().record(i,env,info,action)
            self.events.append(self.policy.measured_event)
            self.actual.append([sum(info.zone_reward_infos[r].average_occupancy for r in rooms) for rooms in self.groups])

    trace=EventTrace()
    row=run_case(case,Observer,steps,trace)
    reference=json.loads((OUT/case/str(steps)/"StableCoolingEconomizer.json").read_text())
    assert row["score"]==reference["score"] and trace.digest.hexdigest()==reference["digest"] and row["guarded"]==0
    changes=np.diff(np.array(trace.actual),axis=0,prepend=np.zeros((1,len(trace.groups))))
    indices=[i for i,(delta,bounds) in enumerate(trace.events) if delta and bounds is not None and 4<=i<steps-3]
    matches={k:sum(abs(changes[i+k].sum()-trace.events[i][0])<1e-6 for i in indices) for k in range(-4,4)}
    lag=max(matches,key=matches.get)
    audit={}
    for label,sign in (("arrival",1),("departure",-1)):
        relevant=[i for i in indices if trace.events[i][0]*sign>0 and abs(changes[i+lag].sum()-trace.events[i][0])<1e-6]
        low_errors=high_errors=counterexamples=people=0
        for i in relevant:
            truth=changes[i+lag]*sign
            lo,hi=trace.events[i][1]
            low_errors+=int((lo>truth+1e-6).sum())
            high_errors+=int((hi<truth-1e-6).sum())
            counterexamples+=int(np.any((lo>truth+1e-6)|(hi<truth-1e-6)))
            people+=float(truth.sum())
        audit[label]=dict(events=len(relevant),people=people,events_excluding_truth=counterexamples,
                          false_minimum_room_events=low_errors,false_maximum_room_events=high_errors)
    report=dict(case=case,steps=steps,aligned_events_by_offset={k:int(v) for k,v in matches.items()},
                total_events=len(indices),best_offset=lag,audit=audit,parent_score=row["score"])
    (OUT/case/str(steps)/"thermal_evidence_audit.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


def compare(cases,steps):
    groups={}
    parent_name="StableCoolingEconomizer"
    for c in cases:
        folder=OUT/c/str(steps)
        records=[json.loads(p.read_text()) for p in folder.glob("*.json")]
        rows={r["policy"]:r for r in records if "policy" in r}
        parent=rows[parent_name]
        for name,r in rows.items():
            assert r["scenario"]==c and r["steps"]==steps and r["guarded"]==0
            assert r["digest"]==parent["digest"] and r["parent_sha256"]==parent["parent_sha256"]
            groups.setdefault(name,{})[c]=dict(score=r["score"], score_change_pct=100*(r["score"]/parent["score"]-1),
                severity=r["person_degree_hours"],outside=r["outside_person_hours"],peak=r["worst"]["excursion_K"],
                extra=r["extra"],occupied_extra=r["occupied_extra"])
    overall={}
    for name,g in groups.items():
        assert set(g)==set(cases)
        overall[name]=dict(score=np.mean([r["score"] for r in g.values()]),
                           **{k:sum(r[k] for r in g.values()) for k in ("severity","outside","extra","occupied_extra")})
    for row in overall.values():
        row["score_change_pct"]=100*(row["score"]/overall[parent_name]["score"]-1)
    (OUT/f"comparison_{steps}.json").write_text(json.dumps(dict(by_case=groups,overall=overall),indent=2))
    print(json.dumps(overall,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,default=1152)
    parser.add_argument("--cases",nargs="+",default=["building_train_7/denver_5","building_train_1/phoenix_5","building_train_8/fairbanks_8"])
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--exact",action="store_true")
    parser.add_argument("--followup",action="store_true")
    parser.add_argument("--diagnose",action="store_true")
    parser.add_argument("--all-empty",action="store_true")
    parser.add_argument("--tolerant",action="store_true")
    parser.add_argument("--report",action="store_true")
    args=parser.parse_args()
    if args.report:
        compare(args.cases,args.steps)
        raise SystemExit
    if args.diagnose:
        for case in args.cases:
            diagnose(case,args.steps)
        raise SystemExit
    with ProcessPoolExecutor(args.workers) as pool:
        variants = ("feasible","verified") if args.followup else ("exact",) if args.exact else (False, True)
        if args.all_empty:
            variants=("all_empty",)
        if args.tolerant:
            variants=("tolerant",)
        list(pool.map(run,[(c,v,args.steps) for c in args.cases for v in variants]))
