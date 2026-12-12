"""Ước lượng 'trần' cải thiện cho từng hướng từ các lần chạy có sẵn (không chạy mô phỏng mới)."""
import sys, glob, numpy as np, pandas as pd
pd.set_option('display.width', 200); pd.set_option('display.float_format', '{:.6f}'.format)
for f in sys.argv[1:]:
    df = pd.read_csv(f); n = len(df)
    ts = pd.to_datetime(df.timestamp)
    comfort = -0.6*df.normalized_productivity_regret/n
    energy = (0.2*df.normalized_energy_cost + 0.2*df.normalized_carbon_emission)/n
    score = comfort.sum()+energy.sum()
    occ = df.occ.values > 0
    # ngày có người
    day = ts.dt.normalize()
    occ_day = df.groupby(day).occ.max() > 0
    is_occ_day = day.map(occ_day).values
    # giờ làm việc theo lịch: 6h-19h ngày có người
    h = ts.dt.hour.values
    work = is_occ_day & (h >= 6) & (h < 19)
    pre = is_occ_day & (h < 6)          # đêm/sáng sớm trước giờ làm của ngày có người
    post = is_occ_day & (h >= 19)
    off = ~is_occ_day                   # cuối tuần / ngày lễ / ngày vắng
    # thứ Hai hoặc ngày có người đầu tiên sau >=1 ngày vắng
    od = occ_day.values; first_after_gap = np.r_[False, od[1:] & ~od[:-1]]
    fad = pd.Series(first_after_gap, index=occ_day.index)
    is_fad = day.map(fad).values.astype(bool)
    gas_share = df.natural_gas_energy_cost.sum()/(df.natural_gas_energy_cost.sum()+df.electricity_energy_cost.sum())
    print(f'== {f.split("/")[-1][:-4]}   score {score:.6f}   comfort {comfort.sum()/score:.1%}   gas/(gas+điện) tiền {gas_share:.1%}')
    for name, m in [('giờ làm 6-19h', work), ('trước 6h ngày làm', pre), ('sau 19h ngày làm', post), ('ngày vắng (cuối tuần/lễ)', off)]:
        print(f'   năng lượng {name:26s}: {energy[m].sum():.6f}  ({energy[m].sum()/score:5.1%} score)')
    print(f'   comfort ngày đầu sau kỳ vắng   : {comfort[is_fad].sum():.6f}  ({comfort[is_fad].sum()/score:5.1%} score)  | comfort ngày khác {comfort[~is_fad].sum():.6f}')
    print(f'   năng lượng ngày đầu sau kỳ vắng: {energy[is_fad].sum():.6f}  ({energy[is_fad].sum()/score:5.1%} score), số ngày như vậy: {int(fad.sum())}/{int(occ_day.sum())} ngày có người')
