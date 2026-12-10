
import hashlib,json,pathlib,sys
s=pathlib.Path('C:/Users/Personal/Documents/Codex/2026-12-05/c-i-link-x20/starter-kit')
sys.path.insert(0,str(s))
from smart_buildings import evaluate
policy=pathlib.Path('C:/Users/Personal/Documents/Codex/2026-12-05/c-i-link-x20/outputs/H-021-full20-4991666e/policy.py').read_text()
assert hashlib.sha256(policy.encode()).hexdigest()=='05c6628f17e3604893cd22dc1974050620727461621c30b038982836e5e780a7'
expected={'building_train_4/denver_2': '9e0ad79fd478cdeba7e551f386c38756d974802e3e91fa8a1092c5a8c6f17c88', 'building_train_5/singapore_4': '14505510f02546596628d977bd3be1e21e2d41a4fa7dd083d545ac73fc054b30', 'building_train_5/phoenix_1': 'cf7e96cf9d79e7db50c219b95fa8b0c5592b0b67b1327b8f16c0a13229b8f029', 'building_train_4/singapore_3': 'a8e54e62a9df08d0428d41abdbb15ed0037230d746d5ab85b5e8568010dfe6ea', 'building_train_5/atlanta_6': 'c6c3b6ecda0765c8fa13ef9478ed6ec542e0ea724b321d7f21d973fbfcfa1eac', 'building_train_4/phoenix_8': '494c124b48a0261a5a468adae014c5ad20222a88527cff13fc4e257a79de07a3'}
for name,digest in expected.items():
 p=s/'smart_buildings/training_scenarios'/name
 assert hashlib.sha256((p/'config.gin').read_text().encode()).hexdigest()==digest
 assert (p/'floor_plan.npy').is_file() and (p/'zone_map.npy').is_file()
print('LAPTOP ENV AND CONFIG VERIFIED')
