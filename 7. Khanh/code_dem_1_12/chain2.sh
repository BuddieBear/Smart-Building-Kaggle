#!/bin/bash
cd /home/user/sb/rbwork
while pgrep -f "chain.sh" > /dev/null; do sleep 20; done
/home/user/sb/starter-kit/.venv/bin/python drun.py full/LLcap building_train_7/denver_5 building_train_8/phoenix_4 building_train_8/singapore_7 building_train_8/denver_6 building_train_5/fairbanks_5 building_train_5/atlanta_6 building_train_7/phoenix_3 building_train_1/denver_7 building_train_1/phoenix_5 building_train_1/singapore_8 building_train_5/singapore_4 building_train_7/singapore_6 building_train_4/atlanta_5 building_train_4/singapore_3 building_train_2/phoenix_6 building_train_2/singapore_1 > q5.log 2>&1
