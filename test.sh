python main.py --dataset PhysioNet --variable_num 41 --normalize 1 --hist_len 24 --pred_len 24 --only_test
python main.py --dataset MIMIC --variable_num 96 --normalize 1 --hist_len 24 --pred_len 24 --only_test
python main.py --dataset Activity --variable_num 12 --normalize 1 --hist_len 3000 --pred_len 1000 --only_test
python main.py --dataset USHCN --variable_num 5 --normalize 0 --hist_len 24 --pred_len 1 --only_test
