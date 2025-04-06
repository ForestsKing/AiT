import argparse

import torch

from solver.solver import Solver
from utils.seed import fix_seed

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Irregular Multivariate Time Series Forecasting")

    parser.add_argument('--only_test', default=False, action='store_true', help='only test the model')

    parser.add_argument("--dataset", type=str, default="Activity", help="dataset name")
    parser.add_argument("--variable_num", type=int, default=12, help="number of variables")
    parser.add_argument("--hist_len", type=int, default=3000, help="length of historical data")
    parser.add_argument("--pred_len", type=int, default=1000, help="length of prediction data")
    parser.add_argument("--normalize", type=int, default=1, help="normalize the data or not")

    parser.add_argument("--data_path", type=str, default="./dataset/", help="path of the dataset")
    parser.add_argument("--save_path", type=str, default="./checkpoint/", help="path of the checkpoint")

    parser.add_argument("--hidden_dim", type=int, default=64, help="hidden dimension of the model")
    parser.add_argument("--head_num", type=int, default=4, help="number of heads in Transformer")
    parser.add_argument("--layer_num", type=int, default=3, help="number of layers in Transformer")

    parser.add_argument("--itr", type=int, default=1, help="number of iterations")
    parser.add_argument("--epoch", type=int, default=1000, help="number of epochs")
    parser.add_argument("--patience", type=int, default=40, help="number of patience in EarlyStopper")
    parser.add_argument("--t_max", type=int, default=20, help="number of t_max in CosineAnnealingLR")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate")

    parser.add_argument("--seed", type=int, default=3407, help="seed for reproducibility")
    parser.add_argument("--use_gpu", type=bool, default=True, help="use GPU or not")
    parser.add_argument("--device", type=int, default=0, help="device number of GPU")

    args = parser.parse_args()
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    print("\n=====================Args========================")
    print(args)
    print("=================================================\n")

    fix_seed(args.seed)

    for ii in range(args.itr):
        setting = "{0}_hl{1}_pl{2}_d{3}_h{4}_l{5}_{6}".format(
            args.dataset,
            args.hist_len,
            args.pred_len,
            args.hidden_dim,
            args.head_num,
            args.layer_num,
            ii
        )

        print(f"\n>>>>>>>>  initing : {setting}  <<<<<<<<\n")
        solver = Solver(args, setting)

        if not args.only_test:
            print(f"\n>>>>>>>>  training : {setting}  <<<<<<<<\n")
            solver.train()

        print(f"\n>>>>>>>>  testing : {setting}  <<<<<<<<\n")
        solver.test()

        torch.cuda.empty_cache()

    print("\nDone!\n")
