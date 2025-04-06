import os
from time import time

import numpy as np
import torch
from sklearn import model_selection
from torch.optim.adam import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.collate import collate_fn
from data.dataset import MyDataset
from model.model import AiT
from utils.evaluate import mse_with_mask, mae_with_mask
from utils.stopper import Stopper
from utils.tool import get_data_min_max


class Solver:
    def __init__(self, args, setting):
        self.args = args
        self.setting = setting

        self.device = self._acquire_device()
        self.model_path = self._make_dirs()
        self.train_loader, self.valid_loader, self.test_loader = self._get_loader()

        self.model = AiT(args).to(self.device)
        self.optimizer = Adam(self.model.parameters(), lr=self.args.lr)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=self.args.t_max)
        self.stopper = Stopper(patience=self.args.patience, path=f"{self.model_path}/checkpoint.pth")

    def _acquire_device(self):
        if self.args.use_gpu:
            device = torch.device(f"cuda:{self.args.device}")
            print(f"Use GPU: cuda:{self.args.device}\n")
        else:
            device = torch.device("cpu")
            print("Use CPU\n")

        return device

    def _make_dirs(self):
        model_path = os.path.join(self.args.save_path, self.setting)
        if not os.path.exists(model_path):
            os.makedirs(model_path)

        return model_path

    def _get_loader(self):
        total_data = torch.load(f"{self.args.data_path}/{self.args.dataset}.pt", map_location=self.device)
        seen_data, test_data = model_selection.train_test_split(total_data, train_size=0.8)
        train_data, val_data = model_selection.train_test_split(seen_data, train_size=0.75)

        train_set = MyDataset(train_data, self.args)
        valid_set = MyDataset(val_data, self.args)
        test_set = MyDataset(test_data, self.args)

        print(f"Total Data Number: {len(train_set.data) + len(valid_set.data) + len(test_set.data)}")
        print(f"Train Data Number: {len(train_set.data)}")
        print(f"Valid Data Number: {len(valid_set.data)}")
        print(f"Test Data Number: {len(test_set.data)}\n")

        data_min, data_max = get_data_min_max(seen_data, self.device)
        time_max = torch.tensor(self.args.hist_len + self.args.pred_len)

        train_loader = DataLoader(
            train_set, batch_size=self.args.batch_size, shuffle=True,
            collate_fn=lambda batch: collate_fn(batch, self.args, data_min, data_max, time_max))
        valid_loader = DataLoader(
            valid_set, batch_size=self.args.batch_size, shuffle=False,
            collate_fn=lambda batch: collate_fn(batch, self.args, data_min, data_max, time_max))
        test_loader = DataLoader(
            test_set, batch_size=self.args.batch_size, shuffle=False,
            collate_fn=lambda batch: collate_fn(batch, self.args, data_min, data_max, time_max))

        return train_loader, valid_loader, test_loader

    def train(self):
        for e in range(self.args.epoch):
            start = time()

            train_loss = []
            self.model.train()
            for batch_dict in tqdm(self.train_loader):
                self.optimizer.zero_grad()
                pred = self.model(
                    batch_dict["observed_time"],
                    batch_dict["observed_data"],
                    batch_dict["observed_mask"],
                    batch_dict["predicted_time"],
                )
                loss = mse_with_mask(batch_dict["predicted_data"], pred, batch_dict["predicted_mask"], "mean")
                train_loss.append(loss.item())
                loss.backward()
                self.optimizer.step()

            valid_loss = []
            self.model.eval()
            with torch.no_grad():
                for batch_dict in tqdm(self.valid_loader):
                    pred = self.model(
                        batch_dict["observed_time"],
                        batch_dict["observed_data"],
                        batch_dict["observed_mask"],
                        batch_dict["predicted_time"],
                    )
                    loss = mse_with_mask(batch_dict["predicted_data"], pred, batch_dict["predicted_mask"], "mean")
                    valid_loss.append(loss.item())

            train_loss, valid_loss = np.mean(train_loss), np.mean(valid_loss)
            end = time()

            print("Epoch: {0} || Train Loss: {1:.6f} Valid Loss: {2:.6f} || LR: {3:.6f} || Cost: {4:.6f}".format(
                e, train_loss, valid_loss, self.optimizer.param_groups[0]["lr"], end - start)
            )

            self.scheduler.step()

            self.stopper(valid_loss, self.model)
            if self.stopper.early_stop:
                break

    def test(self):
        self.model.load_state_dict(torch.load(f"{self.model_path}/checkpoint.pth", map_location=self.device))

        mse_var_sum = torch.zeros(self.args.variable_num).to(self.device)
        mae_var_sum = torch.zeros(self.args.variable_num).to(self.device)
        observed_num = torch.zeros(self.args.variable_num).to(self.device)

        self.model.eval()
        with torch.no_grad():
            for batch_dict in tqdm(self.test_loader):
                pred = self.model(
                    batch_dict["observed_time"],
                    batch_dict["observed_data"],
                    batch_dict["observed_mask"],
                    batch_dict["predicted_time"],
                )
                mse, num = mse_with_mask(batch_dict["predicted_data"], pred, batch_dict["predicted_mask"], "sum")
                mae, num = mae_with_mask(batch_dict["predicted_data"], pred, batch_dict["predicted_mask"], "sum")

                mse_var_sum += mse
                mae_var_sum += mae
                observed_num += num

        mse_var_avg = mse_var_sum / (observed_num + 1e-8)
        mae_var_avg = mae_var_sum / (observed_num + 1e-8)

        observed_var = torch.count_nonzero(observed_num)
        mse_avg = torch.sum(mse_var_avg) / (observed_var + 1e-8)
        mae_avg = torch.sum(mae_var_avg) / (observed_var + 1e-8)

        print(f"Test MSE: {mse_avg:.6f} || Test MAE: {mae_avg:.6f}")

        f = open("./result.txt", "a")
        f.write(f"{self.setting}\n")
        f.write(f"MSE:{mse_avg:.6f}, MAE:{mae_avg:.6f}\n")
        f.write("\n")
        f.close()
