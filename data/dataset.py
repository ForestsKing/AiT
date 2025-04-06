import torch
from torch.utils.data import Dataset


def time_chunk(data, hist_len, pred_len, month_num=None):
    chunk_data = []
    for b, (record_id, tt, vals, mask) in enumerate(data):
        t_max = int(tt.max()) if month_num is None else month_num

        for st in range(0, t_max - hist_len, pred_len):
            et = st + hist_len + pred_len
            idx = torch.where((tt >= st) & (tt < et))[0]
            new_id = f"{record_id}_{st // pred_len}"
            chunk_data.append((new_id, tt[idx] - st, vals[idx], mask[idx]))

    return chunk_data


class MyDataset(Dataset):
    def __init__(self, data, args):

        if args.dataset == "PhysioNet" or args.dataset == "MIMIC":
            self.data = data
        elif args.dataset == "Activity":
            self.data = time_chunk(data, args.hist_len, args.pred_len)
        elif args.dataset == "USHCN":
            self.data = time_chunk(data, args.hist_len, args.pred_len, month_num=48)
        else:
            raise ValueError(f"Invalid dataset: {args.dataset}")

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return len(self.data)
