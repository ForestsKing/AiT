import torch
from torch.nn.utils.rnn import pad_sequence


def normalize_masked_data(data, data_min, data_max, mask=None):
    scale = data_max - data_min
    scale = scale + (scale == 0) * 1e-12

    data_norm = (data - data_min) / scale
    if mask is not None:
        data_norm[mask == 0] = 0

    return data_norm


def collate_fn(batch, args, data_min=None, data_max=None, time_max=None):
    observed_time = []
    observed_data = []
    observed_mask = []
    predicted_time = []
    predicted_data = []
    predicted_mask = []

    for b, (record_id, tt, vals, mask) in enumerate(batch):
        n_observed_time = torch.lt(tt, args.hist_len).sum()
        observed_time.append(tt[:n_observed_time])
        observed_data.append(vals[:n_observed_time])
        observed_mask.append(mask[:n_observed_time])

        predicted_time.append(tt[n_observed_time:])
        predicted_data.append(vals[n_observed_time:])
        predicted_mask.append(mask[n_observed_time:])

    observed_time = pad_sequence(observed_time, batch_first=True)
    observed_data = pad_sequence(observed_data, batch_first=True)
    observed_mask = pad_sequence(observed_mask, batch_first=True)
    predicted_time = pad_sequence(predicted_time, batch_first=True)
    predicted_data = pad_sequence(predicted_data, batch_first=True)
    predicted_mask = pad_sequence(predicted_mask, batch_first=True)
    
    if args.normalize == 1:
        observed_data = normalize_masked_data(observed_data, data_min, data_max, observed_mask)
        predicted_data = normalize_masked_data(predicted_data, data_min, data_max, predicted_mask)

    observed_time = normalize_masked_data(observed_time, 0, time_max)
    predicted_time = normalize_masked_data(predicted_time, 0, time_max)

    data_dict = {
        "observed_time": observed_time,
        "observed_data": observed_data,
        "observed_mask": observed_mask,
        "predicted_time": predicted_time,
        "predicted_data": predicted_data,
        "predicted_mask": predicted_mask,
    }

    return data_dict
