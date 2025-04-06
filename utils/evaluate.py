import torch


def mse_with_mask(true, pred, mask, reduce="mean"):
    error = torch.square(true - pred) * mask

    error_var_sum = torch.sum(error, dim=(0, 1))
    observed_num = torch.sum(mask, dim=(0, 1))

    if reduce == "mean":
        error_var_avg = error_var_sum / (observed_num + 1e-8)

        observed_var = torch.count_nonzero(observed_num)
        error_avg = torch.sum(error_var_avg) / (observed_var + 1e-8)

        return error_avg

    elif reduce == "sum":
        return error_var_sum, observed_num

    else:
        raise ValueError(f"Invalid reduce: {reduce}")


def mae_with_mask(true, pred, mask, reduce="mean"):
    error = torch.abs(true - pred) * mask

    error_var_sum = torch.sum(error, dim=(0, 1))
    observed_num = torch.sum(mask, dim=(0, 1))

    if reduce == "mean":
        error_var_avg = error_var_sum / (observed_num + 1e-8)

        observed_var = torch.count_nonzero(observed_num)
        error_avg = torch.sum(error_var_avg) / (observed_var + 1e-8)

        return error_avg

    elif reduce == "sum":
        return error_var_sum, observed_num

    else:
        raise ValueError(f"Invalid reduce: {reduce}")
