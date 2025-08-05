#!/usr/bin/env python
# coding: utf-8


import os
import torch
import pandas as pd
import numpy as np

from joblib import Parallel, delayed
from tqdm import tqdm

from rlportfolio.environment import PortfolioOptimizationEnv
from rlportfolio.algorithm import PolicyGradient
from rlportfolio.data import GroupByScaler

import logging

logging.getLogger("matplotlib.font_manager").disabled = True

device = "cuda" if torch.cuda.is_available() else "cpu"

# number of jobs to run
N_JOBS = 8
# number of runs per lambda value
N_RUNS = 50

# data variables
MARKET = "IBOVESPA"
DATE_COLUMN = "date"
TIC_LIST = [
    "VALE3.SA",
    "PETR4.SA",
    "ITUB4.SA",
    "BBDC4.SA",
    "BBAS3.SA",
    "RENT3.SA",
    "LREN3.SA",
    "PRIO3.SA",
    "WEGE3.SA",
    "ABEV3.SA",
]
# TIC_LIST = ["AAPL", "CMCSA", "CSCO", "FB", "HBAN", "INTC",
#             "MSFT", "MU", "NVDA", "QQQ", "XIV"]


market_temporal = pd.read_csv("{}_temporal_data.csv".format(MARKET))
market_temporal = market_temporal[market_temporal["tic"].isin(TIC_LIST)]

df_portfolio = market_temporal[[DATE_COLUMN, "tic", "close", "high", "low"]]

df_portfolio_train = df_portfolio[
    (df_portfolio["date"] >= "2011-01-01") & (df_portfolio["date"] < "2019-12-31")
]
df_portfolio_test = df_portfolio[
    (df_portfolio["date"] >= "2019-10-17") & (df_portfolio["date"] < "2020-12-31")
]

# scaler = GroupByScaler(columns = ["close", "high", "low"], by="tic")
# df_portfolio_train = scaler.fit_transform(df_portfolio_train)
# df_portfolio_test = scaler.transform(df_portfolio_test)

lambdas_to_test = [0, 0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0]
runs_per_value = 50


def exec_run(run, lambda_, lambda_str):
    # random seeds for reproducibility
    np.random.seed(run)
    torch.manual_seed(run)
    
    environment_train = PortfolioOptimizationEnv(
        df_portfolio_train,
        initial_amount=100000,
        state_normalization="by_last_close",
        comission_fee_pct=0.0025,
        time_window=50,
        features=["close", "high", "low"],
        time_column=DATE_COLUMN,
        time_format="%Y-%m-%d",
        print_metrics=False,
        plot_graphs=False,
    )

    environment_test = PortfolioOptimizationEnv(
        df_portfolio_test,
        initial_amount=100000,
        state_normalization="by_last_close",
        comission_fee_pct=0.0025,
        time_window=50,
        features=["close", "high", "low"],
        time_column=DATE_COLUMN,
        time_format="%Y-%m-%d",
        print_metrics=False,
        plot_graphs=False,
    )

    algo = PolicyGradient(
        environment_train,
        sample_bias=0.002,
        batch_size=200,
        lr=5e-5,
        objective_function="fapv_ratio",
        objective_lambda=lambda_,
        # use_tensorboard=True,
        # summary_writer_kwargs={
        #     "log_dir": "{}/tensorboard/fapv_ratio_lambda/lambda_{}_run_{}".format(
        #         MARKET, lambda_str, run
        #     )
        # },
        device=device,
    )

    _, val_metrics = algo.train(
        steps=200000,
        logging_period=20000,
        val_env=environment_test,
        val_period=20000,
        val_gradient_steps=60,
        val_lr=1e-4, 
        val_sample_bias=0.05,
        progress_bar=False,
    )

    val_metrics["run_id"] = run
    val_metrics["values_ts"] = environment_test._asset_memory["final"]
    val_metrics["actions_ts"] = environment_test._actions_memory

    return val_metrics


for lambda_ in lambdas_to_test:
    lambda_str = str(lambda_).replace(".", "_")
    actions = []
    values = {}
    metrics = {"run_id": [], "fapv": [], "mdd": [], "sharpe": []}

    for result in tqdm(
        Parallel(n_jobs=N_JOBS, return_as="generator")(
            delayed(exec_run)(run, lambda_, lambda_str) for run in range(1, N_RUNS + 1)
        ),
        desc="Lambda {}".format(lambda_),
        total=N_RUNS,
    ):
        actions.append(result["actions_ts"])
        values["run_{}".format(result["run_id"])] = result["values_ts"]
        metrics["run_id"].append(result["run_id"])
        metrics["fapv"].append(result["fapv"])
        metrics["mdd"].append(result["mdd"])
        metrics["sharpe"].append(result["sharpe"])

    # save metrics
    directories = [
        "./{}/logs/fapv_ratio_lambda/actions/".format(MARKET),
        "./{}/logs/fapv_ratio_lambda/values/".format(MARKET),
        "./{}/logs/fapv_ratio_lambda/metrics/".format(MARKET),
    ]
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
    np.save(
        "{}/logs/fapv_ratio_lambda/actions/lambda_{}.npy".format(MARKET, lambda_str),
        np.array(actions),
    )
    values = pd.DataFrame(values).to_csv(
        "{}/logs/fapv_ratio_lambda/values/lambda_{}.csv".format(MARKET, lambda_str)
    )
    metrics = pd.DataFrame(metrics).to_csv(
        "{}/logs/fapv_ratio_lambda/metrics/lambda_{}.csv".format(MARKET, lambda_str)
    )