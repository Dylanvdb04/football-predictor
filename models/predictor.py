import numpy as np
import pandas as pd
from models.poisson_model import predict_match


def attach_predictions(df: pd.DataFrame, model: dict) -> pd.DataFrame:
    """
    Attach model predictions to a DataFrame of matches.
    NOTE: df should only contain the test set, not training data.
    """

    df = df.copy()
    df = df.reset_index(drop=True)


    results = []
    for _,row in df.iterrows():
        prediction = predict_match(model, row["HomeTeam"], row["AwayTeam"])
        results.append(prediction)

    results_df = pd.DataFrame(results)

    df["model_home"] = results_df["home_win"]
    df["model_draw"] = results_df["draw"]
    df["model_away"] = results_df["away_win"]
    df["lambda_home"] = results_df["lambda_home"]
    df["lambda_away"] = results_df["lambda_away"]

    return df




