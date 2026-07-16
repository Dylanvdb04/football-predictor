import pandas as pd
import numpy as np


def find_value_bets(df: pd.DataFrame, min_ev: float = 0.05) -> pd.DataFrame:
    """
    Compare model probabilities against market odds to find value bets.
    df must contain: model_home, model_draw, model_away, AvgH, AvgD, AvgA
    min_ev: minimum expected value threshold (default 5%)
    """
    #Copy dataframe
    df = df.copy() 

    #Extpected value calculation, probability of our model times the odds from bookmakers - 1 (to get percentage)
    EV_home = (df["model_home"]*df["AvgH"]) - 1
    EV_draw = (df["model_draw"]*df["AvgD"]) - 1
    EV_away = (df["model_away"]*df["AvgA"]) - 1

    #Add these new columns to the dataframe
    df["EV_home"] = EV_home
    df["EV_draw"] = EV_draw
    df["EV_away"] = EV_away

    #Calculate per row (match) the highest EV
    df["best_ev"] = df[["EV_home", "EV_draw", "EV_away"]].max(axis=1) 


    df.sort_values("best_ev", ascending=False, inplace = True)

    df = df[df["best_ev"] >= min_ev]

    return df

def backtest(predictions: pd.DataFrame, value_bets: pd.DataFrame) -> dict:
    """
    Evaluate model performance on historical data.
    Returns accuracy, value bet win rate, and simulated profit.
    """

    #Overall accuracy — most likely outcome vs actual result
    outcome_map = {'model_home': 'H', 'model_draw': 'D', 'model_away': 'A'}
    ftr_map     = {'home': 'H', 'draw': 'D', 'away': 'A'}
    odds_map    = {'home': 'AvgH', 'draw': 'AvgD', 'away': 'AvgA'}

    correct = 0
    for _, row in predictions.iterrows():
        #Get the highest probability, this will be the result that the model assumes is going to be the outcome
        best_col = max(['model_home', 'model_draw', 'model_away'], key=lambda c: row[c])
        if row['FTR'] == outcome_map[best_col]:
            correct += 1

    accuracy = correct / len(predictions) if len(predictions) > 0 else 0

    #Value bet win rate + simulated profit (€1 per bet)
    value_bet_wins   = 0
    value_bet_profit = 0.0

    for _, row in value_bets.iterrows():
        best_col = max(['EV_home', 'EV_draw', 'EV_away'], key=lambda c: row[c])
        outcome  = best_col.replace('EV_', '')  # 'home', 'draw', 'away'

        if row['FTR'] == ftr_map[outcome]:
            value_bet_wins   += 1
            value_bet_profit += row[odds_map[outcome]] - 1  # profit = odds - stake
        else:
            value_bet_profit -= 1  # lose the stake

    total_bets   = len(value_bets)
    win_rate     = value_bet_wins / total_bets if total_bets > 0 else 0

    return {
        'accuracy':           round(accuracy, 4),
        'total_predictions':  len(predictions),
        'correct_predictions': correct,
        'total_value_bets':   total_bets,
        'value_bet_wins':     value_bet_wins,
        'value_bet_win_rate': round(win_rate, 4),
        'simulated_profit':   round(value_bet_profit, 2),
    }




