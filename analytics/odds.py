
import pandas as pd

def implied_probabilities(df: pd.DataFrame, odds_type: str = 'Avg') -> pd.DataFrame:
    """
    Convert bookmaker odds to fair implied probabilities.
    odds_type: 'Avg' for market average, 'B365' for Bet365
    """

    df = df.copy()

    #Extract the columns we want, either Avg or the ones from Bet365

    home = df[odds_type + "H"]
    draw = df[odds_type + "D"]
    away = df[odds_type + "A"]

    #Calculate inflated prob via 1/odds
    home_inflated = 1/home
    draw_inflated = 1/draw
    away_inflated = 1/away

    #Now we will proceed to calculate the implied "true" probabilities
    total = home_inflated + draw_inflated + away_inflated

    home_implied = home_inflated / total
    draw_implied = draw_inflated / total
    away_implied = away_inflated / total

    df["implied_home"] = home_implied
    df["implied_draw"] = draw_implied
    df["implied_away"] = away_implied

    return df