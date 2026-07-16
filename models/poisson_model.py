import numpy as np
import pandas as pd
from scipy.stats import poisson
from scipy.optimize import minimize


def fit_model(df: pd.DataFrame) -> dict:
    """
    Fit attack/defense parameters for each team using maximum likelihood estimation.
    Returns a dict with team parameters and home advantage.
    """
    #Get all the unique teams extracted from the dataframe using relevant HomeTeam and AwayTeam columns
    teams = sorted(set(df['HomeTeam'].unique()) | set(df['AwayTeam'].unique()))

    #Create a dictionary with all teams and give indices to them
    team_index = {}
    for i, team in enumerate(teams):
        team_index[team] = i

    #Number of teams
    n_teams = len(teams)

    def neg_log_likelihood(params):   #params is a flat array of all the numbers the optimizer is trying to find
        home_adv = params[0]
        attack = params[1: 1 + n_teams]
        defense = params[1 + n_teams:]

        log_likelihood = 0


        #Premier League: 1520 matches × 2 = 3040 additions per call
        #Eredivisie:     1224 matches × 2 = 2448 additions per call
        for _, row in df.iterrows():
            #This gives eventually indices. Note that team_index is a dictionary with the teams and their specified index.
            #Now, we have the team name using row[] and we get in return the index
            home_idx = team_index[row['HomeTeam']]
            away_idx = team_index[row['AwayTeam']]

            #log(λ_home) = home_adv + attack_home - defense_away. to get to lambda_home we wrap it into exp()
            #substract defense since a strong defense means fewer goals conceded. so a good defense reduces opponents expected goals
            #exp ensures that we have positive values, it is unlogical to have negative expected goals!
            lambda_home = np.exp(home_adv + attack[home_idx] - defense[away_idx])
            lambda_away = np.exp(attack[away_idx] - defense[home_idx])

            log_likelihood += poisson.logpmf(row['FTHG'], lambda_home)  # example: P(Arsenal scores 2 | λ=1.8) = poisson.logpmf(2, 1.8) = -1.34
            log_likelihood += poisson.logpmf(row['FTAG'], lambda_away)

        #we return the negative because scipy can only minimize, but we want to maximize (maximize probability) and minimizing a negative number is mathematically identical to maximizing the original.
        #Example, log_likelihood returns negative numbers, but we want to be as close as possible to 0, hence we want to maximize this.
        #This is the same as minimizing the positive of that negative number, since scipy can only minimize, we need to put a - before this. 
        return -log_likelihood


    #Initial guess: all parameters start at 0. this is the starting point of the minimizer.
    initial_params = np.zeros(1 + 2 * n_teams)   #1D array with 0's of length (1+ 20 + 20) when there are 20 teams for example


    result = minimize(
        neg_log_likelihood,
        initial_params,
        method='L-BFGS-B',
    )
    #The updating of parameters happens inside minimize(). The whole algorithm and background calculations happen inside the scipy 
    #ILLUSTRATION:
    #minimize() tries params = [0, 0, 0, 0, ...]       → score = 4821.3
    #minimize() tries params = [0.1, 0.05, -0.02, ...]  → score = 4790.1  (better)
    #minimize() tries params = [0.12, 0.06, -0.03, ...] → score = 4785.7  (better)
    #...thousands of iterations...
    #minimize() tries params = [0.23, 0.41, -0.18, ...] → score = 3912.4  (converged)



    #Unpack fitted parameters, these are our final estimations and these parameters produced the best "objective"
    home_adv = result.x[0]
    attack = result.x[1: 1 + n_teams]
    defense = result.x[1 + n_teams:]


    return {
        'teams': teams,
        'team_index': team_index,
        'home_advantage': home_adv,
        'attack': dict(zip(teams, attack)),
        'defense': dict(zip(teams, defense)),
    }



def get_lambda(model: dict, home_team: str, away_team: str) -> tuple:
    """
    Compute expected goals (lambda) for both teams in a match.
    """

    #This function takes as input the model parameters for each team, the home team name and the away team name of interest.
    #Then, it extracts the relevant parameters for the home and away team from the model, including the home advantage, attack strength, and defense strength.
    #Based on these parameters, it calculates the expected goals (lambda) for both the home and away teams using the Poisson model formula.

    #This average is for teams who are promoted to the premier league. If this is the case, then their is less data avalaible for these teams so we need to assume an average
    avg_attack = sum(model['attack'].values()) / len(model['attack'])
    avg_defense = sum(model['defense'].values()) / len(model['defense'])

    #The key change is .get(team, fallback) instead of [team] — if the team doesn't exist in the dictionary, it returns the league average instead of crashing.
    home_adv = model['home_advantage']
    attack_h = model['attack'].get(home_team, avg_attack)
    defense_h = model['defense'].get(home_team, avg_defense)
    attack_a = model['attack'].get(away_team, avg_attack)
    defense_a = model['defense'].get(away_team, avg_defense)

    lambda_home = np.exp(home_adv + attack_h - defense_a)
    lambda_away = np.exp(attack_a - defense_h)

    return lambda_home, lambda_away


def predict_match(model: dict, home_team: str, away_team: str, max_goals: int = 10) -> dict:
    """
    Predict win/draw/loss probabilities for a match using a score matrix.
    """
    lambda_home, lambda_away = get_lambda(model, home_team, away_team)

    # Build score matrix
    home_probs = np.array([poisson.pmf(i, lambda_home) for i in range(max_goals + 1)])
    away_probs = np.array([poisson.pmf(i, lambda_away) for i in range(max_goals + 1)])
    score_matrix = np.outer(home_probs, away_probs)

    # Sum probabilities
    home_win = np.sum(np.tril(score_matrix, -1)) #In this case, tril with -1 as an argument means that we take the lower triangle of the score matrix, excluding the diagonal. This corresponds to all outcomes where the home team scores more goals than the away team, which is a home win.
    draw = np.sum(np.diag(score_matrix))
    away_win = np.sum(np.triu(score_matrix, 1)) #In this case, triu with 1 as an argument means that we take the upper triangle of the score matrix, excluding the diagonal. This corresponds to all outcomes where the away team scores more goals than the home team, which is an away win.

    return {
        'home_team': home_team,
        'away_team': away_team,
        'lambda_home': round(lambda_home, 3),
        'lambda_away': round(lambda_away, 3),
        'home_win': round(home_win, 4),
        'draw': round(draw, 4),
        'away_win': round(away_win, 4),
    }


