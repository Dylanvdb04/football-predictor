import click
from pathlib import Path
from models.loader import load_league
from models.poisson_model import fit_model
from models.predictor import attach_predictions
from analytics.odds import implied_probabilities
from analytics.value import find_value_bets
from views.display import display_predictions, display_value_bets
from views.html_report import generate_report
from analytics.value import find_value_bets, backtest

base_dir = Path('data')

LEAGUE_MAP = {
    'Premier League': 'premier_league',
    'Eredivisie': 'eredivisie',
}

def run_pipeline(league: str, test_season: str):
    """Shared pipeline for both commands."""
    folder = LEAGUE_MAP.get(league)
    if not folder:
        raise click.BadParameter(f"League must be one of: {list(LEAGUE_MAP.keys())}")

    click.echo(f"Loading {league} data...")
    df = load_league(base_dir / folder, league=league)

    # Train/test split
    train = df[df['Season'] != test_season]
    test  = df[df['Season'] == test_season]

    if test.empty:
        raise click.BadParameter(f"No data found for season {test_season}")

    click.echo(f"Fitting model on {len(train)} matches...")
    model = fit_model(train)

    click.echo(f"Generating predictions for {len(test)} matches...")
    predictions = attach_predictions(test, model)
    predictions = implied_probabilities(predictions)
    value_bets  = find_value_bets(predictions)

    return model, predictions, value_bets


@click.group()
def cli():
    """Football Match Predictor — Poisson Model"""
    pass


@cli.command()
@click.option('--league', default='Premier League', show_default=True,
              help='League to predict (Premier League or Eredivisie)')
@click.option('--test-season', default='2025-26', show_default=True,
              help='Season to use as test set (e.g. 2025-26)')
def predict(league, test_season):
    """Display match predictions and value bets in the terminal."""
    model, predictions, value_bets = run_pipeline(league, test_season)
    display_predictions(predictions, league)
    display_value_bets(value_bets, league)

    #Only backtest if results are available
    has_results = 'FTR' in predictions.columns and predictions['FTR'].notna().any()
    if has_results:
        results = backtest(predictions, value_bets)
        click.echo("\n=== Backtest Results ===")
        click.echo(f"Overall Accuracy:    {results['correct_predictions']}/{results['total_predictions']} ({results['accuracy']*100:.1f}%)")
        click.echo(f"Value Bet Win Rate:  {results['value_bet_wins']}/{results['total_value_bets']} ({results['value_bet_win_rate']*100:.1f}%)")
        click.echo(f"Simulated Profit:    €{results['simulated_profit']:.2f} on €{results['total_value_bets']:.0f} staked")
    else:
        click.echo("\nFuture season detected — backtest not available.")


@cli.command()
@click.option('--league', default='Premier League', show_default=True,
              help='League to predict (Premier League or Eredivisie)')
@click.option('--test-season', default='2025-26', show_default=True,
              help='Season to use as test set (e.g. 2025-26)')
def report(league, test_season):
    """Generate an HTML report with predictions and value bets."""
    model, predictions, value_bets = run_pipeline(league, test_season)

    output_path = Path(f"report_{league.lower().replace(' ', '_')}_{test_season}.html")
    generate_report(
        model=model,
        value_bets=value_bets,
        league=league,
        test_season=test_season,
        output_path=output_path,
        predictions=predictions
    )
    click.echo(f"Report saved to {output_path}")


if __name__ == '__main__':
    cli()