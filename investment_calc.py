import numpy as np
import matplotlib.pyplot as plt

def calculate_investment_return(initial_investment, years, assets_data, correlations):
    """
    Calculates the projected investment return over a specified number of years,
    variance, and volatility dynamically.
    """

    # 1. Lock in the order of assets to ensure matrix alignment
    assets = list(assets_data.keys())

    # 2. Extract weights and returns into numpy arrays using comprehensions
    weights = np.array([assets_data[asset]['weight'] for asset in assets])

    # 3. Extract return rates into a numpy array
    return_rates = np.array([assets_data[asset]['return'] for asset in assets])

    # 3. Build the Covariance Matrix with a 2D List Comprehension
    # Math: Cov(i, j) = StdDev(i) * StdDev(j) * Correlation(i, j)
    cov_matrix = np.array([
        [
            assets_data[i]['std_dev'] * assets_data[j]['std_dev'] * correlations[i][j]
            for j in assets
        ] 
        for i in assets
    ])
    
    # 4. Matrix Operations for Risk and Return
    port_variance = weights.T @ cov_matrix @ weights
    port_volatility = np.sqrt(port_variance)

    # Calculate the return for the current year based on the share return rates
    annual_return = sum(weight * return_rate for weight, return_rate in zip(weights, return_rates))
    cagr = annual_return - (port_variance / 2)

    # 3. Create Time Arrays
    # Creates an array from year 0 to year 10: [0, 1, 2, ..., 10]
    time_horizon = np.arange(0, years + 1)
    expected_wealth = initial_investment * (np.exp(cagr * time_horizon))

    print(f"Initial investment: {initial_investment}")
    print(f"CAGR: {cagr}")
    print(f"Expected growth at year 0: {expected_wealth[0]}")

    # 5. Calculate Upper and Lower Bounds (95% Confidence)
    # Risk scales by the square root of time
    risk_over_time = port_volatility * np.sqrt(time_horizon)
    upper_bound_90 = initial_investment * (np.exp((cagr * time_horizon) + (1.28 * risk_over_time)))
    upper_bound_75 = initial_investment * (np.exp((cagr * time_horizon) + (0.67 * risk_over_time)))
    lower_bound_90 = initial_investment * (np.exp((cagr * time_horizon) - (1.28 * risk_over_time)))
    lower_bound_75 = initial_investment * (np.exp((cagr * time_horizon) - (0.67 * risk_over_time)))

    # 6. Plotting the "Cone of Uncertainty"
    plt.figure(figsize=(10, 6))

    # Plot the three lines
    plt.plot(time_horizon, expected_wealth, label='Expected Growth', color='blue', linewidth=2)
    plt.plot(time_horizon, upper_bound_90, label='90% Upper Bound', color='green', linestyle='--')
    plt.plot(time_horizon, lower_bound_90, label='90% Lower Bound', color='red', linestyle='--')
    plt.plot(time_horizon, upper_bound_75, label='75% Upper Bound', color='orange', linestyle='--')
    plt.plot(time_horizon, lower_bound_75, label='75% Lower Bound', color='purple', linestyle='--')

    # Fill the area between the bounds to create the "cone"
    plt.fill_between(time_horizon, lower_bound_90, upper_bound_90, color='green', alpha=0.2)
    plt.fill_between(time_horizon, lower_bound_75, upper_bound_75, color='orange', alpha=0.2)

    # Format the chart
    plt.title(f'10-Year Portfolio Growth Projection (Initial: ${initial_investment:,})')
    plt.xlabel('Years')
    plt.ylabel('Portfolio Growth ($)')
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)

    # Display the plot
    plt.show()

    return





# Individual Asset Data (Weights must sum to 1.0)
MASTER_ASSETS = {
    'VAS': {'weight': 0.362, 'return': 0.1069, 'std_dev': 0.13},
    'V500': {'weight': 0.638, 'return': 0.1546, 'std_dev': 0.15},
}

# Pairwise Correlation Matrix (rho ranges from -1 to 1)
# The correlation of an asset with itself is always 1.0
MASTER_CORRELATIONS = {
    'VAS': {'VAS': 1.00, 'V500': 0.72},
    'V500': {'VAS': 0.72, 'V500': 1.00}
}

INITIAL_INVESTMENT = 1000
YEARS = 30

calculate_investment_return(INITIAL_INVESTMENT, YEARS, MASTER_ASSETS, MASTER_CORRELATIONS)