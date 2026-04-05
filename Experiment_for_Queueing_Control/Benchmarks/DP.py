import numpy as np


def arrival_rate_func(current_time, current_state, max_capacity, ter_time):
    base_rate = 0.5 + 0.3 * np.sin(2*np.pi * current_time / ter_time)
    return base_rate * (current_time < ter_time) * (current_state < max_capacity)


def departure_rate_func(current_time, current_state, ter_time):
    base_rate = 0.1 + 0.1 * current_time / ter_time
    return base_rate * (current_time < ter_time) * (current_state > 0)


def arrival_prob_func(current_period, current_state, max_capacity, ter_time, delta_t):
    return arrival_rate_func(current_period * delta_t, current_state, max_capacity, ter_time) * delta_t


def departure_prob_func(current_period, current_state, ter_time, delta_t):
    return departure_rate_func(current_period * delta_t, current_state, ter_time) * delta_t


ter_time = 20       # terminal time T
delta_t = 0.001
num_of_period = ter_time * 1000
max_capacity = 10
action_space = np.array([0, 1])

coefficient_1 = 10
coefficient_2 = -1
coefficient_3 = -0.1


value_matrix = np.zeros((num_of_period + 1, max_capacity + 1))
value_matrix[-1] = coefficient_3 * np.arange(max_capacity + 1)
for current_period in range(num_of_period - 1, -1, -1):
    value_matrix[current_period, 0] = (coefficient_1 * action_space * arrival_prob_func(current_period+1, 0, max_capacity, ter_time, delta_t) + action_space * arrival_prob_func(current_period+1, 0, max_capacity, ter_time, delta_t) * (value_matrix[current_period+1, 1] - value_matrix[current_period+1, 0]) + value_matrix[current_period+1, 0]).max()
    value_matrix[current_period, max_capacity] = (coefficient_2 * max_capacity * delta_t + departure_prob_func(current_period+1, max_capacity, ter_time, delta_t) * (value_matrix[current_period+1, max_capacity-1] - value_matrix[current_period+1, max_capacity]) + value_matrix[current_period+1, max_capacity]).max()
    

    for current_state in range(1, max_capacity):
        value_matrix[current_period, current_state] = ((coefficient_1 * action_space * arrival_prob_func(current_period+1, current_state, max_capacity, ter_time, delta_t) + coefficient_2 * current_state * delta_t) + action_space * arrival_prob_func(current_period+1, current_state, max_capacity, ter_time, delta_t) * (value_matrix[current_period+1, current_state+1] - value_matrix[current_period+1, current_state]) + departure_prob_func(current_period+1, current_state, ter_time, delta_t) * (value_matrix[current_period+1, current_state-1] - value_matrix[current_period+1, current_state]) + value_matrix[current_period+1, current_state]).max()

        

print("optimal_revenue_from_DP:", value_matrix[0, 0])
