import math
import numpy as np
from gurobipy import GRB, Model, quicksum
import random
import time
from scipy import stats
from joblib import Parallel, delayed
from scipy.stats import t

#### For Experiment Two

delta_t = 0.5           # Time discretization level: 1, 0.5, 0.2, 0.1, 0.05

num_of_resource = 6
num_of_product = 9
num_of_segment = 3

# Extend the original consumption matrix by adding a zero column at the end to represent the non-purchase option
extended_consumption_matrix = np.array([[1, 0, 0, 0, 0, 0, 1, 0, 0, 0],
                                        [0, 1, 0, 0, 0, 0, 0, 1, 0, 0],
                                        [0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
                                        [0, 0, 0, 1, 0, 0, 1, 0, 0, 0],
                                        [0, 0, 0, 0, 1, 0, 0, 1, 0, 0],
                                        [0, 0, 0, 0, 0, 1, 0, 0, 1, 0]])

# Extend the original product fare vector by adding a zero element at the end to represent the non-purchase option
extended_product_fare = np.array([8, 10, 6, 8, 10, 6, 9, 12, 7, 0])

init_capacity = np.array([12, 20, 16, 20, 12, 16])

true_segment_weights = np.array([2, 2, 4])
true_segment_probs = true_segment_weights / true_segment_weights.sum()

no_choice_weights = np.array([[1],
                              [1],
                              [5]])

true_MNL_weights = np.array([[5, 10, 1, 0, 0, 0, 0, 0, 0],
                             [0, 0, 0, 5, 10, 1, 0, 0, 0],
                             [0, 0, 0, 0, 0, 0, 5, 1, 10]])
segment_indicator = np.array([[1, 1, 1, 0, 0, 0, 0, 0, 0],
                              [0, 0, 0, 1, 1, 1, 0, 0, 0],
                              [0, 0, 0, 0, 0, 0, 1, 1, 1]])

MNL_weights = segment_indicator * true_MNL_weights   # size [num_of_seg, n]

seg_pro_list = [np.where(row == 1)[0] for row in segment_indicator]

ter_time = 200
true_arrival_rate = 0.8
seg_arr_rates = np.array([0.2, 0.2, 0.4])

num_of_period = math.ceil(ter_time / delta_t)
true_arrival_prob = true_arrival_rate * delta_t
period_list = [period for period in range(1, num_of_period + 1)]
extended_period_list = period_list + [num_of_period + 1]

opt_tol = 0.01      # optimality tolerance


def ava_product_func(current_state):
    # Output: binary row vector, length n
    ava_product = np.all(current_state >= (extended_consumption_matrix[:, :-1]).T, axis=1)
    return ava_product



def choice_distribution(offer_set):
    # Input: tuple of pros
    # Output: row vector, length n+1, numpy array

    action = [1 if pro in offer_set else 0  for pro in range(num_of_product)]

    ava_MNL_weights = action * MNL_weights       # size: [num_of_seg, n]

    extended_ava_MNL_weights = np.hstack((ava_MNL_weights, no_choice_weights))      # size: [num_of_seg, n+1]

    extended_segment_probs = extended_ava_MNL_weights / extended_ava_MNL_weights.sum(axis=1, keepdims=True) * true_segment_probs[:, np.newaxis]     # size: [num_of_seg, n+1]
    return extended_segment_probs.sum(axis=0)


# Determine the sub-assortment in each segment
def seg_offer_set(seg, seg_valid_pro_weight):
    num_valid_pros = len(seg_valid_pro_weight)
    if num_valid_pros == 0:
        return tuple()

    sorted_pro_weight = sorted(seg_valid_pro_weight, key=lambda x: x[1], reverse=True)
    pros, weights = zip(*sorted_pro_weight)      # pros, weights: tuple
    current_weight_weight_sum = 0
    current_weight_sum = 0
    next_value = 0
    for inx in range(num_valid_pros):
        current_value = next_value
        next_pro, next_weight = pros[inx], weights[inx]
        current_weight_weight_sum += MNL_weights[seg, next_pro] * next_weight
        current_weight_sum += MNL_weights[seg, next_pro]
        next_value = current_weight_weight_sum / (current_weight_sum + no_choice_weights[seg, 0])
        if current_value > next_value:
            return pros[:inx]

    return pros     # tuple


def restricted_master_problem(column_list):
    mas_prob = Model()
    theta_vars = mas_prob.addVars(extended_period_list, lb=0, vtype=GRB.CONTINUOUS)
    V_vars = mas_prob.addVars(extended_period_list, num_of_resource, lb=0, vtype=GRB.CONTINUOUS)

    for period, state, offer_set in column_list:
        choice_probs = choice_distribution(offer_set)      # row vector, length n+1

        diff_of_V_x = quicksum(V_vars[period, res] * state[res] - V_vars[period + 1, res] * (state[res] - sum(true_arrival_prob * choice_probs[pro] * extended_consumption_matrix[res, pro] for pro in range(num_of_product))) for res in range(num_of_resource))
        mas_prob.addConstr(theta_vars[period] - theta_vars[period + 1] + diff_of_V_x >= sum(true_arrival_prob * choice_probs[pro] * extended_product_fare[pro] for pro in range(num_of_product)))


    for period in period_list:
        mas_prob.addConstr(theta_vars[period] >= theta_vars[period + 1])
        for res in range(num_of_resource):
            mas_prob.addConstr(V_vars[period, res] >= V_vars[period + 1, res])
    for res in range(num_of_resource):
        mas_prob.addConstr(V_vars[num_of_period + 1, res] == 0)
    mas_prob.addConstr(theta_vars[num_of_period + 1] == 0)


    mas_obj = theta_vars[1] + quicksum(V_vars[1, res] * init_capacity[res] for res in range(num_of_resource))
    mas_prob.setObjective(mas_obj, sense=GRB.MINIMIZE)

    mas_prob.optimize()

    mas_opt_val = mas_prob.objVal

    mas_opt_theta = np.array([theta_vars[period].X for period in extended_period_list])
    mas_opt_V = np.array([[V_vars[period, res].X for res in range(num_of_resource)] for period in extended_period_list])

    return mas_opt_val, mas_opt_theta, mas_opt_V



def sub_problem(sub_prob_coefficient_matrix, sub_prob_diff_V_matrix, sub_prob_diff_theta_matrix, period):
    sub_prob = Model()
    x_vars = sub_prob.addVars(num_of_resource, lb=0, ub=init_capacity, vtype=GRB.INTEGER)
    alpha_vars = sub_prob.addVars(num_of_segment, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
    z_vars = sub_prob.addVars(num_of_product, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
    y_aux_vars = sub_prob.addVars(num_of_product, vtype=GRB.BINARY)
    
    period_inx = period - 1
    for seg in range(num_of_segment):
        sub_prob.addConstr(quicksum(MNL_weights[seg, pro] * z_vars[pro] for pro in seg_pro_list[seg]) + no_choice_weights[seg, 0] * alpha_vars[seg] == 1)
        for pro in seg_pro_list[seg]:
            sub_prob.addConstr(z_vars[pro] <= 1 / no_choice_weights[seg, 0] * y_aux_vars[pro])
            sub_prob.addConstr(alpha_vars[seg] - z_vars[pro] >= 0)
            sub_prob.addConstr(alpha_vars[seg] - z_vars[pro] <= 1 / no_choice_weights[seg, 0] * (1 - y_aux_vars[pro]))
            for res in range(num_of_resource):
                sub_prob.addConstr(x_vars[res] >= extended_consumption_matrix[res, pro] * no_choice_weights[seg, 0] * z_vars[pro])

    sub_obj = true_arrival_prob * quicksum(true_segment_probs[seg] * MNL_weights[seg, pro] * sub_prob_coefficient_matrix[period_inx + 1, pro] * z_vars[pro] for seg in range(num_of_segment) for pro in seg_pro_list[seg]) - quicksum(sub_prob_diff_V_matrix[period_inx, res] * x_vars[res] for res in range(num_of_resource)) - sub_prob_diff_theta_matrix[period_inx]
    sub_prob.setObjective(sub_obj, sense=GRB.MAXIMIZE)
    sub_prob.optimize()


    add_state = tuple([x_vars[res].X for res in range(num_of_resource)])
    add_action = tuple([pro for pro in range(num_of_product) if z_vars[pro].X !=0])  # not binary

    return sub_prob.objVal, period, add_state, add_action




def approximate_value_func():
    # Initialize the master problem columns
    mas_columns = set((period, tuple(init_capacity), tuple()) for period in period_list)   

    pi_opt = [np.inf for period in period_list]

    # Solve the restricted master problem with the initialized columns
    mas_opt_val, mas_opt_theta, mas_opt_V = restricted_master_problem(mas_columns)

    # Continue to optimize until the sum of optimal prices is within a tolerance level of the master problem's optimal value
    while sum(pi_opt) > opt_tol * mas_opt_val:
        sub_prob_coefficient_matrix = extended_product_fare[:-1] - np.matmul(mas_opt_V, extended_consumption_matrix[:, :-1])      # size: [T+1, n]

        sub_prob_diff_V_matrix = mas_opt_V[:-1, :] - mas_opt_V[1:, :]       # size: [T, m]
        sub_prob_diff_theta_matrix = mas_opt_theta[:-1] - mas_opt_theta[1:]       # size: [T, m]
        obj_x_z_list = Parallel(n_jobs=-1)(delayed(sub_problem)(sub_prob_coefficient_matrix, sub_prob_diff_V_matrix, sub_prob_diff_theta_matrix, period) for period in period_list)

        
        pi_opt = [ele[0] for ele in obj_x_z_list]
        add_columns = set((ele[1], ele[2], ele[3]) for ele in obj_x_z_list)
        mas_columns |= add_columns
        mas_opt_val, mas_opt_theta, mas_opt_V = restricted_master_problem(mas_columns)
    return mas_opt_val + sum(pi_opt), mas_opt_theta, mas_opt_V


# The ADP_policy function returns the offer set based on current time, current_state, and ADP parameters
def ADP_policy(current_time, current_state, V_star_par):
    current_period = math.floor(current_time / delta_t)

    time_diff = extended_product_fare[:-1] - sum(V_star_par[current_period + 1, res] * extended_consumption_matrix[res, :-1] for res in range(num_of_resource))

    ava_product = ava_product_func(current_state)
    offer_set = tuple()

    for seg in range(num_of_segment):
        seg_valid_pro_weight = [(pro, time_diff[pro]) for pro in seg_pro_list[seg] if ava_product[pro]]
        offer_set += seg_offer_set(seg, seg_valid_pro_weight)

    return offer_set



def generate_ADP_average_revenue(V_star, inx):
    current_state = init_capacity
    cum_reward = 0.0
    current_time = 0.0
    while True:
        current_time = current_time + random.expovariate(true_arrival_rate)
        if current_time >= ter_time:
            break

        action = ADP_policy(current_time, current_state, V_star)
        product_probs = choice_distribution(action).squeeze()       # row vector, length n+1
        selected_product_inx = random.choices(range(num_of_product + 1), weights=product_probs, k=1)[0]  # a number
        cum_reward += extended_product_fare[selected_product_inx]
        current_state = current_state - extended_consumption_matrix[:, selected_product_inx]
    return cum_reward



def ADP_interpolation_policy(current_time, current_state, V_star_par):
    current_period = math.floor(current_time / delta_t)
    time_segment = current_time - current_period * delta_t

    V_interpolation = (V_star_par[current_period + 1] - V_star_par[current_period]) / delta_t * time_segment + V_star_par[current_period]

    time_diff = extended_product_fare[:-1] - np.matmul(V_interpolation, extended_consumption_matrix[:, :-1])
    ava_product = ava_product_func(current_state)

    offer_set = tuple()

    for seg in range(num_of_segment):
        seg_valid_pro_weight = [(pro, time_diff[pro]) for pro in seg_pro_list[seg] if ava_product[pro]]
        offer_set += seg_offer_set(seg, seg_valid_pro_weight)

    return offer_set


def generate_ADP_interpolation_average_revenue(V_star, inx):
    current_state = init_capacity
    cum_reward = 0.0
    current_time = 0.0
    while True:
        current_time = current_time + random.expovariate(true_arrival_rate)
        if current_time >= ter_time:
            break

        action = ADP_interpolation_policy(current_time, current_state, V_star)
        product_probs = choice_distribution(action).squeeze()       # row vector, length n+1
        selected_product_inx = random.choices(range(num_of_product + 1), weights=product_probs, k=1)[0]  # a number
        cum_reward += extended_product_fare[selected_product_inx]
        current_state = current_state - extended_consumption_matrix[:, selected_product_inx]
    return cum_reward




if __name__ == '__main__':
    start_time = time.time()

    # Use column generation to solve ADP
    opt_ub, theta_vals, V_vals = approximate_value_func()
    print("time cost", time.time() - start_time)

    num_evaluate_policy = 10000
    val_list = Parallel(n_jobs=-1)(delayed(generate_ADP_average_revenue)(V_vals, inx) for inx in range(num_evaluate_policy))
    val_interpolation_list = Parallel(n_jobs=-1)(delayed(generate_ADP_interpolation_average_revenue)(V_vals, inx) for inx in range(num_evaluate_policy))

    mean = np.mean(val_list)
    mean_interpolation = np.mean(val_interpolation_list)

    sem = stats.sem(val_list)
    sem_interpolation = stats.sem(val_interpolation_list)

    confidence = 0.99
    degrees_freedom = num_evaluate_policy - 1
    half_interval = t.ppf((1 + confidence) / 2, degrees_freedom) * sem
    half_interval_interpolation = t.ppf((1 + confidence) / 2, degrees_freedom) * sem_interpolation

    print(f"Time discretization level: {delta_t}")
    print(f"ADP Policy - Average revenue: {mean}; 99%-CI: {half_interval}")
    print(f"ADP-interpolation Policy - Average revenue: {mean_interpolation}; 99%-CI: {half_interval_interpolation}")

    




