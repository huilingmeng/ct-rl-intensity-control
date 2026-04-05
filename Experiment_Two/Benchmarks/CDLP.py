import numpy as np
from gurobipy import Model, GRB, quicksum
import random
import time
from scipy import stats
from scipy.stats import t
from joblib import Parallel, delayed


#### For Experiment Two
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
ter_time = 200
true_arrival_rate = 0.8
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
opt_tol = 1e-8      # optimality tolerance



# Determine available products based on the current state
def ava_product_func(current_state):
    # Output: binary row vector, length n
    ava_product = np.all(current_state >= (extended_consumption_matrix[:, :-1]).T, axis=1)
    
    return ava_product



def choice_distribution(action):
    # Input: binary list/tuple, length n
    # Output: row vector, length n+1, numpy array

    action_array = np.array(action)
    ava_MNL_weights = action_array * MNL_weights   # size: [num_of_seg, n]

    extended_ava_MNL_weights = np.hstack((ava_MNL_weights, no_choice_weights))   # size: [num_of_seg, n+1]

    extended_segment_probs = extended_ava_MNL_weights / extended_ava_MNL_weights.sum(axis=1, keepdims=True) * true_segment_probs[:, np.newaxis]     # size: [num_of_seg, n+1]
    return extended_segment_probs.sum(axis=0)


# Determine the sub-assortment in each segment
def seg_offer_set_maximum(seg, seg_valid_pro_weight):
    num_valid_pros = len(seg_valid_pro_weight)
    if num_valid_pros == 0:
        return 0, tuple()

    sorted_pro_weight = sorted(seg_valid_pro_weight, key=lambda x: x[1], reverse=True)
    pros, weights = zip(*sorted_pro_weight)     # pros, weights: tuple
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
            return current_value, pros[:inx]

    return next_value, pros     # tuple



def sub_problem(pi_par, sigma_par):
    time_diff = extended_product_fare[:-1] - sum(pi_par[res] * extended_consumption_matrix[res, :-1] for res in range(num_of_resource))

    offer_set = tuple()
    maximum = 0
    for seg in range(num_of_segment):
        seg_valid_pro_weight = [(pro, time_diff[pro]) for pro in seg_pro_list[seg]]
        seg_maximum, seg_offer_set = seg_offer_set_maximum(seg, seg_valid_pro_weight)
        offer_set += seg_offer_set
        maximum += (true_arrival_rate * true_segment_probs[seg] * seg_maximum)

    return maximum - sigma_par, tuple([1 if pro in offer_set else 0 for pro in range(num_of_product)])



def restricted_master_problem(column_list):
    mas_prob = Model()

    pi_vars = mas_prob.addVars(num_of_resource, lb=0, vtype=GRB.CONTINUOUS)
    sigma_vars = mas_prob.addVar(lb=0, vtype=GRB.CONTINUOUS)

    slack_constr = {}
    for action in column_list:
        choice_probs = choice_distribution(action)
        expected_revenue = (choice_probs * extended_product_fare).sum()     # a number
        consumption_probs = np.matmul(choice_probs, extended_consumption_matrix.T)      # row vector, length m
        slack_constr[action] = mas_prob.addConstr(true_arrival_rate * quicksum(pi_vars[res] * consumption_probs[res] for res in range(num_of_resource)) + sigma_vars
                                                  >= true_arrival_rate * expected_revenue)
        

    mas_obj = quicksum(pi_vars[res] * init_capacity[res] for res in range(num_of_resource)) + ter_time * sigma_vars
    mas_prob.setObjective(mas_obj, sense=GRB.MINIMIZE)

    mas_prob.optimize()

    opt_pi_vals = {key: var.X for key, var in pi_vars.items()}
    opt_sigma_val = sigma_vars.X

    action_offer_time_list = [(action, constr.Pi) for action, constr in slack_constr.items() if constr.Pi > 0]

    return mas_prob.objVal, opt_pi_vals, opt_sigma_val, action_offer_time_list



def approximate_value_func():
    # Initialize the master problem columns
    mas_columns = {(0,) * num_of_product}

    while True:
        # Solve the restricted master problem and corresponding subproblem
        mas_opt_val, mas_opt_pi, mas_opt_sigma, action_offer_time_list = restricted_master_problem(mas_columns)
        sub_obj, add_column = sub_problem(mas_opt_pi, mas_opt_sigma)

        # Continue to optimize until the subproblem's optimal value is within a tolerance level of the master problem's optimal value
        if sub_obj <= opt_tol * mas_opt_val:
            break

        mas_columns.add(add_column)  # list of tuple


    return mas_opt_val + sub_obj, action_offer_time_list, mas_opt_sigma



def CDLP_policy(current_time, current_state, cum_offer_time_array, action_list):
    # action_list: list of tuple
    ava_product = ava_product_func(current_state)

    action_index = np.searchsorted(cum_offer_time_array, current_time)
    
    return action_list[action_index] * ava_product



def generate_CDLP_average_revenue(cum_offer_time_array_par, action_list, inx):
    current_state = init_capacity
    cum_reward = 0.0
    current_time = 0.0
    while True:
        current_time = current_time + random.expovariate(true_arrival_rate)
        if current_time >= ter_time:
            break

        action = CDLP_policy(current_time, current_state, cum_offer_time_array_par, action_list)

        product_probs = choice_distribution(action)
        selected_product_inx = random.choices(range(num_of_product + 1), weights=product_probs, k=1)[0]  # a number
        cum_reward += extended_product_fare[selected_product_inx]
        current_state = current_state - extended_consumption_matrix[:, selected_product_inx]
    return cum_reward


if __name__ == '__main__':
    start_time = time.time()
    
    # Use column generation to solve CDLP
    opt_ub, action_offer_time_list, mas_sigma = approximate_value_func()
    print("time cost", time.time() - start_time)
    print("Upper Bound", opt_ub)

    action_list = [action_offer_time[0] for action_offer_time in action_offer_time_list]
    action_list.append((0,) * num_of_product)
    offer_time_list = [action_offer_time[1] for action_offer_time in action_offer_time_list]
    cum_offer_time_array = np.cumsum(offer_time_list)


    num_evaluate_policy = 10000
    val_list = Parallel(n_jobs=-1)(delayed(generate_CDLP_average_revenue)(cum_offer_time_array, action_list, inx) for inx in range(num_evaluate_policy))
    mean = np.mean(val_list)
    sem = stats.sem(val_list)
    confidence = 0.99
    degrees_freedom = num_evaluate_policy - 1
    half_interval = t.ppf((1 + confidence) / 2, degrees_freedom) * sem


    print(f"CDLP Policy - Average revenue: {mean}; 99%-CI: {half_interval}")





