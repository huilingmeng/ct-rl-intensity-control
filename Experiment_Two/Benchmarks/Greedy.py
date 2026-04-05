import numpy as np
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


def greedy_policy(current_state):
    ava_product = ava_product_func(current_state)
    time_diff = extended_product_fare[:-1]
    offer_set = tuple()

    for seg in range(num_of_segment):
        seg_valid_pro_weight = [(pro, time_diff[pro]) for pro in seg_pro_list[seg] if ava_product[pro]]
        _, seg_offer_set = seg_offer_set_maximum(seg, seg_valid_pro_weight)
        offer_set += seg_offer_set

    return [1 if pro in offer_set else 0 for pro in range(num_of_product)]


def generate_greedy_average_revenue(inx):
    current_state = init_capacity
    cum_reward = 0.0
    current_time = 0.0
    while True:
        current_time = current_time + random.expovariate(true_arrival_rate)
        if current_time >= ter_time:
            break

        action = greedy_policy(current_state)

        product_probs = choice_distribution(action)
        selected_product_inx = random.choices(range(num_of_product + 1), weights=product_probs, k=1)[0]  # a number
        cum_reward += extended_product_fare[selected_product_inx]
        current_state = current_state - extended_consumption_matrix[:, selected_product_inx]
    return cum_reward
 

if __name__ == '__main__':

    start_time = time.time()
    num_evaluate_policy = 10000

    val_list = Parallel(n_jobs=-1)(delayed(generate_greedy_average_revenue)(inx) for inx in range(num_evaluate_policy))
    mean = np.mean(val_list)
    sem = stats.sem(val_list)
    confidence = 0.99
    degrees_freedom = num_evaluate_policy - 1
    half_interval = t.ppf((1 + confidence) / 2, degrees_freedom) * sem

    print(f"Greedy Policy - Average revenue: {mean}; 99%-CI: {half_interval}")



