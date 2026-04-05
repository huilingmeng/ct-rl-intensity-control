import numpy as np

#### For Experiment One
num_of_resource = 2
num_of_product = 3
num_of_segment = 1

# Extend the original consumption matrix by adding a zero column at the end to represent the non-purchase option
extended_consumption_matrix = np.array([[1, 0, 1, 0],
                                        [0, 1, 1, 0]])

# Extend the original product fare vector by adding a zero element at the end to represent the non-purchase option
extended_product_fare = np.array([1, 1, 1.5, 0])

init_capacity = np.array([5, 5])
ter_time = 15

true_arrival_rate = 0.9
true_segment_weights = np.array([1])
true_segment_probs = true_segment_weights / true_segment_weights.sum()
no_choice_weights = np.array([[27.8]])
true_MNL_weights = np.array([[42, 42, 55]])
segment_indicator = np.array([[1, 1, 1]])
MNL_weights = segment_indicator * true_MNL_weights   # size [num_of_seg, n]

seg_pro_list = [np.where(row == 1)[0] for row in segment_indicator]

delta_t = 0.001
num_of_period = ter_time * 1000
true_arrival_prob = true_arrival_rate * delta_t

period_list = [period for period in range(1, num_of_period + 1)]
extended_period_list = period_list + [num_of_period + 1]
reversed_period_list = period_list[::-1]


# Determine available products based on the current state
def ava_product_func(current_state):
    # Output: binary row vector, length n
    ava_product = np.all(current_state >= (extended_consumption_matrix[:, :-1]).T, axis=1)
    
    return ava_product


# Find the maximum in each segment
def seg_maximum(seg, seg_valid_pro_weight):
    num_valid_pros = len(seg_valid_pro_weight)
    if num_valid_pros == 0:
        return 0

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
            return current_value

    return next_value    # tuple



def total_maximum(pro_weight_list):
    cum_value = 0.0
    for seg in range(num_of_segment):
        seg_valid_pro_weight = [(pro, weight) for pro, weight in pro_weight_list if pro in seg_pro_list[seg]]
        cum_value += true_arrival_prob * true_segment_probs[seg] * seg_maximum(seg, seg_valid_pro_weight)
    return cum_value



def optimal_value_func(init_capacity):
    state_space = [(cap0, cap1) for cap0 in range(init_capacity[0] + 1) for cap1 in range(init_capacity[1] + 1)]
    dp_dict = {(period, state): 0.0 for period in extended_period_list for state in state_space}
    for period in reversed_period_list:
        for state in state_space:
            # state: tuple
            ava_product = ava_product_func(state)
            if ava_product.any():
                pro_weight_list = [(pro,  extended_product_fare[pro]  - (dp_dict[period + 1, state] - dp_dict[period + 1, tuple(state - extended_consumption_matrix[:, pro])])) for pro in range(num_of_product) if ava_product[pro]]
                dp_dict[period, state] = total_maximum(pro_weight_list) + dp_dict[period + 1, state]
    return dp_dict



optimal_value_function = optimal_value_func(init_capacity)
print("optimal_revenue_from_DP:", optimal_value_function[1, tuple(init_capacity)])


