import torch
import torch.nn.functional as F


def Lambda(current_time, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end):
    return torch.where(current_time < surge_start_time, base_arrival_rate * current_time, 
                       torch.where(current_time < surge_end_time, 
                                   cum_intensity_at_surge_start + surge_arrival_rate * (current_time - surge_start_time),
                                   cum_intensity_at_surge_end + base_arrival_rate * (current_time - surge_end_time)
                                   ))

def Lambda_inv(current_Lambda, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end):
    return torch.where(current_Lambda < cum_intensity_at_surge_start, current_Lambda / base_arrival_rate,
                       torch.where(current_Lambda < cum_intensity_at_surge_end, 
                                   surge_start_time + (current_Lambda - cum_intensity_at_surge_start) / surge_arrival_rate,
                                   surge_end_time + (current_Lambda - cum_intensity_at_surge_end) / base_arrival_rate
                                   ))


def generate_next_arrival_time(current_time, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end):
    interarrival_time = torch.distributions.Exponential(torch.ones_like(current_time)).sample()     # [batch_size,]
    current_Lambda = Lambda(current_time, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end)
    next_Lambda = current_Lambda + interarrival_time
    next_arrival_time = Lambda_inv(next_Lambda, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end)
    return next_arrival_time



def generate_arrival_times(batch_size, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end, ter_time, device):
    current_time = torch.zeros(batch_size, 1, device=device)       # [batch_size, 1]
    extended_jump_time_list = []

    while True:
        current_time = generate_next_arrival_time(current_time, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end)

        extended_jump_time_list.append(current_time)

        if (current_time >= ter_time).all():
            break


    extended_jump_time = torch.cat(extended_jump_time_list, dim=1)      # [batch_size, num_jump]
    return extended_jump_time




def generate_data(Actor_model, batch_size, entropy_factor, delta_t, num_step_per_episode, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end, segment_weights, MNL_weights, init_capacity, extended_consumption_matrix, extended_product_fare, segment_indicator, ter_time, device):
    arrival_times_matrix = generate_arrival_times(batch_size, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end, ter_time, device)

    times_list = []
    states_list = []
    action_list = []
    rewards_list = []
    current_state = init_capacity.expand(batch_size, -1).unsqueeze(1)       # [batch_size, 1, m]

    for step_count in range(num_step_per_episode):
        current_time = step_count * delta_t * torch.ones(batch_size, device=device).unsqueeze(1)    # [batch_size, 1]

        times_list.append(current_time)
        states_list.append(current_state)

        period_ter_time = min((step_count + 1) * delta_t, ter_time)
        step_cum_reward = torch.zeros(batch_size, device=device)

        policy_distribution = Actor_model(entropy_factor, current_time, current_state)      # [batch_size, 1, 2^n]
        action = policy_distribution.sample().squeeze(1)     # [batch_size, ]
        action_list.append(action)

        all_arrivals_in_period = (arrival_times_matrix > current_time) & (arrival_times_matrix <= period_ter_time)      # [batch_size, num_jumps]
        num_arrivals_in_period = all_arrivals_in_period.sum(dim=1)    # [batch_size, ]
        max_arrivals_this_period = num_arrivals_in_period.max().item()
        for arrival_count in range(max_arrivals_this_period):
            ava_product = (current_state.unsqueeze(-1) >= extended_consumption_matrix[:, :-1]).all(dim=-2).squeeze(1)      # [batch_size, n]

            has_more_arrivals = (arrival_count < num_arrivals_in_period).unsqueeze(1)   # [batch_size, 1]

            ava_action = action * ava_product * has_more_arrivals

            product_probs =  choice_distribution(ava_action, segment_weights, MNL_weights, segment_indicator)    #  [batch_size, n+1]

            selected_product_idx = torch.multinomial(product_probs, 1, replacement=True).squeeze(1)    # [batch_size, ]

            step_cum_reward = step_cum_reward + extended_product_fare[selected_product_idx]    # [batch_size, ]
            current_state = current_state - extended_consumption_matrix[:, selected_product_idx].t().unsqueeze(1)   # [batch_size, 1, m]

        rewards_list.append(step_cum_reward)

    times_list.append(ter_time * torch.ones_like(current_time))
    states_list.append(current_state)

    data_times_with_end = torch.cat(times_list, dim=1)       # [batch_size, num_steps]
    data_states_with_end = torch.cat(states_list, dim=1)       # [batch_size, num_steps, m]
    data_action = torch.stack(action_list, dim=1)   # [batch_size, num_steps]
    data_rewards = torch.stack(rewards_list, dim=1)            # [batch_size, num_steps]
    return data_times_with_end, data_states_with_end, data_action, data_rewards



def evaluate_policy(Actor_model, batch_size, entropy_factor, delta_t, num_step_per_episode, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end, segment_weights, MNL_weights, init_capacity, extended_consumption_matrix, extended_product_fare, segment_indicator, ter_time, device):
    arrival_times_matrix = generate_arrival_times(batch_size, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end, ter_time, device)

    cum_reward = torch.zeros(batch_size, device=device)
    current_state = init_capacity.expand(batch_size, -1).unsqueeze(1)       # [batch_size, 1, m]

    for step_count in range(num_step_per_episode):
        current_time = step_count * delta_t * torch.ones(batch_size, device=device).unsqueeze(1)    # [batch_size, 1]

        period_ter_time = min((step_count + 1) * delta_t, ter_time)

        policy_distribution = Actor_model(entropy_factor, current_time, current_state)
        action = policy_distribution.sample().squeeze(1)     # [batch_size, ]


        all_arrivals_in_period = (arrival_times_matrix > current_time) & (arrival_times_matrix <= period_ter_time)      # [batch_size, num_jumps]
        num_arrivals_in_period = all_arrivals_in_period.sum(dim=1)    # [batch_size, ]
        max_arrivals_this_period = num_arrivals_in_period.max().item()
        for arrival_count in range(max_arrivals_this_period):
            ava_product = (current_state.unsqueeze(-1) >= extended_consumption_matrix[:, :-1]).all(dim=-2).squeeze(1)      # [batch_size, n]

            has_more_arrivals = (arrival_count < num_arrivals_in_period).unsqueeze(1)   # [batch_size, 1]

            ava_action = action * ava_product * has_more_arrivals

            product_probs =  choice_distribution(ava_action, segment_weights, MNL_weights, segment_indicator)    #  [batch_size, n+1]
            selected_product_idx = torch.multinomial(product_probs, 1, replacement=True).squeeze(1)    # [batch_size, ]
            cum_reward = cum_reward + extended_product_fare[selected_product_idx]    #  row vector, length batch_size 

            current_state = current_state - extended_consumption_matrix[:, selected_product_idx].t().unsqueeze(1)   # [batch_size, 1, m]

    
    from scipy.stats import t
    sem = cum_reward.std(unbiased=True) / torch.sqrt(torch.tensor(batch_size, device=device))
    confidence = 0.99
    degrees_freedom = batch_size - 1
    half_interval = t.ppf((1 + confidence) / 2, degrees_freedom) * sem

    return cum_reward.mean(), half_interval 




def choice_distribution(action_before_jump, segment_weights, MNL_weights, segment_indicator):
    # MNL_weights: a matrix, size [num_of_seg, n]
    # segment_weights: row vector, length num_of_seg
    # action_before_jump: [batch_size, n]
    # MNL_weights: row vector, length n
    # output: a probability matrix, size [batch size, n+1]

    segment_probs = segment_weights / segment_weights.sum()

    MNL_weights = segment_indicator * MNL_weights   # size [num_of_seg, n]
    ava_MNL_weights = action_before_jump.unsqueeze(1) * MNL_weights.unsqueeze(0)    # size: [batch_size, num_of_seg, n]

    extended_ava_MNL_weights = F.pad(ava_MNL_weights, (0, 1), "constant", 1)   # size: [batch_size, num_of_seg, n+1]

    extended_seg_probs = extended_ava_MNL_weights / extended_ava_MNL_weights.sum(dim=2, keepdim=True) * segment_probs.unsqueeze(0).unsqueeze(2)     # size: [batch_size, num_of_seg, n+1]
    return extended_seg_probs.sum(dim=1)
