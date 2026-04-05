import torch



def arrival_rate_func(current_time, current_state, max_capacity, ter_time):
    base_rate = 0.5 + 0.3 * torch.sin(2*torch.pi * current_time / ter_time)

    return base_rate * (current_time < ter_time) * (current_state < max_capacity)

def departure_rate_func(current_time, current_state, ter_time):
    base_rate = 0.1 + 0.1 * current_time / ter_time
    
    return base_rate * (current_time < ter_time) * (current_state > 0)


def generate_data(batch_size, Actor_model, entropy_factor, max_total_rate, max_capacity, ter_time, device):
    current_time = torch.zeros(batch_size, device=device) 
    current_state = torch.zeros(batch_size, device=device) 

    all_jump_time_list = []
    all_state_before_jump_list = []
    all_action_before_jump_list = []
    all_selected_idx_list = []

    all_reward_jump_list = []

    while True:
        interarrival_time = torch.distributions.Exponential(max_total_rate * torch.ones(batch_size, device=device)).sample()
        current_time = current_time + interarrival_time.clamp_(min=1e-4)
        
        policy_distribution = Actor_model(entropy_factor, current_time, current_state)      # Bernoulli distribution
        action = policy_distribution.sample()        # row vector, length batch_size
        accepted_arrival_weight = action * arrival_rate_func(current_time, current_state, max_capacity, ter_time)     # row vector, length batch_size 
        departure_weight = departure_rate_func(current_time, current_state, ter_time)       # row vector, length batch_size
        other_weight = max_total_rate - accepted_arrival_weight - departure_weight          # row vector, length batch_size
        selected_idx = torch.multinomial(torch.stack([departure_weight, other_weight, accepted_arrival_weight], dim=1), 1, replacement=True).squeeze(1) - 1     # row vector, length batch_size
        instant_reward  = (selected_idx == 1)       # row vector, length batch_size
        all_jump_time_list.append(current_time)    # row vector, length batch_size
        all_state_before_jump_list.append(current_state)   # row vector, length batch_size
        all_action_before_jump_list.append(action)
        all_selected_idx_list.append(selected_idx)
        all_reward_jump_list.append(instant_reward)

        if (current_time >= ter_time).all():
            break

        current_state = current_state + selected_idx

    all_jump_time = torch.stack(all_jump_time_list, dim=1)        # [batch_size, num_jump]
    all_jump_time.clamp_(max=ter_time)
    all_state_before_jump = torch.stack(all_state_before_jump_list, dim=1)    # [batch_size, num_jump]
    all_action_before_jump = torch.stack(all_action_before_jump_list, dim=1)    # [batch_size, num_jump]
    all_selected_idx = torch.stack(all_selected_idx_list, dim=1)    # [batch_size, num_jump]
    all_reward_jump = torch.stack(all_reward_jump_list, dim=1)    # [batch_size, num_jump]

    second_size = (all_selected_idx != 0).sum(dim=1).max() + 1
    revised_all_jump_time = torch.where(all_selected_idx == 0, ter_time, all_jump_time)
    revised_all_state_before_jump = torch.where(all_selected_idx == 0, all_state_before_jump[:, -1:], all_state_before_jump)
    revised_all_action_before_jump = torch.where(all_selected_idx == 1, all_action_before_jump, 0)
    
    sorted_all_jump_time, indices = torch.sort(revised_all_jump_time, dim=1)
    sorted_all_state_before_jump = torch.gather(revised_all_state_before_jump, 1, indices)
    sorted_all_action_before_jump = torch.gather(revised_all_action_before_jump, 1, indices)
    sorted_all_reward_jump = torch.gather(all_reward_jump, 1, indices)
    extended_jump_time = sorted_all_jump_time[:, :second_size]
    extended_state_before_jump = sorted_all_state_before_jump[:, :second_size]
    extended_action_before_jump = sorted_all_action_before_jump[:, :second_size]
    extended_reward_jump = sorted_all_reward_jump[:, :second_size]

    return extended_jump_time, extended_state_before_jump, extended_action_before_jump, extended_reward_jump




def data_processing(delta_t, extended_jump_time, extended_state_before_jump, extended_reward_jump, ter_time, device):
    # Input: extended_jump_time: [batch_size, num_jumps]; extended_state_before_jump: [batch_size, num_jumps]; extended_reward_jump: [batch_size, num_jumps]

    discrete_grid = torch.arange(0, ter_time, delta_t, device=device)
    
    # Insert jump points into the time grid to enhance numerical accuracy during the integration process along the trajectory
    extended_discrete_time, _ = torch.sort(torch.cat((discrete_grid.repeat(extended_jump_time.shape[0], 1), extended_jump_time), dim=1), dim=1)      # [batch_size, discrete_grid+num_jumps]
    discrete_time = extended_discrete_time[:, :-1]     # [batch_size, discrete_grid+num_jumps-1]

    interval_discrete = extended_discrete_time[:, 1:] - extended_discrete_time[:, :-1]      # [batch_size, discrete_grid+num_jumps -1]
    indices = torch.searchsorted(extended_jump_time, discrete_time.contiguous(), right=True).clamp_(max=extended_jump_time.shape[1] - 1)    # [batch_size, discrete_grid+num_jumps-1]
    
    aux_indices = torch.arange(extended_jump_time.shape[0], device=device).unsqueeze(-1)     # [batch_size, 1]
    state_discrete = extended_state_before_jump[aux_indices, indices]                        # [batch_size, discrete_grid+num_jumps-1]
    
    reverse_cum_reward = torch.cumsum(extended_reward_jump.flip(dims=[-1]), dim=-1).flip(dims=[-1])        # [batch_size, num_jumps]
    reverse_cum_reward_discrete = reverse_cum_reward[aux_indices, indices]      # [batch_size, discrete_grid+num_jumps-1]


    # Output: discrete_time: [batch_size, discrete_grid+num_jumps-1]; state_discrete: [batch_size, discrete_grid+num_jumps-1]; 
    # Output: interval_discrete: [batch_size, discrete_grid+num_jumps-1], reverse_cum_reward_discrete: [batch_size, discrete_grid+num_jumps-1]
    return discrete_time, state_discrete, interval_discrete, reverse_cum_reward_discrete




def evaluate_policy(batch_size, Actor_model, entropy_factor, max_total_rate, max_capacity, coefficient_1, coefficient_2, coefficient_3, ter_time, device):
    cum_reward = torch.zeros(batch_size, device=device)
    current_time = torch.zeros(batch_size, device=device)
    current_state = torch.zeros(batch_size, device=device)
    while True:
        interarrival_time = torch.distributions.Exponential(max_total_rate * torch.ones(batch_size, device=device)).sample()  # row vector, length batch_size
        start_time = current_time.clamp(max=ter_time)      # row vector, length batch_size
        current_time = current_time + interarrival_time.clamp_(min=1e-4)    # row vector, length batch_size
        end_time = current_time.clamp(max=ter_time)        # row vector, length batch_size
        policy_distribution = Actor_model(entropy_factor, current_time, current_state)      # row vector, length batch_size
        action = policy_distribution.sample()        # row vector, length batch_size
        accepted_arrival_weight = action * arrival_rate_func(current_time, current_state, max_capacity, ter_time)       # row vector, length batch_size
        departure_weight = departure_rate_func(current_time, current_state, ter_time)       # row vector, length batch_size

        other_weight = max_total_rate - accepted_arrival_weight - departure_weight
        selected_idx = torch.multinomial(torch.stack([departure_weight, other_weight, accepted_arrival_weight], dim=1), 1, replacement=True).squeeze(1) - 1      # row vector, value from -1 to 1

        cum_reward = cum_reward + coefficient_1 * (selected_idx == 1) + coefficient_2 * current_state * (end_time - start_time)

        if (current_time >= ter_time).all():
            cum_reward = cum_reward + coefficient_3 * current_state
            break

        current_state = current_state + selected_idx         # row vector, length batch_size

    
    from scipy.stats import t
    sem = cum_reward.std(unbiased=True) / torch.sqrt(torch.tensor(batch_size, device=device))
    confidence = 0.99
    degrees_freedom = batch_size - 1
    half_interval = t.ppf((1 + confidence) / 2, degrees_freedom) * sem
    return cum_reward.mean(), half_interval 




