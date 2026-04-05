import torch
import torch.nn.functional as F
import torch.optim as optim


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



def value_basis_func(current_time, current_state, critic_polynomial_order, ter_time, device):
    # current_time: size [batch_size, num_jumps]
    # current_state: size [batch_size, num_jumps, m]

    extended_current_state = F.pad(current_state, (0, 1), "constant", 1)    #  [batch_size, num_jumps, m+1]
    order_index = torch.arange(critic_polynomial_order + 1, device=device)      # row vector, length d+1
    return extended_current_state.unsqueeze(-1) * ((1 - current_time / ter_time).unsqueeze(-1) ** order_index).unsqueeze(-2)   # size: [batch_size, num_jumps, m+1, d+1]



def Critic_func(critic_parameter_vector, current_time, current_state, critic_polynomial_order, consumption_matrix, ter_time, device):
    # critic_parameter_vector: row vector, length (m+1) * (d+1)
    critic_parameter_matrix = critic_parameter_vector.reshape(-1, critic_polynomial_order + 1)   # size: [m+1, d+1]
    # value_basis_func: [batch_size, num_jumps, m+1, d+1]
    value = (value_basis_func(current_time, current_state, critic_polynomial_order, ter_time, device) * critic_parameter_matrix).sum(dim=(-1, -2))     # [batch_size, num_jumps]
    

    ava_product = (current_state.unsqueeze(-1) >= consumption_matrix).all(dim=-2)     # [batch_size, num_jumps, n]
    ava_time = (current_time < ter_time)    # [batch_size, num_jumps]

    value = value * ava_time * ava_product.any(dim=-1)    # [batch_size, num_jumps]
    return value


def b_integral_func(current_time, current_state, critic_polynomial_order, ter_time, device):
    # integrate phi 
    # theta: size [m+1, d+1]
    # current_time: size [batch_size, num_jumps]
    # current_state: size [batch_size, num_jumps, m]

    extended_current_state = F.pad(current_state, (0, 1), "constant", 1)       #  [batch_size, num_jumps, m+1]
    order_index = torch.arange(critic_polynomial_order + 1, device=device)         # row vector, length d+1

    return - ter_time * extended_current_state.unsqueeze(-1) * ((1 - current_time / ter_time).unsqueeze(-1) ** (order_index + 1) / (order_index + 1)).unsqueeze(-2)   # size: [batch_size, num_jumps, m+1, d+1]



def D_integral_func(current_time, current_state, critic_polynomial_order, ter_time, device):
    # current_state: size [batch_size, num_jumps, m]
    # current_time: size [batch_size, num_jumps]

    extended_current_state = F.pad(current_state, (0, 1), "constant", 1)
    order_index = torch.arange(critic_polynomial_order + 1, device=device).repeat(current_state.shape[-1] + 1)  # row vector, length (m+1)*(d+1)
    order_index_matrix = order_index.unsqueeze(1) + order_index + 1  # size: [(m+1)*(d+1), (m+1)*(d+1)]

    repeated_state = extended_current_state.repeat_interleave(critic_polynomial_order + 1, dim=-1)   # size: [batch_size, num_jumps, (m+1)*(d+1)]
    state_matrix = repeated_state.unsqueeze(-1) * repeated_state.unsqueeze(-2)    # size: [batch_size, num_jumps, (m+1)*(d+1), (m+1)*(d+1)]

    return - ter_time * state_matrix * (1 - current_time / ter_time).unsqueeze(-1).unsqueeze(-1) ** order_index_matrix / order_index_matrix     # size: [batch_size, num_jumps, (m+1)*(d+1), (m+1)*(d+1)]




def data_processing(delta_t, critic_polynomial_order, extended_jump_time, extended_state_before_jump, extended_reward_jump, ter_time, device):
    discrete_grid = torch.arange(0, ter_time, delta_t, device=device)
    
    # Insert jump points into the time grid to enhance numerical accuracy during the integration process along the trajectory
    extended_discrete_time, _ = torch.sort(torch.cat((discrete_grid.repeat(extended_jump_time.shape[0], 1), extended_jump_time), dim=1), dim=1)      # [batch_size, discrete_grid+num_jumps]
    discrete_time = extended_discrete_time[:, :-1]     # [batch_size, discrete_grid+num_jumps-1]

    interval_discrete = extended_discrete_time[:, 1:] - extended_discrete_time[:, :-1]      # [batch_size, discrete_grid+num_jumps -1]
    indices = torch.searchsorted(extended_jump_time, discrete_time.contiguous(), right=True).clamp_(max=extended_jump_time.shape[1] - 1)    # [batch_size, discrete_grid+num_jumps-1]
    
    # extended_state_before_jump: [batch_size, num_jump, m]  
    # indices [batch_size, discrete_grid+num_jumps-1]
    aux_indices = torch.arange(extended_jump_time.shape[0], device=device).unsqueeze(1)
    state_discrete = extended_state_before_jump[aux_indices, indices]   # [batch_size, discrete_grid+num_jumps-1, m]
    
    reverse_cum_reward = torch.cumsum(extended_reward_jump.flip(dims=[1]), dim=1).flip(dims=[1])        # [batch_size, num_jumps]
    extended_jump_time_forward = torch.cat((torch.zeros(extended_jump_time.shape[0], 1, device=device), extended_jump_time[:, :-1]), dim=1)    # [batch_size, num_jumps+1]
    D_backward = D_integral_func(extended_jump_time, extended_state_before_jump, critic_polynomial_order, ter_time, device)     # [batch_size, num_jumps, (m+1)*(d+1), (m+1)*(d+1)]
    D_forward = D_integral_func(extended_jump_time_forward, extended_state_before_jump, critic_polynomial_order, ter_time, device)
    b_backward = b_integral_func(extended_jump_time, extended_state_before_jump, critic_polynomial_order, ter_time, device)     # [batch_size, num_jumps, m+1, d+1]
    b_forward = b_integral_func(extended_jump_time_forward, extended_state_before_jump, critic_polynomial_order, ter_time, device)
    
    
    coefficient_matrix = (D_backward - D_forward).sum(dim=1).mean(dim=0)      # size: [(m+1)*(d+1), (m+1)*(d+1)]
    b_integral = b_backward - b_forward     # size: [batch_size, num_jumps, m+1, d+1]
    b_reward_sum = (b_integral * reverse_cum_reward.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)   # size: [batch_size, m+1, d+1]
    b_integral_cumsum = torch.cumsum(b_integral, dim=1)         #  [batch_size, num_jumps, m+1, d+1]
    # indices: [batch_size, discrete_grid+num_jumps-1]
    b_integral_discrete = b_integral_cumsum[aux_indices, indices] - (b_integral_func(extended_jump_time[aux_indices, indices], state_discrete, critic_polynomial_order, ter_time, device) - b_integral_func(discrete_time, state_discrete, critic_polynomial_order, ter_time, device))       # size: [batch_size, discrete_grid+num_jumps-1, m+1, d+1]
    # b_integral_discrete: [batch_size, discrete_grid+num_jumps-1, m+1, d+1], entropy_dt: [batch_size, discrete_grid+num_jumps-1]
    return discrete_time, state_discrete, interval_discrete, coefficient_matrix, b_reward_sum, b_integral_discrete


def generate_data(batch_size, Actor_model, entropy_factor, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end, segment_weights, MNL_weights, init_capacity, reduced_action_space, extended_consumption_matrix, extended_product_fare, segment_indicator, ter_time, device):
    current_time = torch.zeros(batch_size, device=device).unsqueeze(1)       # [batch_size, 1]
    current_state = init_capacity.expand(batch_size, -1).unsqueeze(1)        # [batch_size, 1, m]

    extended_jump_time_list = []
    extended_state_before_jump_list = []
    action_idx_before_jump_list = []
    offered_assortment_before_jump_list = []
    selected_product_list = []
    extended_reward_jump_list = []

    while True:
        current_time = generate_next_arrival_time(current_time, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end)
        
        policy_distribution = Actor_model(entropy_factor, current_time)
        ava_product = (current_state.squeeze(1).unsqueeze(-1) >= extended_consumption_matrix[:, :-1]).all(dim=-2)        # binary, [batch_size, n]

        action_idx = policy_distribution.sample().squeeze(1)   # row vector, length batch_size
        ava_time = (current_time < ter_time)    # [batch_size, 1]
        offered_assortment = reduced_action_space[action_idx] * ava_product * ava_time       # [batch_size, n]
        
        product_probs =  choice_distribution(offered_assortment, segment_weights, MNL_weights, segment_indicator)    # choice_probs output size: [batch_size, n+1], e.g. [[1, 2, 3]]
        selected_product_idx = torch.multinomial(product_probs, 1, replacement=True).squeeze(1)    # row vector, length batch_size

        instant_reward = extended_product_fare[selected_product_idx]    #  row vector, length batch_size 


        extended_jump_time_list.append(current_time)
        extended_state_before_jump_list.append(current_state)
        action_idx_before_jump_list.append(action_idx)
        offered_assortment_before_jump_list.append(offered_assortment.unsqueeze(-2))
        selected_product_list.append(selected_product_idx)
        extended_reward_jump_list.append(instant_reward)

        if (current_time >= ter_time).all():
            break
   
        current_state = current_state - extended_consumption_matrix[:, selected_product_idx].t().unsqueeze(1)   # [batch_size, 1, m]

    extended_jump_time = torch.cat(extended_jump_time_list, dim=1)        # [batch_size, num_jump]
    extended_jump_time.clamp_(max=ter_time)

    extended_state_before_jump = torch.cat(extended_state_before_jump_list, dim=1)    # [batch_size, num_jump, m]

    extended_reward_jump = torch.stack(extended_reward_jump_list, dim=1)    # [batch_size, num_jump]

    action_idx_before_jump = torch.stack(action_idx_before_jump_list, dim=1)    # [batch_size, num_jump]

    offered_assortment_before_jump = torch.cat(offered_assortment_before_jump_list, dim=1)    # [batch_size, num_jump, n]

    selected_product = torch.stack(selected_product_list, dim=1)                # [batch_size, num_jump]
    
    
    return extended_jump_time, extended_state_before_jump, extended_reward_jump, action_idx_before_jump, offered_assortment_before_jump, selected_product




def compute_loss(Actor_model, entropy_factor, critic_polynomial_order, extended_jump_time, extended_state_before_jump, extended_reward_jump, offered_assortment_before_jump, discrete_time, state_discrete, interval_discrete, coefficient_matrix, b_reward_sum, b_integral_discrete, reduced_action_space, extended_consumption_matrix, ter_time, device):
        consumption_matrix = extended_consumption_matrix[:, :-1]
        policy_distribution_discrete = Actor_model(entropy_factor, discrete_time)  

        prob_matrix_discrete = policy_distribution_discrete.probs      #  [batch_size, discrete_grid+num_jumps -1, k]
        ava_product_discrete = (state_discrete.unsqueeze(-1) >= consumption_matrix).all(dim=-2)        # binary, [batch_size, discrete_grid+num_jumps -1, n]
        ava_assortment_discrete = reduced_action_space * ava_product_discrete.unsqueeze(-2)         # binary, [batch_size, discrete_grid+num_jumps -1, k, n]
        power_weights = 2**torch.arange(reduced_action_space.shape[-1] -1, -1, -1, device=device)
        ava_assortment_index_discrete = (power_weights * ava_assortment_discrete).sum(dim=-1)      # [batch_size, discrete_grid+num_jumps -1, k], each value between [0, 2^n-1]

        transformed_prob_matrix_discrete = torch.zeros(prob_matrix_discrete.shape[0], prob_matrix_discrete.shape[1], 2**reduced_action_space.shape[-1], device=device)
        transformed_prob_matrix_discrete.scatter_add_(-1, ava_assortment_index_discrete, prob_matrix_discrete)  # [batch_size, discrete_grid+num_jumps -1, 2^n]
        eps = torch.finfo(transformed_prob_matrix_discrete.dtype).eps
        log_transformed_prob_matrix_discrete = torch.log(transformed_prob_matrix_discrete.clamp(min=eps, max=1 - eps))
        entropy = - (transformed_prob_matrix_discrete * log_transformed_prob_matrix_discrete).sum(dim=-1)      #  [batch_size, discrete_grid+num_jumps -1]
        
        entropy_dt = entropy * interval_discrete     #  [batch_size, discrete_grid+num_jumps -1]


        if extended_jump_time.shape[1] == 1:
            policy_loss = - entropy_factor * entropy_dt.sum(dim=1).mean()  # add negative sign to represent the loss
        else:
            jump_time = extended_jump_time[:, :-1]
            state_before_jump = extended_state_before_jump[:, :-1]
            state_after_jump = extended_state_before_jump[:, 1:]
            reward_jump = extended_reward_jump[:, :-1]
            offered_assortment_before_jump = offered_assortment_before_jump[:, :-1]
            offered_assortment_idx_before_jump = (power_weights * offered_assortment_before_jump).sum(dim=-1)       # [batch_size, num_jumps], each value between [0, 2^n-1]
            
            policy_distribution_jump = Actor_model(entropy_factor, jump_time)  

            prob_matrix_jump = policy_distribution_jump.probs      #  [batch_size, num_jumps, k]
            ava_product_jump = (state_before_jump.unsqueeze(-1) >= consumption_matrix).all(dim=-2)        # binary, [batch_size, num_jumps -1, n]
            ava_assortment_jump = reduced_action_space * ava_product_jump.unsqueeze(-2)         # binary, [batch_size, num_jumps, k, n]
            ava_assortment_index_jump = (power_weights * ava_assortment_jump).sum(dim=-1)      # [batch_size, num_jumps, k], each value between [0, 2^n-1]

            transformed_prob_matrix_jump = torch.zeros(prob_matrix_jump.shape[0], prob_matrix_jump.shape[1], 2**reduced_action_space.shape[-1], device=device)
            transformed_prob_matrix_jump.scatter_add_(-1, ava_assortment_index_jump, prob_matrix_jump)  # [batch_size, num_jumps, 2^n]
            selected_prob_matrix_jump = torch.gather(transformed_prob_matrix_jump, -1, offered_assortment_idx_before_jump.unsqueeze(2)).squeeze(-1)     # [batch_size, num_jump]
            action_log_probs = torch.log(selected_prob_matrix_jump.clamp(min=eps, max=1 - eps))         # [batch_size, num_jump]

            
            with torch.no_grad():
                right_matrix = (b_reward_sum + entropy_factor * (b_integral_discrete * entropy_dt.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)).mean(dim=0)       # size: [m+1, d+1]
                theta_vector = torch.matmul(torch.linalg.pinv(coefficient_matrix, hermitian=True), right_matrix.reshape(-1))  # length (m+1) * (d+1)
                value_before_jump = Critic_func(theta_vector, jump_time, state_before_jump, critic_polynomial_order, consumption_matrix, ter_time, device)      # [batch_size, num_jumps]
                value_after_jump = Critic_func(theta_vector, jump_time, state_after_jump, critic_polynomial_order, consumption_matrix, ter_time, device)        # [batch_size, num_jumps]
                advantage_jump = value_after_jump + reward_jump - value_before_jump     # [batch_size, num_jumps]
            policy_loss = - ((action_log_probs * advantage_jump).sum(dim=1) + entropy_factor * entropy_dt.sum(dim=1)).mean()  # add negative sign to represent the loss
        return policy_loss




def evaluate_policy(batch_size, Actor_model, entropy_factor, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end, segment_weights, MNL_weights, init_capacity, reduced_action_space, extended_consumption_matrix, extended_product_fare, segment_indicator, ter_time, device):
    cum_reward = torch.zeros(batch_size, device=device)
    current_time = torch.zeros(batch_size, device=device).unsqueeze(1)       # [batch_size, 1]
    current_state = init_capacity.expand(batch_size, -1).unsqueeze(1)        # [batch_size, 1, m]

    while True:
        current_time = generate_next_arrival_time(current_time, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end)


        policy_distribution = Actor_model(entropy_factor, current_time)
        
        ava_product = (current_state.squeeze(1).unsqueeze(-1) >= extended_consumption_matrix[:, :-1]).all(dim=-2)        # binary, [batch_size, n]
        ava_time = (current_time < ter_time)    # [batch_size, 1]
        action_idx = policy_distribution.sample().squeeze(1)   # row vector, length batch_size

        offered_assortment = reduced_action_space[action_idx] * ava_product * ava_time       # [batch_size, n]
        
        product_probs =  choice_distribution(offered_assortment, segment_weights, MNL_weights, segment_indicator)    # choice_probs output size: [batch_size, n+1], e.g. [[1, 2, 3]]
        selected_product_idx = torch.multinomial(product_probs, 1, replacement=True).squeeze(1)    # row vector, length batch_size

        cum_reward = cum_reward + extended_product_fare[selected_product_idx]    #  row vector, length batch_size 

        if (current_time >= ter_time).all():
            break

        current_state = current_state - extended_consumption_matrix[:, selected_product_idx].t().unsqueeze(1)   # [batch_size, m]

    
    from scipy.stats import t
    sem = cum_reward.std(unbiased=True) / torch.sqrt(torch.tensor(batch_size, device=device))
    confidence = 0.99
    degrees_freedom = batch_size - 1
    half_interval = t.ppf((1 + confidence) / 2, degrees_freedom) * sem

    return cum_reward.mean(), half_interval



def neg_log_likelihood(action_before_jump, selected_product, segment_weights, MNL_weights, segment_indicator):
    # action_before_jump: [batch_size, n]
    # selected_product: row vector, length batch_size

    extended_probs_matrix = choice_distribution(action_before_jump, segment_weights, MNL_weights, segment_indicator)     # [batch_size, n+1]
    selected_product_probs = torch.gather(extended_probs_matrix, 1, selected_product.unsqueeze(1))  # size: [batch_size, 1]
    
    return - torch.log(selected_product_probs).sum()



class MLE:
    def __init__(self, init_segment_weights, init_MNL_weights, MLE_learning_rate, MLE_max_iters, segment_indicator):
        self.segment_weights = init_segment_weights.requires_grad_()
        self.MNL_weights = init_MNL_weights.requires_grad_()
        self.optimizer = optim.Adam([self.segment_weights, self.MNL_weights], lr=MLE_learning_rate)
        self.MLE_max_iters = MLE_max_iters
        self.segment_indicator = segment_indicator


    def train(self, action_before_jump, selected_product):
        for _ in range(self.MLE_max_iters):
            self.optimizer.zero_grad()
            
            loss = neg_log_likelihood(action_before_jump, selected_product, self.segment_weights, self.MNL_weights, self.segment_indicator)

            loss.backward()
            self.optimizer.step()

            with torch.no_grad():
                self.segment_weights[0] = 1
                self.segment_weights.clamp_(min=1e-8) 
                self.MNL_weights.clamp_(min=1e-8) 
        
        return self.segment_weights, self.MNL_weights
