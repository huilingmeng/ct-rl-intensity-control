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



def generate_data(batch_size, Actor_model, entropy_factor, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end, segment_weights, MNL_weights, init_capacity, extended_consumption_matrix, extended_product_fare, segment_indicator, ter_time, device):
    current_time = torch.zeros(batch_size, 1, device=device)       # [batch_size, 1]
    current_state = init_capacity.expand(batch_size, -1).unsqueeze(1)        # [batch_size, 1, m]

    extended_jump_time_list = []
    extended_state_before_jump_list = []
    extended_action_before_jump_list = []
    selected_product_list = []
    extended_reward_jump_list = []

    while True:
        current_time = generate_next_arrival_time(current_time, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end)
        ava_time = (current_time < ter_time)
        policy_distribution = Actor_model(entropy_factor, current_time, current_state)
        action = policy_distribution.sample().squeeze(1) * ava_time     # [batch_size, n]
        product_probs =  choice_distribution(action, segment_weights, MNL_weights, segment_indicator)    # choice_probs output size: [batch_size, n+1], e.g. [[1, 2, 3]]
        selected_product_idx = torch.multinomial(product_probs, 1, replacement=True).squeeze(1)    # row vector, length batch_size

        instant_reward = extended_product_fare[selected_product_idx]    #  row vector, length batch_size 

        extended_jump_time_list.append(current_time)
        extended_state_before_jump_list.append(current_state)
        extended_action_before_jump_list.append(action)
        selected_product_list.append(selected_product_idx)
        extended_reward_jump_list.append(instant_reward)

        if (current_time >= ter_time).all():
            break

        current_state = current_state - extended_consumption_matrix[:, selected_product_idx].t().unsqueeze(1)   # [batch_size, 1, m]

    extended_jump_time = torch.cat(extended_jump_time_list, dim=1)      # [batch_size, num_jump]
    extended_jump_time.clamp_(max=ter_time)
    extended_state_before_jump = torch.cat(extended_state_before_jump_list, dim=1)  # [batch_size, num_jump, m]
    extended_reward_jump = torch.stack(extended_reward_jump_list, dim=1)            # [batch_size, num_jump]

    extended_action_before_jump = torch.stack(extended_action_before_jump_list, dim=1)                  # [batch_size, num_jump, n]
    selected_product = torch.stack(selected_product_list, dim=1)                    # [batch_size, num_jump]

    return extended_jump_time, extended_state_before_jump, extended_reward_jump, extended_action_before_jump, selected_product    




def data_processing(extended_jump_time, extended_state_before_jump, extended_reward_jump, delta_t, ter_time, device):
    discrete_grid = torch.arange(0, ter_time, delta_t, device=device)

    # Insert jump points into the time grid to enhance numerical accuracy during the integration process along the trajectory
    extended_discrete_time, _ = torch.sort(torch.cat((discrete_grid.repeat(extended_jump_time.shape[0], 1), extended_jump_time), dim=1), dim=1)      # [batch_size, discrete_grid+num_jumps]
    discrete_time = extended_discrete_time[:, :-1]     # [batch_size, discrete_grid+num_jumps-1]
    
    interval_discrete = extended_discrete_time[:, 1:] - extended_discrete_time[:, :-1]      # [batch_size, discrete_grid+num_jumps -1]
        
    # extended_state_before_jump: [batch_size, num_jump, m]  
    # indices [batch_size, discrete_grid+num_jumps-1]
    aux_indices = torch.arange(extended_jump_time.shape[0], device=device).unsqueeze(1)
    indices = torch.searchsorted(extended_jump_time, discrete_time.contiguous(), right=True).clamp_(max=extended_jump_time.shape[1] - 1)    # [batch_size, discrete_grid+num_jumps-1]
    state_discrete = extended_state_before_jump[aux_indices, indices]   # [batch_size, discrete_grid+num_jumps-1, m]

    reverse_cum_reward = torch.cumsum(extended_reward_jump.flip(dims=[1]), dim=1).flip(dims=[1])        # [batch_size, num_jumps]
    reverse_cum_reward_discrete = reverse_cum_reward[aux_indices, indices]          # [batch_size, discrete_grid+num_jumps -1]

    return discrete_time, state_discrete, reverse_cum_reward_discrete, interval_discrete



def evaluate_policy(batch_size, Actor_model, entropy_factor, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end, segment_weights, MNL_weights, init_capacity, extended_consumption_matrix, extended_product_fare, segment_indicator, ter_time, device):
    cum_reward = torch.zeros(batch_size, device=device)
    current_time = torch.zeros(batch_size, 1, device=device)       # [batch_size, 1]
    current_state = init_capacity.expand(batch_size, -1).unsqueeze(1)        # [batch_size, 1, m]


    while True:
        current_time = generate_next_arrival_time(current_time, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end)
        if (current_time >= ter_time).all():
            break

        ava_time = (current_time < ter_time)
        policy_distribution = Actor_model(entropy_factor, current_time, current_state)
        
        action = policy_distribution.sample().squeeze(1) * ava_time     # [batch_size, n]
        product_probs =  choice_distribution(action, segment_weights, MNL_weights, segment_indicator)    # choice_probs output size: [batch_size, n+1], e.g. [[1, 2, 3]]
        selected_product_idx = torch.multinomial(product_probs, 1, replacement=True).squeeze(1)    # row vector, length batch_size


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

