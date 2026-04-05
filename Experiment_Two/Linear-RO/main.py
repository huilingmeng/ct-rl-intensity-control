import torch
import torch.optim as optim
import wandb
import time

from model import Actor_Network
from data import generate_data, data_processing, compute_loss, evaluate_policy, MLE




if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float64)

    num_of_resource = 6
    num_of_product = 9
    num_of_segment = 3
    action_space = (torch.arange(2**num_of_product, device=device).unsqueeze(1) >> torch.arange(num_of_product - 1, -1, -1, device=device)) & 1       # binary, [2^n, n]
    actor_polynomial_order = 3
    critic_polynomial_order = 3

    init_capacity = torch.tensor([12, 20, 16, 20, 12, 16], device=device)
    extended_consumption_matrix = torch.tensor([[1, 0, 0, 0, 0, 0, 1, 0, 0, 0],
                                                [0, 1, 0, 0, 0, 0, 0, 1, 0, 0],
                                                [0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
                                                [0, 0, 0, 1, 0, 0, 1, 0, 0, 0],
                                                [0, 0, 0, 0, 1, 0, 0, 1, 0, 0],
                                                [0, 0, 0, 0, 0, 1, 0, 0, 1, 0]], device=device)
    extended_product_fare = torch.tensor([8, 10, 6, 8, 10, 6, 9, 12, 7, 0], device=device)
    ter_time = torch.tensor(200, device=device)
    segment_indicator = torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0, 0],
                                      [0, 0, 0, 1, 1, 1, 0, 0, 0],
                                      [0, 0, 0, 0, 0, 0, 1, 1, 1]], device=device)
    true_arrival_rate = torch.tensor(0.8, device=device)
    true_segment_weights = torch.tensor([2, 2, 4], device=device)
    no_choice_weights = torch.tensor([[1], [1], [5]], device=device)
    true_MNL_weights = torch.tensor([[5, 10, 1, 0, 0, 0, 0, 0, 0],
                                     [0, 0, 0, 5, 10, 1, 0, 0, 0],
                                     [0, 0, 0, 0, 0, 0, 5, 1, 10]], device=device) / no_choice_weights
    
    seg_fare = segment_indicator * extended_product_fare[:-1]      #  [num_seg, n]
    action_seg_fare = (action_space.unsqueeze(1) * seg_fare.unsqueeze(0)).float()        # [2^n, num_seg, n]
    action_seg_min = torch.min(action_seg_fare.masked_fill(action_seg_fare == 0, float('inf')), dim=2)[0]     # [2^n, num_seg]
    
    comp_action_seg_fare = (1 - action_space).unsqueeze(1) * seg_fare.unsqueeze(0)
    comp_action_seg_max = torch.max(comp_action_seg_fare, dim=2)[0]      # [2^n, num_seg]
    reduced_action_space = action_space[(action_seg_min >= comp_action_seg_max).all(dim=-1)]       # [k, n]
    num_actions = reduced_action_space.shape[0]
    
    init_actor_parameter_matrix = torch.zeros(num_actions, actor_polynomial_order + 1, device=device)


    init_simulator_arrival_rate = torch.tensor(1.0, device=device)   # use float, using int 1 will cause error, consider to cuda here
    init_simulator_segment_weights = torch.ones(num_of_segment, device=device)
    init_simulator_MNL_weights = torch.ones(num_of_segment, num_of_product, device=device)

    # Set the time grid step size for numerical integration over time t
    delta_t = 0.01

    Actor_learning_rate = 5e-6
    entropy_factor = 1e-3


    MLE_learning_rate = 0.1
    MLE_max_iters = 1000
    
    MLE_model = MLE(init_simulator_segment_weights, init_simulator_MNL_weights, MLE_learning_rate, MLE_max_iters, segment_indicator)
    actor_model = Actor_Network(init_actor_parameter_matrix, actor_polynomial_order, num_actions, ter_time, device)

    actor_optimizer = optim.Adam(actor_model.parameters(), lr=Actor_learning_rate)
    

    num_cycle = 1000    # each cycle, use simulator to execute simulator_length times, and then use true environment to execute env_length times
    simulator_length = 8
    env_length = 2

    num_evaluate_policy = 10000
    num_generate_data = 10
    
    num_traj = 0
    total_num_jump_sample = 0
    simulator_arrival_rate = init_simulator_arrival_rate
    simulator_segment_weights = init_simulator_segment_weights
    simulator_MNL_weights = init_simulator_MNL_weights
    offered_assortment_before_jump_to_estimate_list = []
    selected_product_to_estimate_list = []


    config = {'Actor_learning_rate': Actor_learning_rate,
              'entropy_factor': entropy_factor, 
              'num_generate_data': num_generate_data
              }
    
    wandb.init(project="Experiment_Two", name="Linear-RO", config=config, save_code=True)

    time_cost = 0

    for outer_iter in range(num_cycle):
        if offered_assortment_before_jump_to_estimate_list:
            with torch.no_grad():
                train_simulator_start_time = time.time()
                offered_assortment_before_jump_to_estimate = torch.cat(offered_assortment_before_jump_to_estimate_list, dim=0)

                selected_product_to_estimate = torch.cat(selected_product_to_estimate_list, dim=0)
                simulator_arrival_rate = (total_num_jump_sample + num_traj) / (num_traj * ter_time)

            simulator_segment_weights, simulator_MNL_weights = MLE_model.train(offered_assortment_before_jump_to_estimate, selected_product_to_estimate)
            offered_assortment_before_jump_to_estimate_list = []
            selected_product_to_estimate_list = []
            
            train_simulator_end_time = time.time()
            time_cost += (train_simulator_end_time - train_simulator_start_time)


        with torch.no_grad():
            average_revenue, half_interval = evaluate_policy(num_evaluate_policy, actor_model, entropy_factor, true_arrival_rate, true_segment_weights, true_MNL_weights, init_capacity, reduced_action_space, extended_consumption_matrix, extended_product_fare, segment_indicator, ter_time, device)
            wandb.log({"average_revenue": average_revenue, "99-CI": half_interval}, step=outer_iter * (simulator_length + env_length) * num_generate_data)


       
        for simulator_iter in range(simulator_length):
            with torch.no_grad():
                simulator_iter_start_time = time.time()
                extended_jump_time, extended_state_before_jump, extended_reward_jump, action_idx_before_jump, offered_assortment_before_jump, selected_product = generate_data(num_generate_data, actor_model, entropy_factor, simulator_arrival_rate, simulator_segment_weights, simulator_MNL_weights, init_capacity, reduced_action_space, extended_consumption_matrix, extended_product_fare, segment_indicator, ter_time, device)
                discrete_time, state_discrete, interval_discrete, coefficient_matrix, b_reward_sum, b_integral_discrete = data_processing(delta_t, critic_polynomial_order, extended_jump_time, extended_state_before_jump, extended_reward_jump, ter_time, device)

            

            loss = compute_loss(actor_model, entropy_factor, critic_polynomial_order, extended_jump_time, extended_state_before_jump, extended_reward_jump, offered_assortment_before_jump, discrete_time, state_discrete, interval_discrete, coefficient_matrix, b_reward_sum, b_integral_discrete, reduced_action_space, extended_consumption_matrix, ter_time, device)

            actor_optimizer.zero_grad()
            loss.backward()
            actor_optimizer.step()

            simulator_iter_end_time = time.time()
            time_cost += (simulator_iter_end_time - simulator_iter_start_time)
            wandb.log({"time_cost": time_cost}, step=(outer_iter * (simulator_length + env_length) + simulator_iter + 1) * num_generate_data)
            

        for env_iter in range(env_length):
            with torch.no_grad():
                extended_jump_time, extended_state_before_jump, extended_reward_jump, action_idx_before_jump, offered_assortment_before_jump, selected_product = generate_data(num_generate_data, actor_model, entropy_factor, true_arrival_rate, true_segment_weights, true_MNL_weights, init_capacity, reduced_action_space, extended_consumption_matrix, extended_product_fare, segment_indicator, ter_time, device)
                env_generate_data_end_time = time.time()
                discrete_time, state_discrete, interval_discrete, coefficient_matrix, b_reward_sum, b_integral_discrete = data_processing(delta_t, critic_polynomial_order, extended_jump_time, extended_state_before_jump, extended_reward_jump, ter_time, device)


                total_num_jump_sample += (extended_jump_time < ter_time).sum()
                num_traj += num_generate_data

                offered_assortment_before_jump_to_estimate_list.append(offered_assortment_before_jump.reshape(-1, num_of_product))      # list of [batch_size * num_jumps, n]
                selected_product_to_estimate_list.append(selected_product.reshape(-1))          # list of [batch_size * num_jumps]
                


            loss = compute_loss(actor_model, entropy_factor, critic_polynomial_order, extended_jump_time, extended_state_before_jump, extended_reward_jump, offered_assortment_before_jump, discrete_time, state_discrete, interval_discrete, coefficient_matrix, b_reward_sum, b_integral_discrete, reduced_action_space, extended_consumption_matrix, ter_time, device)

            actor_optimizer.zero_grad()
            loss.backward()
            actor_optimizer.step()

            env_iter_end_time = time.time()
            time_cost += (env_iter_end_time - env_generate_data_end_time)

            wandb.log({"time_cost": time_cost}, step=(outer_iter * (simulator_length + env_length) + simulator_length + env_iter + 1) * num_generate_data)
    


    with torch.no_grad():
        average_revenue, half_interval = evaluate_policy(num_evaluate_policy, actor_model, entropy_factor, true_arrival_rate, true_segment_weights, true_MNL_weights, init_capacity, reduced_action_space, extended_consumption_matrix, extended_product_fare, segment_indicator, ter_time, device)
        wandb.log({"average_revenue": average_revenue, "99-CI": half_interval}, step=num_cycle * (simulator_length + env_length)* num_generate_data)
        

    wandb.finish()
