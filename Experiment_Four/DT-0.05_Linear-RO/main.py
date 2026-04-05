import torch
import torch.optim as optim
import wandb
import time, math

from model import Actor_Network
from data import generate_data, evaluate_policy, compute_loss




if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float64)

    num_of_resource = 3
    num_of_product = 7
    num_of_segment = 1
    action_space = (torch.arange(2**num_of_product, device=device).unsqueeze(1) >> torch.arange(num_of_product - 1, -1, -1, device=device)) & 1       # binary, [2^n, n]
    actor_polynomial_order = 2
    critic_polynomial_order = 2

    init_capacity = torch.tensor([4, 4, 4], device=device)
    extended_consumption_matrix = torch.tensor([[1, 1, 0, 1, 1, 0, 0, 0],
                                                [1, 1, 1, 0, 0, 1, 0, 0],
                                                [1, 0, 1, 1, 0, 0, 1, 0]], device=device)
    extended_product_fare = torch.tensor([800, 100, 100, 100, 10, 10, 10, 0], device=device)
    ter_time = torch.tensor(10, device=device)

    segment_indicator = torch.tensor([[1, 1, 1, 1, 1, 1, 1]], device=device)

    true_segment_weights = torch.tensor([1], device=device)
    no_choice_weights = torch.tensor([[1]], device=device)
    true_MNL_weights = torch.tensor([[0.02, 1, 1, 1, 10, 10, 10]], device=device) / no_choice_weights

    base_arrival_rate = 0.5
    surge_arrival_rate = 50
    surge_start_time = 7.5
    surge_end_time = 8.0

    cum_intensity_at_surge_start = base_arrival_rate * surge_start_time
    cum_intensity_at_surge_end = base_arrival_rate * surge_start_time + surge_arrival_rate * (surge_end_time - surge_start_time)


    seg_fare = segment_indicator * extended_product_fare[:-1]      #  [num_seg, n]
    action_seg_fare = (action_space.unsqueeze(1) * seg_fare.unsqueeze(0)).float()        # [2^n, num_seg, n]
    action_seg_min = torch.min(action_seg_fare.masked_fill(action_seg_fare == 0, float('inf')), dim=2)[0]     # [2^n, num_seg]
    
    comp_action_seg_fare = (1 - action_space).unsqueeze(1) * seg_fare.unsqueeze(0)
    comp_action_seg_max = torch.max(comp_action_seg_fare, dim=2)[0]      # [2^n, num_seg]
    reduced_action_space = action_space[(action_seg_min >= comp_action_seg_max).all(dim=-1)]       # [k, n]
    num_actions = reduced_action_space.shape[0]

    init_actor_parameter_matrix = torch.zeros(num_actions, actor_polynomial_order + 1, device=device)

    # Set the time grid step size for numerical integration over time t
    delta_t = 0.05

    Actor_learning_rate = 2e-3
    entropy_factor = 1.0

    actor_model = Actor_Network(init_actor_parameter_matrix, actor_polynomial_order, num_actions, ter_time, device)
    actor_optimizer = optim.Adam(actor_model.parameters(), lr=Actor_learning_rate)

    num_iter = 100000

    num_evaluate_policy = 10000
    num_generate_data = 10
    num_step_per_episode = math.ceil(ter_time / delta_t)

    config = {'Actor_learning_rate': Actor_learning_rate,
              'entropy_factor': entropy_factor,
              'num_generate_data': num_generate_data
              }


    wandb.init(project="Experiment_Four", name="DT-0.05-Linear-RO", config=config, save_code=True)


    time_cost=0
    for iter in range(num_iter):
        with torch.no_grad():
            if iter % 10 == 0:
                average_revenue, half_interval = evaluate_policy(actor_model, num_evaluate_policy, entropy_factor, delta_t, num_step_per_episode, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end, true_segment_weights, true_MNL_weights, init_capacity, extended_consumption_matrix, extended_product_fare, segment_indicator, reduced_action_space, ter_time, device)                
                wandb.log({"average_revenue": average_revenue, "99-CI": half_interval}, step=iter * num_generate_data)            

            iter_start_time = time.time()
            data_times_with_end, data_states_with_end, data_action_idxs, data_rewards = generate_data(actor_model, num_generate_data, entropy_factor, delta_t, num_step_per_episode, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end, true_segment_weights, true_MNL_weights, init_capacity, extended_consumption_matrix, extended_product_fare, segment_indicator, reduced_action_space, ter_time, device)

        

                
        loss = compute_loss(actor_model, entropy_factor, delta_t, critic_polynomial_order, data_times_with_end, data_states_with_end, data_action_idxs, data_rewards, extended_consumption_matrix, reduced_action_space, ter_time, device)

        actor_optimizer.zero_grad()
        loss.backward()
        actor_optimizer.step()


        iter_end_time = time.time()

        time_cost += iter_end_time - iter_start_time

        wandb.log({"time_cost": time_cost}, step=(iter + 1) * num_generate_data)
    


    with torch.no_grad():
        average_revenue, half_interval = evaluate_policy(actor_model, num_evaluate_policy, entropy_factor, delta_t, num_step_per_episode, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end, true_segment_weights, true_MNL_weights, init_capacity, extended_consumption_matrix, extended_product_fare, segment_indicator, reduced_action_space, ter_time, device)
        wandb.log({"average_revenue": average_revenue, "99-CI": half_interval}, step=num_iter * num_generate_data)

    wandb.finish()
