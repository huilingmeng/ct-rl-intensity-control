import torch
import torch.optim as optim
import wandb
import time

from model import Actor_Network, Critic_Network, compute_loss
from data import generate_data, data_processing, evaluate_policy



if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float64)

    num_of_resource = 3
    num_of_product = 7
    num_of_segment = 1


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


    # Set the time grid step size for numerical integration over time t
    delta_t = 0.5

    Actor_learning_rate = 1e-7
    Critic_learning_rate = 1e-2
    entropy_factor = 1e-3

    actor_model = Actor_Network(num_of_resource + 1, num_of_product, [64, 64], extended_consumption_matrix, ter_time)
    critic_model = Critic_Network(num_of_resource + 1, [64, 64], extended_consumption_matrix, ter_time)
    actor_model.to(device)
    critic_model.to(device)

    actor_optimizer = optim.Adam(actor_model.parameters(), lr=Actor_learning_rate)
    critic_optimizer = optim.Adam(critic_model.parameters(), lr=Critic_learning_rate)


    num_iter = 100000

    num_evaluate_policy = 10000
    num_generate_data = 10
    

    config = {'Actor_learning_rate': Actor_learning_rate,
              'Critic_learning_rate': Critic_learning_rate,
              'entropy_factor': entropy_factor, 
              'num_generate_data': num_generate_data
              }


    wandb.init(project="Experiment_Four", name="CT_2-NNs", config=config, save_code=True)
    

    time_cost = 0
    for iter in range(num_iter):
        with torch.no_grad():
            if iter % 10 == 0:
                average_revenue, half_interval = evaluate_policy(num_evaluate_policy, actor_model, entropy_factor, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end, true_segment_weights, true_MNL_weights, init_capacity, extended_consumption_matrix, extended_product_fare, segment_indicator, ter_time, device)
                wandb.log({"average_revenue": average_revenue, "99-CI": half_interval}, step=iter * num_generate_data)
            
            
            iter_start_time = time.time()
            extended_jump_time, extended_state_before_jump, extended_reward_jump, extended_action_before_jump, selected_product = generate_data(num_generate_data, actor_model, entropy_factor, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end, true_segment_weights, true_MNL_weights, init_capacity, extended_consumption_matrix, extended_product_fare, segment_indicator, ter_time, device)


            discrete_time, state_discrete, reverse_cum_reward_discrete, interval_discrete = data_processing(extended_jump_time, extended_state_before_jump, extended_reward_jump, delta_t, ter_time, device)

        actor_model.train()
        critic_model.train()
        
        actor_optimizer.zero_grad()
        critic_optimizer.zero_grad()
        
        loss = compute_loss(actor_model, critic_model, entropy_factor, extended_jump_time, extended_state_before_jump, extended_reward_jump, extended_action_before_jump, discrete_time, state_discrete, reverse_cum_reward_discrete, interval_discrete)


        loss.backward()
        actor_optimizer.step()
        critic_optimizer.step()
        iter_end_time = time.time()

        time_cost += iter_end_time - iter_start_time
        wandb.log({"time_cost": time_cost}, step=(iter + 1) * num_generate_data)
 
    with torch.no_grad():
        average_revenue, half_interval = evaluate_policy(num_evaluate_policy, actor_model, entropy_factor, surge_start_time, surge_end_time, base_arrival_rate, surge_arrival_rate, cum_intensity_at_surge_start, cum_intensity_at_surge_end, true_segment_weights, true_MNL_weights, init_capacity, extended_consumption_matrix, extended_product_fare, segment_indicator, ter_time, device)
        wandb.log({"average_revenue": average_revenue, "99-CI": half_interval}, step=num_iter * num_generate_data)
        

    wandb.finish()
