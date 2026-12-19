import torch


def dqnLoss(
                        gamma: float,
                        model,
                        previous_state,
                        state,
                        actions,
                        r,
                        done
                ):

    # Nous implémentons ici la loss du DQN sans "experience replay" :
    # https://arxiv.org/pdf/1312.5602

    # ''If the weights are updated after every time-step, and the expectations are replaced by 
    # single samples from the behaviour distribution ρ 
    # and the emulator E respectively, then we arrive at the familiar Q-learning algorithm''

    # Cette phrase tirée du papier nous indique :
    # LOSS(theta_{i}) = E[(y_i - Q(s,a;theta_{i}))²] 
    # avec y_i = E[r + gamma* max(over a'){Q(s',a';theta_{i-1})} | s,a] 
    # peuvent être résumés à : 
    # LOSS(theta_i) = mean( (r + gamma*max_a'[ Q(s', a' ; theta_{i-1}) ] - Q(s, a ; theta_i))² )
    
    #avec :
    # Q(s, a ; theta_i)= model(previous_state)
    # Q(s', a'; theta_{i-1}) = model(state).detach()
    #     .detach() car theta_{i-1} est fixé (pas de gradient sur la cible)
    # max_a'[Q(s', a')] = model(state).detach().max(dim=1).values
    # y_i = r + gamma * max_a'[Q(s', a')]                
    #   on prend Q(s, a) pour l'action effectivement jouée
    #     model(previous_state) : (batch_size, nb_actions), on indexe la colonne de l'action jouée via .gather
    # done = crashed | finished (renvoyés par Engine.step) : la partie s'arrête en s', il n'y a pas
    #   de récompense future, donc y_i = r (cf. algorithme 1 du papier, "for terminal phi_{j+1}").
    #   Une partie coupée par une limite de temps n'est pas terminale : done = False.
    # Au final :
    # LOSS = mean( ( r + gamma * (1 - done) * max_a'[Q(s', a' ; theta_{i-1})] - Q(s, a ; theta_i) )² )
    #
    # Dimensions : états (B, dim_in) en float, actions (B,) = indices, r (B,) en float, done (B,) en booléen

    with torch.no_grad():
        q_next = model(state)                        
        q_next_max = q_next.max(dim=1).values        
        y = r + gamma * q_next_max * ~done

    q_all = model(previous_state)
    action_idx = actions.long()
    q_current = q_all.gather(1, action_idx.unsqueeze(1)).squeeze(1)

    loss = ((y - q_current).pow(2)).mean()
    return loss


if __name__ == "__main__":

    # modèle identité : Q(s, .) = s
    s = torch.tensor([[1., 2.], [1., 2.]])
    s_next = torch.tensor([[3., 4.], [3., 4.]])
    loss = dqnLoss(0.5, torch.nn.Identity(), s, s_next, torch.tensor([0, 1]), torch.tensor([1., -1.]), torch.tensor([False, True]))
    # en cours : (1 + 0.5*4 - 1)² = 4 ; terminée : (-1 - 2)² = 9
    assert loss.item() == 6.5
