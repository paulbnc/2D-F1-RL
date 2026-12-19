import torch


def dqnLoss(
                        gamma: float,
                        model,
                        target_model,
                        previous_state,
                        state,
                        actions,
                        r,
                        done
                ):

    # Nous implémentons ici la loss du DQN : https://arxiv.org/pdf/1312.5602
    # avec un réseau cible (https://www.nature.com/articles/nature14236) : theta_{i-1} est une copie figée du modèle,
    # rafraîchie de temps en temps par la boucle d'entraînement. Sans elle, la cible y_i bouge à chaque pas de
    # gradient, en même temps que Q(s, a ; theta_i), et l'apprentissage peut osciller.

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
    # Q(s', a'; theta_{i-1}) = target_model(state)
    #     sous no_grad car theta_{i-1} est fixé (pas de gradient sur la cible)
    # max_a'[Q(s', a')] = target_model(state).max(dim=1).values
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
        q_next = target_model(state)                        
        q_next_max = q_next.max(dim=1).values        
        y = r + gamma * q_next_max * ~done

    q_all = model(previous_state)
    action_idx = actions.long()
    q_current = q_all.gather(1, action_idx.unsqueeze(1)).squeeze(1)

    loss = ((y - q_current).pow(2)).mean()
    return loss


if __name__ == "__main__":

    # modèle identité : Q(s, .) = s ; cible : Q(s', .) = 2 s'
    s = torch.tensor([[1., 2.], [1., 2.]])
    s_next = torch.tensor([[3., 4.], [3., 4.]])
    loss = dqnLoss(0.5, torch.nn.Identity(), lambda x: 2 * x, s, s_next, torch.tensor([0, 1]), torch.tensor([1., -1.]), torch.tensor([False, True]))
    # en cours : (1 + 0.5*8 - 1)² = 16 ; terminée : (-1 - 2)² = 9
    assert loss.item() == 12.5
